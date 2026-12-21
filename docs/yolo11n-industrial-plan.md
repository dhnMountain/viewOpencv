# YOLOv11n 工业落地与 Vision Node 集成方案

> 目标：把 YOLOv11n（Ultralytics YOLO11 nano）作为「深度学习检测」算子接入当前节点式视觉应用，
> 走通「标注 → 训练 → 导出 ONNX → 模型库 → 画布算子 → 下游测量/判定」的闭环。
> 当前项目环境：C++17 + OpenCV 5.0（已含 `opencv2/dnn.hpp`，`opencv_world500`）+ Vue3/Electron 前端；
> 后端算子通过 `OpInfo` 下发参数 schema，前端自动渲染，**新增算子基本不用改前端**。

---

## 1. YOLOv11n 是什么、能干什么

YOLO11 是 Ultralytics 2024 年发布的目标检测/分割/分类/姿态/OBB 系列，n 是其中最小的推理尺寸。
它的特点是**参数少、CPU 可跑**，适合边缘/工控机场景。

| 变体 | 任务 | 输入 | 精度（官方 COCO/ImageNet/DOTA） | 参数 | FLOPs |
|---|---|---|---|---|---|
| YOLO11n | 目标检测 | 640 | mAP50-95 **39.5** | 2.6M | 6.5B |
| YOLO11n-seg | 实例分割 | 640 | 框 38.9 / 掩码 32.0 | 2.9M | 9.8B |
| YOLO11n-cls | 图像分类 | 224 | top-1 70.0 | 2.8M | 0.4B |
| YOLO11n-pose | 姿态/关键点 | 640 | 姿态 mAP50-95 50.0 | 2.9M | 7.5B |
| YOLO11n-obb | 有向旋转框 | 1024 | mAP50 78.4（DOTA） | 2.7M | 17.2B |

- 官方参考推理速度：8 核 EPYC CPU（ONNX Runtime FP32）约 8.7ms/帧；T4 TensorRT 约 1.5ms/帧。
  普通工控机 CPU 上 640 输入实测通常几十 ms/帧（还需叠加上下文中的预处理与 NMS）。
- 输出（detect，ONNX 原始导出）固定为 `[1, 4+nc, 8400]`：4 个框量（cx,cy,w,h，输入尺度像素）+ nc 个类别分数，
  **无 objectness**，分数已 sigmoid，取 `max(class_scores)` 作为置信度，再走 NMS。
- 许可：**AGPL-3.0 或 Ultralytics 企业授权**（预训练权重训练的模型同样受此约束）。产品闭源交付需评估
  企业 License，或改用 YOLOX / RT-DETR 等其它许可模型（但当前方案按 YOLO11n 设计）。

### YOLOv11n 能识别什么「特征」

YOLO 不是规则/阈值算法，它从标注数据里端到端学习「外观特征（形状、纹理、颜色、边缘、上下文）」，
最终输出**类别 + 框（或掩码/关键点/旋转框）+ 置信度**。按任务划分的工业用途：

| 任务 | 能识别的特征 | 典型工业场景 |
|---|---|---|
| detect | 物体类别、位置、数量 | 缺件/错件/多料、异物、划痕/裂纹/污渍/凹坑、包装破损、安全帽/人/设备、标签/条码区域定位、字符区域定位 |
| seg | 像素级缺陷区域、轮廓、面积 | 不规则缺陷面积占比、粘连/分割缺陷、需要轮廓形状判定的场景 |
| cls | 整图语义类别/等级 | 整图 OK/NG、表面等级分档、材质/颜色大类、印刷有无 |
| pose | 关键点坐标与相对关系 | 装配到位检测（卡扣/焊点/插接件）、线束针脚、姿态/朝向 |
| obb | 带角度的旋转框 | 斜置工件、倾斜字符/标签、方向性缺陷（划伤方向、毛刺） |

**边界（要提前和业务说清）**：

- 每个缺陷类型都必须有样本，YOLO 不是「通用缺陷检测仪」；新缺陷需补数据再训练。
- 检测框给不出 mm 级测量值，也做不了 OCR 读字；工业上常见做法是 **YOLO 粗定位 → 裁剪 ROI →
  现有测量/颜色/灰度/OCR 算子精检**（本项目正好有这些传统算子）。
- 大图上的极小缺陷：640 输入会丢失细节，需要高分辨率训练（960/1280）或**切图（tiling）推理**。
- 遮挡、严重反光、未曾见过的光照/材质属于领域漂移，需要数据覆盖或现场补采。

---

## 2. 与当前项目的融合架构

### 2.1 现有项目给 YOLO 留了什么口子

| 机制 | 位置 | 对 YOLO 的意义 |
|---|---|---|
| 算子注册表 | `backend/src/engine/ops.h`（`registerAll`） | 加一行注册即可出现在算子库 |
| 参数 schema | `OpInfo{op,title,category,{ParamDef...}}`（`param.h` 构造器） | `GET /api/operators` 下发，前端自动渲染面板 |
| 参数类型 | `int/float/enum/bool/string/asset/assetList` + `control` | 需新增一个 `model` 类型用于选模型 |
| 资产存储 | `data/templates/` + `/api/templates`；轮廓模型 `data/models/contour/` + `ContourModelStore` | 可直接复用「Store + REST + JSON 元数据」的套路做 YOLO 模型库 |
| 结果总线 | `Node::apply` 写 `stats` → 前端节点卡片/预览命中条/下游 `condition` 节点 | YOLO 结果可参与后续判定、通信 |
| 尺寸预估 | 无新 C++ 库 | OpenCV `dnn` 已随 `opencv_world500` 提供，**第一阶段零新依赖** |

`data/models/` 已在 `.gitignore` 中，模型文件（onnx，数 MB~数十 MB）不入库，只入库代码/脚本。

### 2.2 推理运行时选型

| 方案 | 依赖 | 速度 | 适用阶段 |
|---|---|---|---|
| **A. OpenCV DNN**（`cv::dnn::readNetFromONNX`） | 已有 OpenCV 5.0（dnn 头文件已确认存在） | CPU 可用，几十 ms | **P0–P2 首选**：零依赖、验证最快 |
| B. ONNX Runtime C++ | 新增 `onnxruntime.dll`（~15–50MB） | 更优 CPU，可挂 DirectML/CUDA/OpenVINO | P4 性能优化 |
| C. TensorRT | NVIDIA 显卡 + TensorRT | GPU 最快 | 有独显工位时 P4 |
| D. RKNN（RK3568 NPU） | `rknn-toolkit2` + `librknnrt` | NPU 低延迟 | 若最终部署到 RK3568 工控板 |

> 先 A 跑通业务，再按现场硬件决定 B/C/D。B/C/D 只改推理后端，算子参数与结果结构不变。

### 2.3 后端新增模块

```
backend/src/engine/
  yolo_models.h     # YoloModelStore：data/models/yolo/<id>.onnx + <id>.json 元数据；加载/缓存 Net
  ops_ai.h          # registerAiOps(r)：YoloDetectOp（yolo_detect）
  ops.h             # include "ops_ai.h"；registerAll 里加 registerAiOps(r)
  assets.h          # （可选）若想与模板统一管理可不改
backend/src/main.cpp      # ops::YoloModelStore::instance().init(dataRoot/"models"/"yolo")
backend/src/http_server.cpp  # /api/ai/models GET/POST/DELETE
```

**YoloDetectOp 参数（建议）**

| key | type/control | 默认 | 说明 |
|---|---|---|---|
| `model` | `model` / select | 空 | 从模型库选 `*.onnx`（新增模型下拉类型，见前端） |
| `conf` | float / slider | 0.25 | 置信度阈值 |
| `iou` | float / slider | 0.45 | NMS IoU 阈值 |
| `imgsz` | int / slider | 640 | 推理输入尺寸（需与导出时一致，默认自动读元数据） |
| `maxCount` | int / slider | 50 | 最多检测数（按置信度排序截断） |
| `classFilter` | string / input | 空 | 关注类别：空=全部；逗号分隔类名或索引，如 `scratch,crack` |
| `draw` | bool / switch | true | 是否在结果图绘制框 |
| `drawLabel` | bool / switch | true | 是否绘制类名+置信度 |

**处理流程（apply）**

1. 取图像 → letterbox 到 `imgsz×imgsz`（Ultralytics 预处理：等比例缩放，灰边 114 填充，BGR→RGB，1/255）。
2. `blobFromImage` → `net.forward()` → 输出 `[1, 4+nc, N]`（若形状不是这个，报明确错误）。
3. 转置为 `[N, 4+nc]`：`cx,cy,w,h`（输入尺度）→ 还原 letterbox（减 pad / 除 scale）→ 原图坐标 xyxy。
4. `max(class_scores)` 得置信度 → `conf` 阈值过滤 → `classFilter` 过滤 → `cv::dnn::NMSBoxes` → 取 `maxCount`。
5. 绘制：为每类分配固定颜色，框 + `类名 0.93` 标签（带底色，沿用现有 `drawTag` 风格）；可选显示计数。
6. 写 `stats`：
   ```json
   { "count": 3, "hit": true, "best": 0.97,
     "classes": { "scratch": 2, "crack": 1 },
     "boxes": [ {"cls":"scratch","conf":0.97,"x":120,"y":80,"w":64,"h":40} ] }
   ```
   `hit = count > 0`（或加 `minCount` 参数做数量判定）；下游 `condition` 节点可读 `count`/`best`。
7. 错误处理：模型不存在/加载失败 → `stats.error` + 原图透传，不中断管线。

### 2.4 模型库（后端接口 + 存储）

沿用轮廓模型的 Store 模式（`ContourModelStore`），新增：

- 目录：`data/models/yolo/`，每个模型 `<id>.onnx` + `<id>.json`：
  ```json
  { "id": "y1712...", "name": "表面缺陷v1", "task": "detect",
    "imgsz": 640, "classes": ["scratch","crack"], "createdAt": 1734700000000 }
  ```
- 接口：
  - `GET /api/ai/models` → 列表（含 classes、imgsz、task，供前端下拉与展示）
  - `POST /api/ai/models?name=xxx` → body 为 ONNX 字节；尝试从 ONNX 元数据解析类别，否则由 query/表单补 `classes`（逗号分隔）
  - `DELETE /api/ai/models/<id>` → 删除（停用引用时节点报「模型缺失」）
- 缓存：每个模型首次推理时 `readNetFromONNX`，按 id 缓存 `cv::dnn::Net`（最多保留 2 个，避免内存堆积）；
  `apply` 前若参数变化（如 imgsz）重建输入尺寸。

### 2.5 前端改动（小）

- `store.js`：`state.aiModels = []` + `refreshAiModels()`（或直接在 ParamPanel 拉取，参考 `contourModels`）。
- `ParamPanel.vue`：新增 `p.type === 'model'` 分支——`el-select` 列出模型（名称 + 类别数），旁边显示 `task/imgsz/classes` 摘要；新增模型时的上传/删除入口放在左侧。
- `OpPalette.vue`：加「模型库」页签（与模板库并列）：上传 `.onnx`（Element Plus 上传按钮）、卡片列表（名称/类别/大小/垃圾桶删除按钮，沿用前面 `Delete` 图标风格）。
- `OpNode.vue`：`hitDetail` 加 `case 'yolo_detect': return `${s.count} 处 · 最高 ${f(s.best)} · 置信度``；节点卡片可显示前 1-2 个类别。
- `PreviewPanel.vue`：命中条已按 `best` 显示（现有逻辑 `s.best → 最高 x.xx`），会自动出现「YOLO 目标检测 命中 最高 0.97」；可加 count 徽标。
- `opIcons.js`：给 `yolo_detect` 配一个 Element Plus 图标（如 `Aim`/`MagicStick`），分类沿用 `识别`（或新增 `AI` 分类并在 `CATEGORY_ICONS` 补图标）。
- `App.vue`：`DEMO_SCHEMES` 已加入工业示例（见第 9 节）；模型由 `tools/gen_industrial_dataset.py` + `tools/train_industrial_yolo.py` 合成训练后落入 `data/models/yolo/`。

### 2.6 数据流（端到端）

```
标注(X-AnyLabeling) → dataset/ → yolo train → best.pt → yolo export → best.onnx + classes.json
                                                                      │
                              ┌───────────────────────────────────────┘
                              ▼
            Vision Node 模型库上传（data/models/yolo/）
                              │
   数据源图片/视频 → YOLO 检测算子（yolo_detect） → 标注结果图 / stats(count/classes/boxes)
                              │                              │
                              ▼                              ▼
                   下游 ROI 裁剪 → 颜色/灰度/测量/OCR      condition 判定 → 机器人通信节点
```

---

## 3. 怎么标注

### 3.1 工具选择

| 工具 | 特点 | 推荐场景 |
|---|---|---|
| **X-AnyLabeling** | 桌面端、SAM 一键辅助标注、支持 YOLO detect/seg/OBB/pose 导出 | **本地标注首选** |
| LabelImg / labelme | 经典简单，detect 够用 | 小团队/单类缺陷 |
| CVAT / Label Studio | 多人协作、审核流、格式转换 | 有标注团队/产线数据多 |
| Roboflow / Ultralytics Platform | 云端、自动标注、版本管理 | 快速验证/不愿本地搭环境 |

### 3.2 标注规范（比工具更重要）

1. **先冻结类别表**：`scratch, crack, stain, missing, foreign, misaligned...`（按实际缺陷命名，别用「缺陷1/2」）。
   每个类写一句判定标准（例如：划痕=长度>2mm 的线状反光差异；一个缺陷一个框）。
2. **框要贴紧目标外沿**，不超出、不遗漏；同类缺陷边界规则一致（如长划痕是否拆成多段要写清楚）。
3. **缺陷框只标缺陷，不把整件产品框成「OK」**；正常品作为**无标注负样本**加入（没有框的图也要训练，用来学背景）。
4. **覆盖多工况**：不同光照、角度、工件批次、背景、缺陷位置/大小；困难样本单独保留。
5. **数量参考**：每类缺陷先 200–500 张（含正负样本）；样本越少越依赖预训练与增强，效果上限越低。
6. **双人抽检 10–20%**，重点看小目标漏标、框漂移、类别混淆；每次修改标注都用版本号记录。
7. **数据切分防泄漏**：按批次/日期/产线切分（不要同一工件的相邻帧随机分散），比例 7:1.5:1.5。
8. **导出格式**：YOLO detect（归一化 `class cx cy w h`）：
   ```
   dataset/
     images/{train,val,test}/
     labels/{train,val,test}/
     data.yaml
   ```
   ```yaml
   path: ./dataset
   train: images/train
   val: images/val
   test: images/test
   names:
     0: scratch
     1: crack
     2: missing
   ```
   （seg 用多边形，OBB 用 8 点旋转框，pose 用关键点格式；本项目第一版只做 detect。）

---

## 4. 怎么训练

### 4.1 环境

```bash
python -m venv yolo_env && yolo_env\Scripts\activate
pip install ultralytics              # 自动装 torch；CUDA 版按官网命令装
yolo checks                          # 确认 GPU/环境
```

> 训练建议有 NVIDIA 独显；若本机只有低显存（如 2GB）可用 `imgsz=416 batch=4` 尝试，或租云端 GPU
> （AutoDL/Colab 等）。CPU 训练仅适合极小数据集验证。

### 4.2 训练命令（迁移学习）

```bash
# 先下载预训练权重 yolo11n.pt（Ultralytics 自动下载）
yolo detect train model=yolo11n.pt data=dataset/data.yaml \
  epochs=150 imgsz=640 batch=8 device=0 patience=30 \
  cos_lr=True close_mosaic=10 name=defect_v1
```

**小数据集调参建议**

- 必做：用预训练 `yolo11n.pt` 微调，不要从零训。
- 小缺陷：`imgsz=960` 或 `1280`（速度换召回）；大图可先做切图训练/推理（每次切 640 重叠 20%）。
- 增强：默认（mosaic 1.0、hsv、scale 0.5）基本可用；**方向/文字类缺陷不要开 flipud/fliplr**
  （`fliplr=0 fliplr=0 flipud=0`），必要时 `mosaic=0` 避免小缺陷被拼丢。
- 类别不平衡：加负样本、对稀有类过采样或 `copy_paste`；先看混淆矩阵再补数据。
- 医疗/缺陷场景别只看 mAP：测试集看**漏检率（Recall）**与**误检率**，按产线标准取舍阈值。

### 4.3 评估与阈值

```bash
yolo detect val model=runs/detect/defect_v1/weights/best.pt data=dataset/data.yaml
```

看：`mAP50 / mAP50-95`、每类 P/R、混淆矩阵、PR 曲线。
定 `conf`：漏检代价高 → 偏低（0.2–0.35）+ 下游传统算子复核；误检代价高 → 偏高（0.4–0.6）。
YOLO 的 `best.pt` 是验证集 mAP 最优，不是最终生产阈值，必须产线抽测确定。

### 4.4 导出 ONNX（给 Vision Node 用）

```bash
yolo export model=runs/detect/defect_v1/weights/best.pt \
  format=onnx imgsz=640 opset=12 simplify=True dynamic=False nms=False
```

- **必须 `dynamic=False`、`nms=False`**：OpenCV DNN 按固定 `[1, 4+nc, 8400]` 解码，端到端（图内 NMS）导出格式不兼容。
- 同时写一个 sidecar JSON（供项目显示类别名；ONNX 元数据里虽有 names，但 OpenCV 不直接暴露）：
  ```json
  { "task": "detect", "imgsz": 640, "classes": ["scratch","crack","missing"] }
  ```
  可写成 `tools/yolo_export.py` 自动生成。
- 若导出后 OpenCV 解码全 0 或乱分，先换新版 ultralytics 重新导出（opset 12）——历史上旧导出存在不兼容。

### 4.5 可选：RK3568 / 边缘部署

- RKNN：`yolo export model=best.pt format=rknn imgsz=640`（或 onnx → `rknn-toolkit2` 转换），
  INT8 量化需 100–300 张代表性校准图，转完用 `rknn` accuracy_analysis 对比精度。
- RK3568 上走 `librknnrt` C API；本方案第一步的 ONNX 解码逻辑与 RKNN 输出版式一致（`4+nc` 通道），可复用。
- 本项目当前主程序在 Windows x64；若要长期跑在 RK3568 上，可把 YOLO 推理拆成独立服务/端口，或后续做 Linux 移植。

---

## 5. 在 Vision Node 里怎么用

1. **准备模型**：按第 4 节拿到 `best.onnx` + `classes`（或先下载官方 `yolo11n.onnx` 验证：COCO 80 类）。
2. **上传模型**：左侧「模型库」→ 上传 `.onnx`，填名称/类别（可自动解析）；删除用卡片上的垃圾桶图标。
3. **搭流程**：数据源（图片/视频/文件夹序列）→ **YOLO 目标检测**（识别分类）→ 可选下游算子。
4. **设参数**：选模型、`conf`/`iou`/`imgsz`/`classFilter`，打开 `draw`；场景切换时参数随方案保存。
5. **看结果**：预览图显示框+类名+置信度；右侧命中条显示「YOLO 目标检测 命中 最高 0.97」；
   节点卡片显示「N 处 · 最高 x.xx · 置信度」。`stats.count/classes` 可供条件节点与机器人通信节点使用。
6. **调优**：先调 `conf` 看误检/漏检，再调 `imgsz`；若产品有固定 ROI，后续可加 ROI 参数只检测工位区域。
7. **闭环**：产线误检/漏检图存入 `data/uploads/` → 标注 → 重新训练 → 上传新模型，旧方案换模型即可（无需改图）。

---

## 6. 分阶段实施计划

| 阶段 | 内容 | 产出/验收 | 预估 |
|---|---|---|---|
| **P0 验证** | 下官方 `yolo11n.onnx`（COCO）；写最小 C++/Python 探针用 `cv::dnn` 跑通并测本机耗时 | 能在本机对样例图输出框/类/置信度；确认 OpenCV 5.0 dnn 兼容 | 0.5–1 天 |
| **P1 后端闭环** | `YoloModelStore`（`data/models/yolo/`）+ `/api/ai/models` 增删查 + `YoloDetectOp`（`ops_ai.h`）+ `ops.h` 注册 + `main.cpp` 初始化 | 上传 onnx → API 跑管线返回 `count/boxes`；错误模型有清晰报错 | 2–4 天 |
| **P2 前端接入** | `ParamPanel` 的 `model` 参数类型、`OpPalette` 模型库页签、`OpNode/PreviewPanel` 命中展示、图标 | 画布拖出 YOLO 节点、选模型、参数可存方案、预览有框与命中条 | 1–2 天 |
| **P3 数据/训练** | 标注规范、`tools/yolo_export.py`、训练/评估命令文档、业务数据集首版 | 自定义 2–5 类缺陷模型，测试集 mAP50 ≥ 0.8 且漏检可接受 | 按数据量 1–3 周 |
| **P4 进阶（按需）** | ONNX Runtime/TensorRT 后端；切图推理；`yolo_detect` 框 → 下游 ROI 裁剪算子；RKNN 移植；多模型热切换 | 产线节拍内完成，或 RK3568 部署 | 按需 |

**建议先做 P0**：用官方 COCO 模型 30 分钟验证「ONNX 能进 OpenCV DNN + 解码正确」，再投入后端编码，
避免模型导出格式/OpenCV 版本兼容踩坑。

---

## 7. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| AGPL-3.0 许可 | 闭源商业交付合规风险 | 采购 Ultralytics 企业授权，或换 YOLOX/RT-DETR（需评估改造成本） |
| 缺陷样本不足/偏斜 | mAP 低、误检多 | 预训练微调 + 多工况采集 + 负样本 + 难例挖掘；先做 1–2 类跑通 |
| 大图小缺陷 | 640 输入漏检 | 高 `imgsz`、切图推理（tiling）、或 YOLO 粗定位 + 传统精检 |
| 模型文件大不入库 | 示例方案缺模型 | 模型放 `data/models/yolo/`（已 gitignore），提供下载/导出脚本；示例提示选模型 |
| ONNX 导出版式差异 | 解码全错 | 固定 `opset=12, dynamic=False, nms=False`，P0 先验证；op 内校验输出形状并报错 |
| 推理延迟（CPU） | 节拍不达标 | `imgsz` 降到 416/320 试；切 ONNX Runtime/GPU/RKNN |
| 数据漂移（换料/换灯） | 上线后精度下降 | 产线留存 NG/误检图，定期增量训练；方案里保留传统算子兜底 |

---

## 8. 交付物清单

- 代码：`backend/src/engine/yolo_models.h`、`backend/src/engine/ops_ai.h`、`ops.h`/`main.cpp`/`http_server.cpp` 变更、前端 4 处小改；
- 脚本：`tools/yolo_export.py`（导出 onnx + classes json）、（可选）`tools/yolo_train.md`；
- 文档：本方案 + 算子参数说明（补进 `docs/vision-operator-workflows.md` 或单独页）；
- 模型：业务方训练的 `*.onnx`（不提交仓库，走模型库导入）。


---

## 9. 已落地工业示例（合成数据版）

> 2026-12-21 实现。运行 `python tools/gen_industrial_dataset.py` 生成数据集与示例图，
> 再 `python tools/train_industrial_yolo.py` 训练并导出两个 ONNX 模型到 `data/models/yolo/`。

| 示例 | 管线 | 模型/数据 | 判定与输出 |
|---|---|---|---|
| 划痕检测 | 数据源 → `yolo_detect` | `industrial_v1`（scratch/workpiece）；金属板拉丝 + 1~3 条随机划痕 | 框 + `划痕×N` + 置信度；`count>0` 即 NG |
| 正反面识别 | 数据源 → `yolo_cls` | `frontback_v1`（front/back）；正面大圆孔+三角 LOGO，反面双孔+槽 | 输出 `class`、`confidence`；`expected=正面` 匹配为命中 |
| 工件定位 | 数据源 → `yolo_detect`（`drawCenter`） | `industrial_v1`；传送带 + 3~4 个齿轮工件 | 框 + 编号 + 中心十字；`boxes[]` 含 `cx/cy` 供抓取 |
| 工业件匹配 | 数据源 → 灰度 → `template_match` | `ex-indmatch-scene/mark.png`，3 个十字定位标记 | 模板匹配定位 3 处，传统算法对照组 |

补充：`yolo_detect` 支持 `drawCenter`（中心/编号）与 `labels` 中文显示名；
`yolo_cls` 预处理对齐 Ultralytics `classify_transforms`（短边缩放 + 中心裁剪 + RGB/255，当前版本 mean=0、std=1）。
