# YOLO 通用训练平台实施计划（M2）

> 2026-12-21。对应设计文档 `docs/yolo-general-industrial-training-design.md`。
> 本计划细化 **M2（任务化基座 + 整图分类 + 实例分割）** 的文件级改造、接口、验收标准；
> M3/M4 给出任务清单。所有改动保持对现有 detect 数据集与方案 100% 兼容。

## 1. 目标与范围

**目标**：数据集按任务类型（detect / classify / segment，后续 pose / obb / anomaly）组织；
标注工作区、训练 worker、模型库、推理算子按任务联动；训练完自动注册并在流程画布里选用。

**M2 交付**：
- P0 任务化基座：`task` 字段贯穿 数据集 → 标注 → 训练 → sidecar → 模型库 → 推理算子
- P1a **整图分类**（classify）：整图打标 → 分类训练 → `yolo_cls` 使用
- P1b **实例分割**（segment）：多边形标注 → 分割训练 → 新算子 `yolo_seg`（掩膜/面积）使用

**不做**（留 M3+）：OBB、pose 关键点、anomaly、每类指标对比、数据集导入导出、TensorRT/RKNN。

## 2. 数据流

```
数据集(task) ──► 标注工作区(按 task 切工具) ──► labels/<uid>.json(按 task 的 schema)
      │
      └─► 训练 worker(--task) ──► YOLO 格式导出 ──► 训练 ──► ONNX + sidecar(task/classes/labels/metrics)
                                                                      │
                                                          模型库 data/models/yolo/
                                                                      │
                                    yolo_detect / yolo_cls / yolo_seg 算子 ◄── 参数面板按 task 过滤模型
                                                                      │
                                                                方案画布 + 预览/命中条
```

## 3. 里程碑与工作量

| 里程碑 | 内容 | 预估 | 依赖 |
|---|---|---|---|
| **A. 任务化基座（P0）** | dataset `task` / label schema / API / sidecar / 前端任务徽标 | 0.5–1 天 | — |
| **B. 整图分类** | 打标 UI + classify 导出训练 + `yolo_cls` 使用闭环 | 1–1.5 天 | A |
| **C. 实例分割** | 多边形标注 + segment 导出训练 + `yolo_seg` 解码/掩膜 | 2–3 天 | A |
| **D. 回归与冒烟** | detect 回归、三类任务端到端、时间戳/构建校对 | 0.5 天 | B、C |
| **M3** | OBB、pose、每类指标/混淆矩阵、模型对比 | 3–5 天 | M2 |
| **M4** | anomaly(PatchCore)、COCO/YOLO 导入导出、SAM 辅助、ONNX Runtime/RKNN | 按需 | M3 |

## 4. 里程碑 A：任务化基座

### 4.1 数据与存储（`backend/src/engine/dataset_store.h`）

- `meta.json` 增加 `task`（默认 `"detect"`；新建后不可改，可改名）
  - 新建：`POST /api/datasets?name=xx&task=classify`，`task ∈ {detect, classify, segment}`（其余先拒）
  - `detail()` 返回 `task`、每图 `boxCount`（兼容字段）+ `labelCount` + `labeled`（按任务计算）
  - `list()` 返回 `task`、`classCount`、`imageCount`、`labeledCount`
- 标注校验按 task：
  - `detect`：`boxes:[{cls,x,y,w,h}]`（现状不变）
  - `classify`：`{classId:int}`（-1=未标；只允许单个类）
  - `segment`：`polygons:[{cls, points:[[x,y],...]}]`（≥3 点，坐标裁剪到图像范围；后端按多边形自动算 bbox/面积辅助字段可选）
  - 其它字段写入时忽略；不合法的 cls/点数返回 400
- `removeClass(idx)` 同步清理三类任务的标注（boxes/polygons 偏移、classify 的 classId 前移或置 -1）

### 4.2 前端数据集 UI（`DatasetWorkspace.vue` + 样式）

- 新建数据集弹窗：名称 + 任务类型单选（`检测框 / 整图分类 / 实例分割`，其余显示"即将支持"禁用）
- 数据集栏显示任务徽标；计数按任务：分类显示"已标/总数"，分割显示"多边形数"
- 画布/右侧面板按 `task` 分支渲染（detect 路径保持原样）

## 5. 里程碑 B：整图分类（classify）

### 5.1 标注交互（`DatasetWorkspace.vue`）

- 分类模式：隐藏标注画布，左侧图片列表 + 状态点；中间显示大图预览，右侧「类别选择」按钮组
  （点击类别即标、快捷键 1–9 对应类别、`-` 清除）；切图自动保存
- 过滤：全部 / 未标 / 已标；支持"批量把选中图标为当前类"（可选，若实现成本低则做）

### 5.2 训练导出（`tools/yolo_train_worker.py`）

- 读 `meta.json.task`；`--task` 与数据集一致校验
- classify 导出：`work/classify/{train,val}/class_<i>/<uid>.<ext>`（目录名用 `class_i` 规避中文路径问题；
  需 2 类以上，每类 train/val 至少 1 张，样本过少给错误提示）；data 直接传 `work/classify` 目录
- 基础权重：`yolo11n-cls.pt`（默认 imgsz 224，epochs 默认 30，batch 16）
- 指标：top1/top5 accuracy（`trainer.metrics` 或 `results.csv`），写入 sidecar `metrics`
- sidecar：`{name, task:"classify", imgsz, classes:[class_0 的原始中文...], labels:同 classes, metrics}`
- 导出 ONNX 静态 (1,3,imgsz,imgsz)；注意已确认本版预处理是 **RGB/255（mean=0,std=1）**，
  `yolo_cls` 已有该实现，回归验证即可

### 5.3 训练对话框（`TrainDialog.vue`）

- 打开时读取/传入数据集 `task`：显示任务标签；基础权重文案按任务切换（`yolo11n.pt` ↔ `yolo11n-cls.pt` ↔ `yolo11n-seg.pt`）
- classify 下 imgsz 默认 224、epochs 默认 30；提示"分类数据集每类建议 ≥ 20 张"
- 完成弹窗指标卡按任务显示（detect: mAP50/50-95/P/R；classify: top1/top5）

### 5.4 使用侧

- `ParamPanel.vue` 模型下拉按节点算子过滤任务：
  `yolo_detect→detect`，`yolo_cls→classify`，`yolo_seg→segment`
- 模型为空时提示上传/训练引导
- `yolo_cls` 已满足：`class` / `confidence` / `expected` / `hit`；命中条与节点 hitDetail 已有分类分支

## 6. 里程碑 C：实例分割（segment）

### 6.1 多边形标注（`DatasetWorkspace.vue`）

- 工具栏新增「多边形」工具：单击加点、双击/Enter 闭合、Esc/右键取消；闭合多边形要求 ≥3 点
- 选中多边形：高亮；顶点可拖拽；Delete 删除；1–9 切换类别（沿用现有类色板）
- 渲染：用现有 SVG 覆盖层画 `<polygon>`（不用容器事件拦截画布缩放/平移）；拖拽顶点时按 `imgPoint` 坐标换算
- 自动保存：沿用 600ms 防抖，payload 切为 `{polygons}`；切图前 flush
- 列表：右侧「本图多边形」显示每项类别+面积（像素²），点击定位

### 6.2 训练导出（worker）

- 读 `polygons`：坐标归一化后写 `cls x1 y1 x2 y2 ...`（≥3 点，顺序保持），无多边形的图写空 txt 作负样本
- 基础权重 `yolo11n-seg.pt`；导出 ONNX static, opset 12, `nms=False`
- 指标：沿用 mask mAP（`metrics/mAP50(M)` 等）写 sidecar
- sidecar：`task:"segment"`，classes/labels 同现有

### 6.3 推理算子 `yolo_seg`（`backend/src/engine/ops_ai.h`）

- 参数：`aiModel`（model，primary）、`conf` 0.25、`iou` 0.45、`imgsz` 640、`maxCount` 20、
  `classFilter` 空、`maskThresh` 0.5、`minArea` 0、`draw` true
- 预处理：复用 letterbox（114 灰边）
- 解码：YOLO11-seg ONNX 输出两路——`[1, 4+nc, N]`（框+类）与 `[1, 32, H/4, W/4]` 原型 +
  `[1, nc+32, N]` 掩膜系数；先按 detect 方式解码框+NMS，再对保留项：
  `mask = sigmoid(Σ coeff_k · proto_k)` → 裁到框内 → 二值化（阈值）→ 统计 **像素面积**、外接框
  （若 ONNX 输出布局与预期不同，先写探针脚本确认——参考之前分类预处理的调研方式）
- stats：`count / hit / best / classes / boxes[{cls,conf,x,y,w,h,cx,cy,area,areaRatio}] / maxAreaRatio / totalArea / ms`
- 绘制：半透明掩膜 + 轮廓 + 标签；`drawCenter` 不要求
- 注册：`registerAiOps` 加入；`ops.h` 不需要额外包含

### 6.4 前端使用侧

- `OpNode.vue` hitDetail：`yolo_seg` → `N 处 · 类别×n · 最高 x.xx · 最大占比 x%`
- `PreviewPanel.vue` 命中条 detail：显示 `count/best/maxAreaRatio`
- `ParamPanel.vue`：LABELS 增加 `area/areaRatio/maxAreaRatio/totalArea` 中文解释；
  上传 ONNX 时按节点算子传 `task=segment|classify|detect`

### 6.5 示例数据（便于验证与演示）

- `tools/gen_industrial_dataset.py` 增加导出 **分割标注**（合成划痕已知线段 → 生成细长多边形，
  写入 `polygons` 与 YOLO-seg txt）；`tools/seed_demo_datasets.py` 通过 API 创建：
  - 「示例·正反面分类」：从 `data/yolo_dataset/cls` 导入（整图类标）
  - 「示例·划痕分割」：从生成的分割标注导入（polygons）
- 两个示例数据集只落本地 `data/datasets`（gitignore）

## 7. 里程碑 D：验收标准（冒烟）

| 项 | 判据 |
|---|---|
| 兼容 | 现有 detect 数据集 `UI训练测试` 正常打开/标注/训练；现有方案推理无回归 |
| API | `POST /api/datasets?task=classify` → `detail.task=classify`；非法 task 返回 400；classify 写 `boxes` 被忽略/拒；segment 少于 3 点被拒 |
| 分类闭环 | 建分类数据集 → 界面打标 20+ 图 → 训练 5–10 轮 → 模型 `task=classify` → `yolo_cls` 节点选它 → 正面命中、反面未命中 |
| 分割闭环 | 建分割数据集 → 多边形标注保存 → 训练小轮数 → 模型 `task=segment` → `yolo_seg` 节点 → `count/boxes[].area` 有值、结果图有掩膜 |
| UI | 分类模式无画布、点击类别即保存；分割多边形顶点可拖、Delete 可删、切图自动保存 |
| 构建 | 前端 `npm run build` 通过，bundle 新于源码；后端 `cmake --build build --config Release` 通过，exe 新于头文件 |
| 无错 | 控制台无 error，训练日志无 ANSI 残留、进度不越界 |

## 8. M3 / M4 任务概览

**M3**
- **OBB**：旋转框标注（拖拽+旋转手柄）；worker 导出四角点；`yolo_obb` 算子（`angle/cx/cy`）；模型按 task 过滤
- **pose**：数据集配置 `kptNames`；框+关键点顺序点选；worker 写 `kpt_shape`/`flip_idx`；`yolo_pose` 算子输出 `kpts` 并画骨架；提供角度计算字段或下游算子
- **评估**：每类 AP / 混淆矩阵 / PR 曲线（读取 `results.csv`），训练后对话框展示；模型对比
- **数据集**：固定验证集比例/种子；重复图检测；数据健康度检查（类别样本过少/无标注图比例）

**M4**
- **anomaly**：新增 `task=anomaly`（只标 OK/NG，训练只用 OK）；Python PatchCore worker 输出特征库 + 阈值；
  推理算子 `yolo_anomaly` 输出分数+热力图（ONNX 或独立服务）
- **导入导出**：COCO JSON / YOLO txt 数据集导入导出
- **辅助标注**：SAM 点选生成多边形；复制/粘贴标注；跨图标签批量操作
- **部署**：ONNX Runtime / OpenVINO / TensorRT / RKNN 导出预设；`yolo26n` 系列基础权重选项

## 9. 风险与注意

1. **分割 ONNX 输出布局**需先做探针（YOLO11-seg 双输出 + 原型矩阵）；确认输出名/维度后再写算子。
2. **分类数据集目录命名**（中文路径/类别名）用 `class_i` 映射，sidecar 保留中文显示名。
3. 现有 `detail()` 的 `boxCount` 字段被前端列表/过滤依赖，保留兼容并补充任务相关字段。
4. 标注交互改动只在新增任务分支；detect 走原逻辑，避免回归。
5. 训练子进程仍清代理变量；模型/数据集目录均已 gitignore。
6. Ultralytics 许可证（AGPL-3.0 / 企业授权）不变。

## 10. 实施顺序（每步可独立验证）

1. `dataset_store.h` task/schema/API + 重新编译（curl 验证）
2. `DatasetWorkspace.vue` 任务化：新建弹窗、任务徽标、classify 标注模式
3. `TrainDialog.vue` 任务显示/默认值；`train-tools.cjs` 传 task；worker classify 导出/训练/指标/sidecar
4. 分类端到端（界面→训练→`yolo_cls` 推理）
5. `ops_ai.h` 增加 `yolo_seg` + 探针确认输出；注册；编译
6. `DatasetWorkspace.vue` 多边形标注；worker segment 导出
7. `OpNode`/`PreviewPanel`/`ParamPanel` 分割展示与模型过滤
8. 示例数据集脚本；detect/classify/segment 三轮端到端冒烟；构建时间戳校对；提交推送

---

## 11. M2 实现状态（2026-12-21 已完成并验证）

**后端**
- `dataset_store.h`：`meta.json` 增加 `task`（detect/classify/segment，默认 detect）；`POST /api/datasets?name=&task=`（非法 task 返回 400）；标签按任务校验保存：detect `boxes`、classify `classId`（-1 未标）、segment `polygons`（≥3 点，少点返回 400）；`detail()/list()` 返回 `task` 及按任务计算的 `boxCount/labelCount/labeled`（classify 附带 `classId`）；删类同步清理三类标签并前移索引/分类置未标。
- `ops_ai.h`：新增 `yolo_seg`（OpenCV DNN；letterbox 114 预处理；`output0 [1,4+nc+32,N]` + `output1 [1,32,H/4,W/4]`；按类 NMS → 掩膜 `sigmoid(Σcoeff·proto)` → 裁剪/缩放/二值化 → `area/areaRatio/maxAreaRatio/totalArea`；半透明掩膜+轮廓+框+面积标签绘制）。参数：`aiModel/conf/iou/imgsz/maxCount/classFilter/maskThresh/minArea/draw`。注册于 `registerAiOps`。

**训练链路**
- `train-tools.cjs`：读数据集 `meta.task`，传 `--task`；按任务兜底基础权重（`yolo11n.pt` / `-cls.pt` / `-seg.pt`）与默认 imgsz（分类 224）。
- `yolo_train_worker.py`：按 task 加载标注与导出——detect 框；segment YOLO-seg 多边形；classify 目录 `train/val/class_i` 分层 80/20，要求 ≥2 类且每类 ≥2 张；指标按任务（classify: top1/top5；segment: mask mAP 优先 M 指标）；sidecar 写 `task/modelClasses/metrics`；`done` 事件带 task。

**前端**
- `DatasetWorkspace.vue`：新建数据集弹窗（任务单选）；顶栏任务徽标；classify 模式（大图 + 类别按钮/快捷键 1–9/0 清除，点击即保存）；segment 模式（SVG 多边形：逐点点击、双击/回车闭合、Esc 取消、顶点拖拽、Delete 删除、右侧多边形列表显示像素面积）；detect 路径保持原样；`openTrain` 按任务校验。
- `TrainDialog.vue`：按数据集任务显示标题、默认基础权重/imgsz、指标卡（Top-1/Top-5 或 mAP/P·R）。
- `App.vue`：`onUseTrainedModel` 按任务创建 `yolo_detect`/`yolo_cls`/`yolo_seg` 方案。
- `ParamPanel.vue`：模型下拉按算子过滤 task（detect/classify/segment）；上传 ONNX 按算子带 task；补充分割字段中文标签。
- `OpNode.vue` / `PreviewPanel.vue`：`yolo_seg` 命中显示（N 处 · 类别 · 最高置信度 · 最大占比）。

**示例与验证**
- `tools/gen_industrial_dataset.py` 新增 `seg` 数据集（60/20 张，136 多边形）与 `draw_scratch` 返回多边形；`tools/seed_demo_datasets.py` 导入「示例·正反面分类」(124 张) 与「示例·划痕分割」(80 张) 两个应用内数据集（已跑）。
- 实测：分类 UI 训练 3 轮@224 17.2s → Top-1 1.0，用模型建方案后 `yolo_cls` 命中「正面」0.99997；分割 18 轮@448 396.8s → mAP50 0.996 / mAP50-95 0.705，`yolo_seg` 实测 ex-scratch-scene 命中 5 处、最大占比 0.64%，输出图掩膜正确（示例模型 `mdemoseg1` 已注册）；detect 回归 1 轮训练正常。
- 踩坑：`cv::threshold` 输入 CV_32F 输出仍是 CV_32F，直接 `findContours` 会抛异常导致管线静默无 stats；需先 `convertTo(CV_8U, 255)` 再阈值化。
