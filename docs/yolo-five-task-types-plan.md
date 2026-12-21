# YOLO 五种训练类型补齐方案（pose + OBB + 五类示例）

> 2026-12-21。在已完成 M2（detect / classify / segment）基础上补齐 **pose（姿态关键点）** 与
> **OBB（有向旋转框）**，让五种 YOLO11 训练类型在应用内全部可用，并且**每种类型都有至少一个完整示例**
> （示例数据集 + 示例模型 + 流程示例）。对应设计文档 `docs/yolo-general-industrial-training-design.md`。

## 1. 目标

| 训练类型 | 现状 | 本次 |
|---|---|---|
| detect 目标检测 | ✅ 已有 | 补一个正式示例数据集 |
| classify 整图分类 | ✅ 已有 | 已有示例数据集/模型/流程示例 |
| segment 实例分割 | ✅ 已有 | 已有示例数据集/模型；补流程示例 |
| **pose 姿态关键点** | ❌ | **新增：标注 + 训练 + `yolo_pose` 推理 + 示例** |
| **OBB 有向旋转框** | ❌ | **新增：标注 + 训练 + `yolo_obb` 推理 + 示例** |

**"每种类型至少一个示例"** 按三层同时满足：

| 类型 | 示例数据集（标注训练页） | 示例模型（模型库） | 流程示例（生成示例） |
|---|---|---|---|
| detect | 示例·缺陷检测（划痕/工件，163 张） | `industrial_v1`、划痕检测 v1 | 划痕检测、工件定位（已有） |
| classify | 示例·正反面分类（124 张，已有） | `frontback_v1` | 正反面识别（已有） |
| segment | 示例·划痕分割（80 张，已有） | `mdemoseg1` 示例·划痕分割 v1 | **新增「划痕分割」**（yolo_seg + 示例模型） |
| pose | **新增 示例·拨杆姿态**（100 张，轴心/杆端/基准点） | **新增 示例·拨杆姿态 v1** | **新增「拨杆角度·姿态关键点」** |
| obb | **新增 示例·斜放工件**（100 张） | **新增 示例·斜放工件 v1** | **新增「斜放工件·旋转框」** |

## 2. 数据集与标注格式

### 2.1 数据集元数据

`meta.json`：`task ∈ {detect, classify, segment, pose, obb}`；pose 额外写：

```json
{ "task": "pose", "kptNames": ["轴心", "杆端", "基准点"] }
```

- 创建接口：`POST /api/datasets?name=xx&task=pose&kpts=轴心,杆端,基准点`（`kpts` 逗号分隔；缺省 `点1,点2,点3`）
- `detail()` / `list()` 返回 `task`、`kptNames`；按任务计数（pose 数 boxes，obb 数 obbs）
- `creatableTask()` 放开 `pose` / `obb`；旧数据集缺 task 仍回落 detect

### 2.2 标注 schema（`labels/<uid>.json`）

- **pose**：`boxes: [{cls,x,y,w,h,kpts:[[x,y,v],...]}]`，kpts 数量必须等于 `len(kptNames)`，v=2 表示可见；越界坐标裁剪；数量不符返回 400
- **obb**：`obbs: [{cls,cx,cy,w,h,angle}]`，w/h>1，angle 为角度（度），归一化到 `(-90, 90]`
- 删类 `removeClass` 同步清理 `obbs`；`addImage` 按任务初始化 `obbs: []`

## 3. 标注工作区（DatasetWorkspace.vue）

- 新建数据集弹窗任务单选增加「姿态关键点」「旋转框（OBB）」；选 pose 时显示关键点名称输入框（逗号分隔，默认 `轴心,杆端,基准点`）
- 顶栏任务徽标支持 pose / obb 配色

### 3.1 pose 标注
1. 选「画框+关键点」工具，拖拽画目标框
2. 工具栏显示当前待点关键点（如 `关键点 2/3：杆端`）；在图上按顺序点击 K 个关键点
3. 点满 K 个自动成实例（框 + kpts[cls,x,y,w,h,kpts]），选中、可保存
4. 渲染：框 + 关键点圆圈（带序号）+ 相邻关键点骨架连线；Esc 取消未完成实例；Delete 删除；1–9 改类
5. 右侧「本图姿态」列表：`目标 i · 类 · 关键点数 K/K`；未完成时提示剩余点

### 3.2 OBB 标注
- 「旋转框」工具：拖拽画出初始旋转框（angle=0）
- SVG 渲染旋转矩形；选中时显示：
  - 拖框体移动
  - 拖 4 个角点缩放（局部坐标换算 w/h，中心不变）
  - 拖顶部旋转手柄旋转（atan2 求角度，归一到 (-90,90]）
- 右侧「本图旋转框」列表：`旋转框 i · 类 · w×h · angle°`；Delete / 1–9 同样生效
- 自动保存 payload `{obbs}`；切图前 flush

## 4. 训练链路

### 4.1 train-tools / TrainDialog
- 基础权重与默认尺寸：pose → `yolo11n-pose.pt` / 448；obb → `yolo11n-obb.pt` / 448（classify 224、detect/segment 448 不变）
- `train-tools.cjs` 的 base 兜底正则已含 `-pose|-obb`，新增任务映射即可
- TrainDialog：标题任务名、表单默认值、指标卡（pose/obb 显示 mAP50 / mAP50-95 / P·R）

### 4.2 worker 导出（`tools/yolo_train_worker.py`）

| task | 导出 | data.yaml 额外字段 |
|---|---|---|
| pose | `cls cx cy w h kx1 ky1 2 ...`（全部归一化） | `kpt_shape: [K, 3]`；训练参数加 `fliplr=0.0` 避免关键点左右翻转语义错乱 |
| obb | `cls x1 y1 x2 y2 x3 y3 x4 y4`（由 cx,cy,w,h,angle 算四角并归一化） | 同 detect |

- 四角公式与 Ultralytics `xywhr2xyxyxyxy` 对齐：
  `a=angle·π/180；dxw=(w/2)cos a，dyw=(w/2)sin a；dxh=-(h/2)sin a，dyh=(h/2)cos a；p1..p4 = c ± (dxw±dxh, dyw±dyh)`
- 校验：pose 至少一个 kpts 完整的实例；obb 至少一个 obb；类别数/坐标合法性
- 指标：mAP50 / mAP50-95 / P / R（`metrics/mAP50(B)` 口径，读取 `collect_metrics` 现有逻辑）
- sidecar：`task:"pose"` 加 `kptNames`；`task:"obb"`；`done` 事件带 task/kptNames

### 4.3 ONNX 输出（已探针确认）
- pose（COCO 1 类 17 点）：`[1, 56, 4116]` = `4 + nc + 3K`（K=17、nc=1）；x/y/conf 位于 `letterbox` 后的输入像素坐标系
- obb（DOTA 15 类）：`[1, 20, 4116]` = `4 + nc + 1`（最后一通道为角度，弧度制；实现前再探针确认角度范围与数值，与 Ultralytics predict 对比）

## 5. 推理算子（`backend/src/engine/ops_ai.h`）

### 5.1 `yolo_pose`
- 参数：`aiModel`、`conf` 0.25、`iou` 0.45、`imgsz` 448、`maxCount` 20、`classFilter`、`kptConf` 0.5、`draw`
- 解码：box/class 同 detect；NMS 后对每个保留项取 `kpt = [x, y, conf]*K`，坐标从 letterbox 输入空间换算回原图
- 计算：`kpts` 像素坐标；若 K≥3，输出 `angle` = ∠(kpt0→kpt2 基准, kpt0→kpt1 目标) 的角度（拨杆角度）；`kptNames` 来自 sidecar
- stats：`count/hit/best/classes/boxes[{cls,conf,x,y,w,h,cx,cy,kpts,angle}]/kptNames/angle/model`
- 绘制：框 + 骨架连线 + 关键点（序号/置信度）+ 角度文字

### 5.2 `yolo_obb`
- 参数：`aiModel`、`conf` 0.25、`iou` 0.45、`imgsz` 448、`maxCount` 50、`classFilter`、`draw`
- 解码：`[1, 4+nc+1, N]`：前 4 为 cx,cy,w,h（输入像素），4..4+nc 为类别分数，最后为角度（弧度）；换算到原图
- NMS：按类别做旋转框 IoU（`cv::RotatedRect` + `cv::rotatedRectangleIntersection` 求交面积）；也可先 AABB NMS 兜底
- stats：`count/hit/best/classes/boxes[{cls,conf,cx,cy,w,h,angle,points:[[x,y]×4]}]/model`
- 绘制：旋转框 + 类名/置信度/角度

注册到 `registerAiOps`。

## 6. 前端使用侧

- `ParamPanel.vue`：`AI_TASK_BY_OP` 增加 `yolo_pose: pose`、`yolo_obb: obb`；模型下拉按 task 过滤；上传 ONNX 带 task；LABELS 补 `angle`（角度°）、`kpts` 等中文
- `OpNode.vue` hitDetail：
  - `yolo_pose`：`N 处 · 最高 x.xx · 角度 y°`
  - `yolo_obb`：`N 处 · 最高 x.xx · 旋转框`
- `PreviewPanel.vue`：命中条 detail 对 pose/obb 显示 `count + best (+ angle)`
- `App.vue` `onUseTrainedModel`：task→op 增加
  - pose：`yolo_pose` 参数 `{aiModel, conf:0.25, iou:0.45, imgsz:448, maxCount:20, classFilter:'', kptConf:0.5, draw:true}`
  - obb：`yolo_obb` 参数 `{aiModel, conf:0.25, iou:0.45, imgsz:448, maxCount:50, classFilter:'', draw:true}`
  - 方案名 `… 姿态方案 N` / `… 旋转框方案 N`
- `DEMO_SCHEMES` 新增 3 项：
  - `scratchseg` 划痕分割：`yolo_seg` + `modelTask:'segment'` + `modelMatch:'mdemoseg1'`（sampleKey `scratch`）
  - `pose` 拨杆角度·姿态：`yolo_pose` + `modelTask:'pose'` + `modelMatch:'demopose|拨杆'`，`sampleKey:'pose'`
  - `obb` 斜放工件·旋转框：`yolo_obb` + `modelTask:'obb'` + `modelMatch:'demoobb|斜放'`，`sampleKey:'obb'`
  - `generateDemo` 的「未找到模型」提示文案按任务扩展

## 7. 合成数据与示例

### 7.1 `tools/gen_industrial_dataset.py` 新增

**pose「拨杆姿态」（100 张：train 80 / val 20）**
- 640×480 面板底图（暗色金属 + 噪声）；底座圆心（轴心）+ 拨杆（由轴心指向杆端，长 ~110px，角度在竖直 ±55° 内随机）+ 上方固定基准刻度点
- 标注：`boxes:[{cls:0,x,y,w,h,kpts:[[轴心x,轴心y,2],[杆端x,杆端y,2],[基准点x,基准点y,2]]}]`；类名「拨杆」
- 示例图 `ex-pose-scene.png`（杆偏转约 25°）；`data/yolo_dataset/pose/data.yaml` 带 `kpt_shape: [3,3]`

**obb「斜放工件」（100 张：train 80 / val 20）**
- 传送带底图 + 2~4 个长条金属件（约 120×36，随机旋转 -80°~80°，带凹槽/高光，互不重叠）
- 标注即构造参数：`obbs:[{cls:0,cx,cy,w,h,angle}]`；类名「工件」
- 示例图 `ex-obb-scene.png`（3 个不同倾角工件）；`data/yolo_dataset/obb/data.yaml`

### 7.2 `tools/seed_demo_datasets.py` 扩展
- 新增导入：
  - 「示例·缺陷检测」（detect，`data/yolo_dataset/detect`，类 划痕/工件，163 张）
  - 「示例·拨杆姿态」（pose，`data/yolo_dataset/pose`，类 拨杆，kptNames 轴心/杆端/基准点，100 张）
  - 「示例·斜放工件」（obb，`data/yolo_dataset/obb`，类 工件，100 张）
- 幂等：同名数据集已存在跳过

### 7.3 示例模型（`data/models/yolo/`，本地不入库）
- pose：`mdemopose1`「示例·拨杆姿态 v1」—— worker `--task pose --epochs 40 --imgsz 448 --base yolo11n-pose.pt`
- obb：`mdemoobb1`「示例·斜放工件 v1」—— worker `--task obb --epochs 30 --imgsz 448 --base yolo11n-obb.pt`
- 训练后核对指标与 `yolo_pose` / `yolo_obb` 真图推理（示例图命中数、角度合理）

## 8. 分阶段实施与工作量

| 阶段 | 内容 | 预估 |
|---|---|---|
| P1 数据基座 | dataset_store pose/obb schema + kptNames + API；编译 & curl 校验 | 0.5 天 |
| P2 标注 UI | 新建弹窗两项；pose 关键点标注；obb 旋转框（画/移/缩放/旋转）；保存加载 | 1.5–2 天 |
| P3 训练 + 推理 | worker pose/obb 导出与指标；探针复核；`yolo_pose`/`yolo_obb` 算子与绘制；TrainDialog/ParamPanel/OpNode/Preview/App 接入 | 1.5 天 |
| P4 示例 + 验证 | 合成数据与示例图、seed 脚本、训练 pose/obb 示例模型、DEMO_SCHEMES 三项、五类端到端冒烟、构建时间戳、提交推送 | 1 天 |

合计约 4–5 天。

## 9. 验收标准

1. API：`POST /api/datasets?task=pose&kpts=...` 成功；pose kpts 数量不符 / obb 非法返回 400；旧数据集无回归
2. 标注 UI：pose 画框 + 点满关键点后自动保存（labels 里 kpts 数量 = K）；obb 拖拽生成、旋转手柄改角度、角点缩放后保存；无控制台错误
3. 训练：UI 用「示例·拨杆姿态」训练 → 模型 `task=pose`；「示例·斜放工件」→ `task=obb`；指标卡正常
4. 推理：`yolo_pose` 在示例图输出 count/angle 且绘制骨架；`yolo_obb` 输出旋转框与角度且绘制正确（目检导出图）
5. 示例覆盖：五种训练类型各自至少有 1 个示例数据集 + 1 个可用示例模型 + 1 个「生成示例」流程示例，全部能生成并出结果
6. 回归：detect/classify/segment 原有训练与推理不回归
7. 构建：前端 bundle 新于源码；后端 exe 新于头文件

## 10. 风险与注意

- **pose 解码**：需探针确认 keypoint 通道布局与坐标是否在 letterbox 输入空间（COCO 17 点已验证通道数 = 4+nc+3K）；坐标换算用与 box 相同的 `(x - pad)/scale`
- **OBB 角度**：模型输出为弧度且范围可能为 `[-π/4, 3π/4)` 等；须先与 Ultralytics `xywhr2xyxyxyxy` 对照验证，再决定展示归一化
- **pose 训练**：data.yaml 必须带 `kpt_shape`；关闭左右翻转（`fliplr=0`）保证关键点顺序语义；合成数据样本量 100 张对 3 点姿态足够
- **OBB NMS**：旋转框 IoU 用 `cv::rotatedRectangleIntersection` 计算；注意角度周期等价
- 标注交互只在新增任务分支，detect/segment 原逻辑不改；模型/数据/示例模型均本地生成不入库
- 训练 CPU 耗时：pose 100 张 40 轮约 3–6 分钟、obb 100 张 30 轮约 4–8 分钟（可调小用于冒烟）

---

## 11. 实现状态（2026-12-21 已完成并验证）

**后端**
- `dataset_store.h`：task 扩展为 detect/classify/segment/pose/obb；创建接口支持 `kpts=轴心,杆端,基准点`（缺省 点1/点2/点3）；pose 标注 `boxes:[{cls,x,y,w,h,kpts:[[x,y,v]×K]}]`（数量不符返回 400）、obb 标注 `obbs:[{cls,cx,cy,w,h,angle}]`（angle 归一到 (-90,90]）；`removeClass` 同步清理 obbs；detail 返回 `kptNames`。
- `ops_ai.h`：新增
  - `yolo_pose`：输出 `[1, 4+nc+3K, N]`；关键点在 letterbox 输入坐标系，按 `(x-pad)/scale` 还原；K≥3 时输出 `angle = ∠(kpt0→kpt2, kpt0→kpt1)`；绘制框/骨架/编号关键点/角度；参数 `aiModel/conf/iou/imgsz/maxCount/classFilter/kptConf/draw`。
  - `yolo_obb`：输出 `[1, 4+nc+1, N]`（最后通道角度弧度，弧度制范围符合 Ultralytics）；`ang2deg` 归一化展示；旋转框 IoU NMS（`rotatedRectangleIntersection`+凸包求交面积）；输出 `boxes[{cls,conf,cx,cy,w,h,angle,points×4}]`；绘制旋转框/中心点/角度标签；参数 `aiModel/conf/iou/imgsz/maxCount/classFilter/draw`。
- `yolo_models.h`：Item 解析 sidecar `kptNames`，list 返回。
- Probe 结论：COCO pose 输出 (1,56,4116)=4+1+51；DOTA obb (1,20,4116)=4+15+1；关键点坐标换算与 Ultralytics 结果逐像素吻合（zidane.jpg kpt0 648,352.4）。

**前端**
- 新建数据集弹窗加入「姿态关键点 pose」（附关键点名称输入）与「旋转框 OBB」。
- `DatasetWorkspace.vue`：pose 模式（拖拽画框 → 依次点击 K 个关键点（工具栏显示当前点名）→ 点满自动成实例；SVG 骨架/编号/草稿点；Esc 取消）；obb 模式（拖拽创建、SVG 旋转框、拖动移动、四角点缩放、上方旋转手柄、右侧 w×h/角度列表、Delete/1–9）；保存/加载/计数/校验按任务分支。
- `train-tools.cjs`/`TrainDialog.vue`：pose→`yolo11n-pose.pt`、obb→`yolo11n-obb.pt`，默认 imgsz 448；任务标题/提示/指标卡。
- `App.vue`：`onUseTrainedModel` 按任务建 `yolo_pose`/`yolo_obb` 方案（`… 姿态方案/旋转框方案`）；`DEMO_SCHEMES` 新增「划痕分割」「拨杆角度·姿态关键点」「斜放工件·旋转框」三项（接示例模型）；`ParamPanel` 按任务过滤/上传 task；`OpNode`/`PreviewPanel` 命中显示（姿态角度 / 旋转框角度）。

**训练 worker**
- `export_pose`（YOLO pose 文本 + `kpt_shape: [K,3]`，训练加 `fliplr=0`）；`export_obb`（四角点，与 Ultralytics `xywhr2xyxyxyxy` 同顺序）；sidecar 写 `kptNames`（pose）；指标 mAP/P/R 通用。

**示例（五种训练类型齐全）**
- 数据/示例图：`gen_industrial_dataset.py` 新增 pose（80/20，拨杆：轴心/杆端/基准点）、obb（80/20，斜放长条件）；示例图 `ex-pose-scene.png`、`ex-obb-scene.png` 入库。
- 示例数据集（`seed_demo_datasets.py` 已导入）：示例·缺陷检测(detect,163)、示例·正反面分类(classify,124)、示例·划痕分割(segment,80)、示例·拨杆姿态(pose,100)、示例·斜放工件(obb,100)。
- 示例模型（`data/models/yolo/`，本地不入库）：
  - `mdemopose1` 示例·拨杆姿态 v1：15 轮@448 285s，mAP50 1.0 / mAP50-95 0.977 / P 0.997 / R 1.0；示例图命中 1 处、角度 22.0°。
  - `mdemoobb1` 示例·斜放工件 v1：15 轮@448 268s，mAP50 1.0 / mAP50-95 0.842 / P 0.999 / R 1.0；示例图命中 3 处（角度 58°/18°/56° 与真值一致，含宽高对调等价）。
  - 已有：`industrial_v1`/`mmxwy2u28`(detect)、`frontback_v1`(classify)、`mdemoseg1`(segment)。

**验证**
- API：pose 关键点数不符 400；obb 保存/归一化/删类清理通过。
- 标注 UI 冒烟：pose 画框+3 点自动成实例并保存（boxes 1→2，Delete 后回落 1）；obb 拖拽创建+旋转手柄后保存（obbs 4→5，角度 -83.7°，Delete 回落 4）；无控制台错误。
- 推理：`yolo_pose` 用 COCO 模型校验关键点与 Ultralytics 吻合；`yolo_obb` 用 DOTA 模型无异常；自训模型输出图目检：姿态骨架/角度、旋转框贴合均正确。
- UI 训练：姿态/旋转框 1 轮快速冒烟均正常注册模型并自动建 `yolo_pose` / `yolo_obb` 方案（测试模型已删）。
- 生成示例：划痕分割（4 处）、拨杆角度·姿态关键点（1 处、角度 22.0°）、斜放工件·旋转框（3 处、58°）全部生成成功；测试方案已清理。
- 构建：后端 exe 16:35 新于头文件 16:33；前端 bundle 16:54 新于源码 16:38。

---

## 12. 示例 ↔ 训练类型对应关系优化（2026-12-21）

- `App.vue` 抽出统一的 `TRAIN_TASK_ORDER` / `TRAIN_TASK_META`（目标检测 detect、整图分类 classify、实例分割 segment、姿态关键点 pose、旋转框 OBB：中文名、短标签、推荐示例数据集、标注说明），示例弹窗、生成提示与方案命名共用。
- 「生成示例方案」弹窗改为按训练类型分组：
  - 每类左侧类型标签（配色与数据集任务徽标一致），右侧对应示例卡片；卡片显示示例名、说明、算子与「模型就绪 / 模型待训练」。
  - 目标检测：划痕检测、工件定位；整图分类：正反面识别；实例分割：划痕分割；姿态关键点：拨杆角度；旋转框 OBB：斜放工件；其余归入「传统视觉示例」「视频示例」。
  - 模型匹配复用 `findDemoModel`（task + 名称/ID 正则）；打开弹窗时刷新模型库并优先选中首个就绪的类型示例；未就绪时禁用「生成」，提供「去标注训练」按钮并提示对应示例数据集。
- 示例名精简为「拨杆角度」「斜放工件」（类型由分组标签体现）；生成成功提示附带训练类型，如「已生成「斜放工件示例 1」（旋转框 OBB）」。
- 标注训练页数据集下拉显示「名称 · 训练类型」；顶栏「生成示例」提示文案修正为可编辑 / 可删除 / 可重新生成。
- 验证（无头 Electron + 真实后端）：六种 YOLO 示例逐一生成成功并绑定对应模型（industrial_v1 detect ×2、frontback_v1 classify、mdemoseg1 segment、mdemopose1 pose、mdemoobb1 obb）；模拟模型库为空时 6 张卡片显示「模型待训练」、生成按钮禁用、「去标注训练」可切到标注训练工作区；弹窗修复 flex-wrap 纵向换列导致的横向溢出（scrollWidth == clientWidth）。
