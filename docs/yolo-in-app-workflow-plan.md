# 在 Vision Node 内闭环：标注 → 训练 → 使用

> 目标：不离开应用完成「导入图片 → 画框标注 → 训练 YOLO → 自动入库 → 在画布上使用」。
> 原则：**标注/训练是独立工作区，推理/使用沿用现有节点流程**；训练交给 Python 子进程，
> C++ 后端只负责数据集存取与推理，不引入 torch 依赖。

---

## 1. 总体流程

```
图片导入/从数据源抓图 → 标注工作区（画框、选类别）→ 数据集切分 train/val
        → 训练面板（选数据集/超参，Electron 主进程调 Python worker）
        → 自动导出 ONNX + sidecar → 写入 data/models/yolo/ → 模型库自动出现
        → 画布 YOLO 检测节点选新模型 → 调阈值 → 命中/NG
```

---

## 2. UI 设计（同一窗口内切换）

顶部模式切换：**「流程方案」**（现有 Vue Flow 画布） ↔ **「标注训练」**（新增工作区）。

```
┌────────────── 标注训练工作区 ──────────────────────────────────────────────┐
│ [数据集: 划痕_v1 ▼] [新建] [导入图片] [从当前数据源抓图]   train 100 / val 25 │
├──────────────┬──────────────────────────────────────────┬──────────────────┤
│ 图片列表      │          标注画布（canvas）               │ 类别 / 标注列表   │
│ □ img_001  已标 │   ┌────────────────────────────┐         │ 1 划痕  ● #f56c6c │
│ □ img_002  未标 │   │ 图片 + 已画框 + 类名标签    │         │ 2 缺口  ● #4a9eff │
│ □ img_003  已标 │   │ 拖拽画框 / 选中移动缩放     │         │ [+ 添加类别]      │
│ ...           │   └────────────────────────────┘         │ 本图框：3 个       │
│               │  A/D 上一张下一张 · 滚轮缩放 · Del 删除     │ □ 划痕 0.92 ×     │
├──────────────┴──────────────────────────────────────────┴──────────────────┤
│ [划分 train/val] [保存]                [训练模型...]                          │
└───────────────────────────────────────────────────────────────────────────┘
```

### 2.1 标注工作区
- **左侧**：数据集下拉（新建/重命名/删除）；图片列表（缩略图、已标/未标、框数）；「导入图片」支持一次多选；「从当前数据源抓图」把源/结果帧加进数据集（NG 图回灌）。
- **中间标注画布**（HTML Canvas，独立于 Vue Flow）：
  - 左键拖拽画矩形框；选中框后拖动移动、8 点手柄缩放；`Delete` 删除；`1-9` 切类别；
  - 滚轮缩放、空格/中键平移；`A/D` 或方向键上一张/下一张；
  - 框颜色按类别固定色板，框上显示「类名 」；切换图片/失焦自动保存。
- **右侧**：类别表（增减、改名、颜色，索引即 YOLO class id）；当前图框列表（点击选中/删除）。
- **底栏**：切分 train/val（默认 80/20，随机或按批次分组）；「训练模型」打开训练面板。
- 第一版只做 **detect 矩形框**；分类（整图标签）、OBB、分割后续加。

### 2.2 训练面板（对话框）
- 数据集、任务（detect，后续 cls/obb）、基础权重（`yolo11n.pt`）、epochs、imgsz、batch、device（自动检测 CUDA，否则 CPU 并提示慢）；
- 「开始训练」→ 实时日志滚动（复用 setup 窗口的日志组件/样式）、进度条、可取消；
- 完成后展示验证指标（mAP50 / mAP50-95 / P / R）与模型名，并自动注册到模型库；
- CPU 参考：本项目 125 张 448 输入 30 轮约 18 分钟（i7-8700）；GPU 会快很多。

### 2.3 使用（现有能力）
- 画布拖入 `YOLO 目标检测`，模型下拉出现新模型（class 名称取 sidecar），设 `conf/iou/imgsz`，预览与命中条照常显示。
- 可在训练完成后提供「用该模型生成示例方案」按钮，一键建数据源 → YOLO 节点。

---

## 3. 数据与接口

### 3.1 存储结构
```
data/datasets/<id>/
  meta.json      { "id", "name", "task":"detect", "createdAt" }
  classes.json   ["划痕", "缺口"]             # 下标 = YOLO class id
  images/<uid>.jpg
  labels/<uid>.json   { "boxes": [ { "cls":0, "x":..,"y":..,"w":..,"h":.. } ] }  # 像素坐标
```
训练前由 worker 自动转 YOLO 目录（`data/yolo_work/<id>/`，gitignore）：
`images/train|val`、`labels/train|val`、`data.yaml`，并生成 `dataset.yaml`（names 用 classes）。

### 3.2 后端 REST（C++，仿 /api/templates）
| 接口 | 说明 |
|---|---|
| `GET /api/datasets` | 列表（id、name、类别数、图片数/已标数） |
| `POST /api/datasets` | 新建（name） |
| `DELETE /api/datasets/<id>` | 删除（连同图片/标签） |
| `POST /api/datasets/<id>/images?name=` | 上传图片（raw body） |
| `GET /api/datasets/<id>/images` | 图片列表（id/name/width/height/boxCount） |
| `GET /api/datasets/<id>/images/<uid>` | 图片原图 |
| `GET/PUT /api/datasets/<id>/classes` | 类别表 |
| `GET/PUT /api/datasets/<id>/labels/<uid>` | 单图标注框 |

后端只是文件读写 + JSON，无数据库。

### 3.3 训练执行（Electron 主进程，复用 setup-tools 模式）
- 新增 `frontend/electron/train-tools.cjs`：
  - `checkEnv()`：检测 python / ultralytics / torch / CUDA；
  - `start(opts)`：spawn `python tools/yolo_train_worker.py --dataset <dir> ...`，按行读 stdout
    （JSON 行：`{type:'epoch'|'log'|'done', ...}`）→ `webContents.send('train:log', ...)`；
  - `cancel()`：taskkill 进程树（复用 setup-tools 的取消逻辑）。
- `preload.cjs` 暴露 `window.vnTrain = { checkEnv, start, cancel, onLog, onDone }`。
- `tools/yolo_train_worker.py`：导出 YOLO 数据集 → `YOLO('yolo11n.pt').train(...)` →
  读 `model.names` 生成 sidecar（**按 names 顺序，不能硬编码**）→ export ONNX
  （`opset=12, dynamic=False, nms=False`）→ 写 `data/models/yolo/<name>.onnx + .json`。
- 训练完成：前端刷新 `/api/ai/models`，模型下拉立即出现；训练期间禁用训练按钮，不阻塞预览/算子。

### 3.4 训练环境配置
- 复用 `setup.bat` 配置窗口：加「AI 训练环境」检测项（Python、ultralytics、torch、CUDA）；
  或 `data/train-env.json` 指定 Python 路径；未安装时界面给 `pip install ultralytics` 指引。
- 发布时可不打包 Python（体积大），作为可选依赖；仅推理不需要 Python。

---

## 4. 分阶段实施

| 阶段 | 内容 | 预估 |
|---|---|---|
| **M1 最小闭环** | 数据集/图片/类别后端接口；标注画布（画框/移动缩放/删除/切图/自动保存）；训练对话框 + Python worker + 日志/取消 + 自动导出注册；沿用现有 `yolo_detect` 使用 | 4–6 天 |
| **M2 增强** | 从数据源/NG 图抓图回灌；数据集导入导出 zip；模型指标对比与回滚；按批次分层切分 | 2–3 天 |
| **M3 多任务** | 整图分类标注（正反面）→ yolo_cls 训练；OBB/分割标注；GPU 自动选择与训练加速 | 按需 |

---

## 5. 注意点

- **类别顺序**：`classes.json` 下标必须与训练 `names` 一致；worker 导出 sidecar 时以 `model.names` 为准（Ultralytics 分类按字母序，detect 按 yaml 顺序）。
- **标注质量**：框贴紧、类名冻结、负样本（无框图）也要入库；切分按批次/时间分组防泄漏（M3）。
- **后端不碰训练**：训练依赖隔离在 Python 子进程，C++ 只做推理与文件管理；子进程崩溃不影响主程序。
- **模型版本**：训练完成后模型名默认 `<数据集>_<时间>`，保留 sidecar 指标；旧模型可删。
- **安全**：id 白名单校验；图片上传限单张大小与格式；数据集目录限定在 `data/datasets/` 下。
- **纯 CPU 环境**：训练很慢，UI 需明确提示；可先用小数据集 + 低 imgsz（如 320/448）验证流程。

---

## 6. M1 实现状态（2026-12-21）

- 后端：`backend/src/engine/dataset_store.h`（DatasetStore）+ `/api/datasets*` 路由（列表/新建/删除/重命名/类增删改/图片上传下载删除/标注读写）；`main.cpp` 初始化 `data/datasets/`。
- 训练：`frontend/electron/train-tools.cjs`（环境检测/启动 worker/日志事件/取消）+ `main.cjs`/`preload.cjs` 的 `vnTrain` IPC；`tools/yolo_train_worker.py`（导出 YOLO、训练、导出 ONNX + sidecar、@@事件协议）。
- 前端：`DatasetWorkspace.vue`（数据集栏、图片列表、canvas 标注/移动/缩放/删除、类别与框列表、自动保存、快捷键）；`TrainDialog.vue`（配置、日志、进度、指标、用此模型创建方案）；`App.vue` 顶栏「方案 / 标注训练」切换与 `onUseTrainedModel`。
- 验收：30 张图数据集训练 2 轮（320）30.8s 完成并注册；「用此模型创建方案」自动建 数据源→yolo_detect 方案；画框自动保存、UI 添加类别通过。
- 限制：M1 仅 detect 矩形框标注/训练；CPU 训练较慢；模型文件与数据集均在 data/ 本地不入库。

---

## 6. M1 实现状态（2026-12-21）

- 后端：`backend/src/engine/dataset_store.h`（DatasetStore）+ `/api/datasets*` 路由（列表/新建/删除/重命名/类增删改/图片上传下载删除/标注读写）；`main.cpp` 初始化 `data/datasets/`。
- 训练：`frontend/electron/train-tools.cjs`（环境检测/启动 worker/日志事件/取消）+ `main.cjs`/`preload.cjs` 的 `vnTrain` IPC；`tools/yolo_train_worker.py`（导出 YOLO、训练、导出 ONNX + sidecar、@@事件协议）。
- 前端：`DatasetWorkspace.vue`（数据集栏、图片列表、canvas 标注/移动/缩放/删除、类别与框列表、自动保存、快捷键）；`TrainDialog.vue`（配置、日志、进度、指标、用此模型创建方案）；`App.vue` 顶栏「方案 / 标注训练」切换与 `onUseTrainedModel`。
- 验收：30 张图数据集训练 2 轮（320）30.8s 完成并注册；「用此模型创建方案」自动建 数据源→yolo_detect 方案；画框自动保存、UI 添加类别通过。
- 限制：M1 仅 detect 矩形框标注/训练；CPU 训练较慢；模型文件与数据集均在 data/ 本地不入库。
