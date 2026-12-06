# VisionMaster 视觉工具对齐与扩展执行计划

> 范围：轮廓匹配剩余对齐项 + 九类测量/检测/识别工具（灰度面积、颜色面积、宽度测量、特征有无、斑点计数、灰度比对、颜色有无、字符识别、读码识别）。
> 目标：按 VisionMaster 的“图像源 → ROI/预处理 → 核心算法 → 结果判定 → 输出”范式，把每类工具做成可拖拽算子，并各配一个内置示例。
>
> 修订记录：2026-12-06 按流程对齐评审补入 **C8 结果总线、C9 独立条件判定、C10 多 ROI/屏蔽区**；拆分灰度比对模式、OCR 三段式、读码码型分派；统一“工具输出原始值、判定交给条件节点”的流程。同日完成轮廓 **A3 建模 ROI/点级擦除、A4 自动尺度/模板阈值、A5 多模板匹配**。

**执行进度（2026-12-06）**

- 已完成：
  - **C8 通用结果总线**：`ctx.results[nodeId] = stats`，每个节点结果可供下游读取。
  - **C9 `condition` 条件判定节点**：支持 `gt/ge/lt/le/between/equals/notEquals/regex/contains/expectedCount`；数据源支持上一节点或画布节点下拉；输出 `ok/hit/value/reason` 并绘制 OK/NG。
  - **A1 延拓阈值**：`extendThreshold` 参数；顶层搜索按模板包围盒外扩，允许匹配点落在图像外，按图像内点数归一化评分，二次校验限制 `outsideRatio`；结果标记 `truncated`。
  - **A4（部分）**：`drawPoints` 标签对齐为“轮廓使能（绘制匹配轮廓）”。
  - **B1/B2/B6/B7（M2 第一批）**：`gray_area`、`color_area`、`gray_compare`、`color_presence` 四个工具 + 内置示例 + `condition` 判定示例。
  - **B3/B4/B5（M3）**：`width_measure` 卡尺宽度、`feature_presence` 特征有无、`blob_count` 升级（ROI/双阈值/周长/圆形度）+ 内置示例。
  - **B8/B9（M4）**：`code_read`（QR 多码 + EAN/UPC 一维码）、`ocr`（固定 Hershey 字库模板 OCR）+ 内置示例。
  - **A2（M5）**：搜索区图形编辑：选中、拖拽移动、多边形顶点拖动、Delete 删除、Esc 退出；结果回写 `roiShapes`。
  - **A3（M5）**：训练对话框掩膜撤销/重做（按钮 + Ctrl+Z/Y），覆盖矩形/多边形/画笔/清空；新增「建模 ROI」正向矩形（自动切换全部屏蔽底）和「点擦除」——先预览特征点，点击要去掉的点，红色圆圈标记，预览/保存时写入掩膜并排除邻域模型点。
  - **A4（部分）**：`autoScale` 自动尺度模式：按模板短边/24 自动选最粗金字塔层；训练对话框开关，开启后 speed/feature 置灰。
  - **A4（模板阈值）**：阈值类型新增 `template`：训练时在全分辨率模板上计算一次 Otsu，所有金字塔层复用，并写入模型 `threshold` / `training.threshold`；回读模型和结果统计均可看到 `templateThreshold`。
  - **A5（多模板）**：新增 `multi_contour_match`（多模板匹配）：参数面板多选模板资产，后端为每个模板缓存一个轮廓模型并逐一匹配，每个模板取前 N 个结果，按分数汇总输出 `templates[]` / `items[]`（带 `template` / `templateAsset`）；`bestAsset` / `bestTemplate` 给出全局最优模板。
  - **A6（模型自包含/方案导出）**：保存模型时内嵌 `thumb` / `maskThumb` 缩略图，新增 `/api/contour/models/{id}/thumb`；模板资产缺失时，只要命名模型存在仍可继续匹配（`modelSelfContained`）；方案导出升级为 `vision-node-project` v2 包，内嵌图、引用资产和轮廓模型，导入时自动重建资产/模型并回写新 id。
  - **C11（部分）**：新增 `result_output`（结果输出）通信节点：把本帧 `ctx.results` / `lastResult` 写 JSONL 文件或 POST 到 HTTP 接口，支持追加、最小输出间隔和失败状态；CATEGORY 新增“通信”。CSV/PLC/机器人协议未做。
  - **内置判定对齐**：轮廓匹配、灰度面积、颜色面积、宽度测量、斑点计数、灰度比对、特征有无、颜色有无、OCR、读码统一增加 `judgeEnable/judgeField/judgeOp/judgeLow/judgeHigh`（部分工具用 expectedCount/expectedText），输出 `ok/judgeValue/judgeReason`，启用时 `hit` 即 OK/NG；灰度区间 `grayMin>grayMax` 改为统计补集。
- 验证：
  - 结果总线 + 条件判定：轮廓匹配 `count` 读取正确，条件 `count >= 20` 能输出 NG/OK。
  - 延拓阈值：截断约 50% 的目标，`extendThreshold=0/20` 只找到完整目标；`50` 找到 2 个（缺失 50%，覆盖率 0.85）；`80` 找到 2 个（缺失 54%，覆盖率 1.0）。
  - M2 工具示例：灰度面积 24000 px/240 mm² + 条件 OK；颜色面积新增红/绿/蓝/黄四个单色示例（各 2909 px/29.09 mm²、count=1、OK）、「颜色面积·四色」示例（四个节点均 OK）和黑/白示例（各 2820 px/28.2 mm²、count=1、OK）；灰度比对 SSIM 0.9516 + 条件 OK；颜色有无绿色 6.88% present=true / 红色 0% present=false。
  - M3 工具：斑点计数 12 个 + 噪点过滤 → count=12；特征有无 3 个零件缺 1 个 → count=2/present=false；宽度测量 79.92 px / 7.99 mm + 条件 7.9–8.1 mm OK。
  - M4 工具：读码 QR `SN-0001` + EAN-13 `5901234123457` → count=2；OCR `A1B2C3` → text 正确、平均置信度 0.918。
  - A2/A3：多边形移动/顶点拖动/删除后，节点数保持不变；训练掩膜画矩形后 568 点/排除 1 处，撤销恢复 960 点，重做恢复 568 点。
  - A3 建模 ROI/点擦除：104×104 模板预览 916 点；点擦除顶边一点后重预览 875 点；清空后拖建模 ROI（30,30–80,80）重预览 475 点。保存时分别写入 `maskPoints` / `maskRectsKeep` 掩膜。
  - A4 自动尺度：同一 104×104 模板，手动 speed=8/feature=1 → 4 层/960 点；autoScale → 3 层/916 点；管线仍命中 20 个目标。
  - A4 模板阈值：104×104 模板训练得到固定阈值 99，保存模型 JSON 的 `threshold=99`、`training.thresholdMode=template`；用该模型匹配示例场景仍命中 20 个目标（best≈0.999，`templateThreshold=99`）。
  - A5 多模板：两个模板资产 → `templateCount=2`、`templatesMatched=2`、`best≈0.999`；`templates[]` 分别给出 MultiUI-A/MultiUI-B 的 count/best，`items[]` 带模板标签；参数面板多选模板资产生效。
  - A6 模型自包含/方案导出：模型 JSON 内嵌 thumb（104×104 → 3292 字符），`/api/contour/models/{id}/thumb` 返回 PNG；删除模板资产后仍命中 20 个目标。导出包包含 2 个资产（模板 + 掩膜）和 1 个模型；删除原资产/模型后导入，自动生成 t18/t19 和新模型，节点 id 自动改写，匹配仍为 20 个目标、best≈0.999。
  - C11 结果输出：灰度面积 → 结果输出 `jsonFile`，两帧写入 2 行 JSONL（每行 911 bytes，含 lastResult.areaMM2=240）；`httpPost` 指向本机 8900 端口，接收端收到同结构 JSON，`httpOk=true`。
  - 内置判定：轮廓 count=20/期望20 OK；灰度面积 240 mm²（230–250）OK；颜色面积红/绿/蓝/黄各 29.09 mm²（27–30）OK；宽度 7.99 mm（7.9–8.1）OK；特征有无 count=2/期望3 NG；斑点计数 12（eq 12）OK；灰度比对 SSIM 0.9516（≥0.90）OK；颜色有无 6.88%（≥3%）OK；OCR A1B2C3 equals OK；读码 count=2（≥2）OK。UI 节点卡显示 OK/NG 与“判定值/判定条件”。
- C10（多 ROI + 屏蔽区）：`gray_area`、`color_area`、`gray_compare`、`color_presence`、`blob_count` 已支持画布上连续框选多个矩形 ROI 和屏蔽区，逐 ROI 输出 `rois[]`，屏蔽区（`exclude:true`）从每个 ROI 的掩膜/统计中排除；参数面板在存在图形 ROI 时隐藏失效的百分比 ROI。验证：灰度面积 2 个 ROI → `roiCount=2`、面积 2501/4611 px；加入覆盖暗块右半的屏蔽区后面积 2720→1365 px、`maskCount=1`；UI 可连续绘制 ROI/屏蔽区、拖动与 Delete 删除，节点不被误删；斑点计数/灰度比对/颜色有无的屏蔽区结果正常。内置「多 ROI + 屏蔽区」示例一键生成 2 ROI + 1 屏蔽区，`areaMM2=74.4`、条件 OK。
- 进行中：M5。
- 说明：一维码当前仅 OpenCV 支持的 EAN/UPC；Code128/Code39/DataMatrix 需后续接 ZXing。OCR 当前为固定 Hershey 字库，通用 OCR 需 Tesseract/PaddleOCR。
- 待做（可选增强）：通用 OCR（Tesseract/PaddleOCR）、ZXing 更多一维/二维码型、条件分支跳过执行、PLC/机器人专用协议。

## 1. 总体设计流程

VisionMaster 的视觉工具基本都遵循同一套结构：

```
图像源
  → 定位/位置修正（可选）
  → ROI / 屏蔽区
  → 预处理（灰度化、滤波、颜色空间转换、形态学）
  → 核心算法（阈值/连通域/卡尺/匹配/OCR/读码）
  → 结果判定（范围、期望个数、期望字符串、OK/NG）
  → 输出（数值/文本/坐标/耗时，供下游或通信使用）
```

本项目对应为：

- 输入：上游图像节点（单图或双图）
- 配置：节点参数 + ROI
- 输出：`stats` 中的标准结果字段 + 叠加绘制
- 判定：统一 `ok / value / unit / judge` 结构

> 与 VM 的差异：VM 通常把“结果判定 / 条件检测”做成独立模块，测量工具只输出数值；本计划各工具先输出原始测量值，`judge` 作为可选的内置便利字段，完整流程建议再加一个独立的“条件判定”节点（见 Track C C9）。

## 2. 当前项目可复用能力

| 已有算子 | 可复用于 |
|---|---|
| `threshold` / `threshold_masked` | 灰度面积、斑点计数 |
| `cvt_color` / `in_range` | 颜色面积、颜色有无 |
| `morph` | 各工具去噪/开闭 |
| `connected` / `blob_count` | 斑点计数、灰度/颜色面积 |
| `moments_feat` / `contour_filter` | 面积、周长、圆形度 |
| `stats` / `compare_hist` / `psnr` / `ssim` | 灰度比对 |
| `template_match` / `gray_match` / `contour_match` / `shape_match` | 特征有无 |
| `qrcode` / `code_scan` | 读码识别 |
| `pose_align` / 管线位姿总线 | ROI 跟随定位结果 |
| `mmPerPixel` / 相机标定 | 像素→毫米 |

## 3. Track A：轮廓匹配剩余对齐项

| 编号 | 项 | VM 做法 | 当前状态 | 动作 | 预估 |
|---|---|---|---|---|---|
| A1 | 延拓阈值 | 目标在图像边缘被截断时，允许缺失一定比例的特征仍匹配 | 缺失 | 增加参数；评分时把投影到图像外的模型点按可缺失处理 | 1 天 |
| A2 | 搜索区图形编辑 | ROI 可选中、移动、改顶点、删除 | 只能追加/全部清除 | 增加图形选中、拖拽移动、顶点编辑、单个删除 | 2 天 |
| A3 | 建模 ROI + 模板编辑器 | 源图上画矩形/圆形/多边形建模区域；撤销、擦除轮廓点、清空区域 | 样本库仅矩形框选/上传；无撤销/点擦除 | 已完成矩形建模 ROI、撤销/重做、点级擦除、清空；圆形/多边形可用掩膜工具替代 | ✅ |
| A4 | 参数对齐 | 尺度模式自动/手动；阈值类型自动/模板/手动；轮廓使能 | 速度/特征尺度手动；阈值 manual/auto；绘制匹配点 | 已完成自动尺度、模板阈值（`template`）、轮廓使能开关 | ✅ |
| A5 | 全部搜索模式 | 对多个已创建模板逐一匹配，输出最优 | 单模板单模型 | 已完成 `multi_contour_match`：多选模板、逐模板最优、按分数汇总 | ✅ |
| A6 | 模型自包含/方案导出 | 模型、参数、搜索区随方案保存 | 模型 JSON + 节点参数；缩略图依赖模板资产 | 已完成：模型内嵌 thumb/maskThumb、资产缺失仍可匹配；方案导出 v2 内嵌引用资产与模型，导入自动重建并改写 id | ✅ |

验收：

- A1：目标一半出画面时仍能命中，`truncated` 标记与延拓比例可见。
- A2：搜索区图形可编辑、删除后立即重跑。
- A3：训练编辑器可在源图上画建模 ROI；撤销/擦除生效。
- A4：自动尺度模式可复现手动结果；轮廓使能关闭时只画匹配框且耗时下降。
- A5：同一节点匹配两种模板并输出最优结果。

## 4. Track B：九类视觉工具

> **统一约定（补足流程差距）**：
> - 每个工具支持**多个 ROI 实例 + 屏蔽区**（C10），逐 ROI 输出结果；
> - 工具把原始结果写入 `ctx.results[nodeId]`（C8），供下游条件判定/通信读取；
> - `stats` 输出原始测量值（面积/宽度/数量/文本/码值等），`judge` 仅作为可选快捷字段；
> - 标准 OK/NG 由独立的「条件判定」节点（C9）完成，和 VM 的“测量工具 + 条件检测”流程一致。

### B1 灰度面积 `gray_area`

**VM 设计流程**

1. 图像源 → ROI
2. 灰度化/滤波
3. 灰度阈值或灰度区间（单阈值/双阈值、亮背景/暗背景）
4. 形态学去噪
5. 连通域/像素统计
6. 面积、面积占比、目标个数
7. 面积上下限判定 OK/NG

**当前能力**

- 可用 `threshold + morph + connected + moments_feat` 手工拼出，但没有一体化算子、ROI、面积单位和判定。

**实现方案**

- 新增 `gray_area` 复合算子：
  - 参数：`rois[]`、`mask`、`grayMin/grayMax`、`invert`、`openSize`、`minArea/maxArea`、`mmPerPixel`、`areaMin/areaMax`、`followPose`、`draw`
  - 输出：逐 ROI 的 `areaPx`、`areaMM2`、`areaRatio`、`count`、`items[]`；原始值写入结果总线，`judge` 可选

**示例**

- 素材：640×400 白底，中央 200×120 黑色矩形。
- 参数：灰度区间 0–100，最小面积 1000 px，`mmPerPixel=0.1`，面积判定 220–260 mm²。
- 期望：`areaPx=24000`，`areaMM2=240.0`，OK。
- 变体：加入一个小黑点，`count=2`，总面积 24080 px，仍 OK；黑点超过允许面积则 NG。

### B2 颜色面积 `color_area`

**VM 设计流程**

1. 图像源 → ROI
2. RGB → HSV/Lab
3. 颜色范围（可多段，如红色 H 0–10 与 170–180）
4. 形态学去噪
5. 连通域/面积统计
6. 面积、面积占比、个数
7. 面积/占比判定

**当前能力**

- `cvt_color + in_range + connected` 可拼出，但没有一体化算子与判定。

**实现方案**

- 新增 `color_area`：
  - 参数：`rois[]`、`mask`、`colorSpace`、`hMin/hMax`、`sMin/sMax`、`vMin/vMax`、`multiRange`、`openSize`、`minArea/maxArea`、`mmPerPixel`、`ratioMin/ratioMax`、`followPose`、`draw`
  - 输出：逐 ROI 的 `areaPx`、`areaMM2`、`ratio`、`count`、`items[]`；原始值写入结果总线，`judge` 可选

**示例**

- 素材：640×400 浅灰底，红/绿/蓝/黄四个直径 60 px 的圆。
- 内置七个示例：`颜色面积·红/绿/蓝/黄` 分别使用对应 HSV 范围，每个示例后接一个 `条件判定` 节点（`areaMM2 between 27 30`）；`颜色面积·四色` 用四个 color_area 节点串联，并分别为四种颜色后接四个条件判定节点；`颜色面积·黑/白` 使用独立黑白圆场景，同样各接一个条件判定节点。
- 黑白 HSV：黑 `H=0–180, S=0–255, V=0–50`；白 `H=0–180, S=0–40, V=220–255`。
- 参数：`mmPerPixel=0.1`，最小连通面积 100 px，内置判定面积 27–30 mm²。
- 期望：彩色圆各 `areaPx≈2909`、`areaMM2≈29.09`、`count=1`、OK；黑白圆各 2820 px / 28.2 mm²、count=1、OK；四色示例四个节点均 OK。
- 变体：切换到另一种颜色的 HSV 范围即可检测对应圆；需要同时测多色时使用多个 color_area 节点。

### B3 宽度测量 `width_measure`

**VM 设计流程**

1. 图像源 → 定位/位置修正（可选）
2. 卡尺 ROI：起止点、卡尺宽度
3. 一维边缘扫描：边缘极性、数量、阈值、滤波
4. 边缘配对（亮→暗 / 暗→亮）
5. 亚像素边缘定位
6. 宽度、中心、角度
7. 尺寸公差判定

**当前能力**

- 有 Canny/Sobel/直线拟合，但没有卡尺的“沿单方向扫描 + 边缘配对 + 亚像素宽度”能力。

**实现方案**

- 新增 `width_measure`：
  - 参数：`roiLines[]`（多卡尺，每项起点/终点/卡尺宽度/旋转角）、`polarity`（any/darkToLight/lightToDark）、`edgeThreshold`、`filterWidth`、`edgePair`（1–2 / 2–3 / 1–last）、`subpixel`、`mmPerPixel`、`nominal`、`tolerance`、`followPose`、`draw`
  - 输出：`widthPx`、`widthMM`、`edges[]`、`center`、`angle`、逐卡尺 `items[]`；原始值写入结果总线，`judge` 可选
  - 对齐 VM：卡尺方向由起止点决定，支持旋转；位置跟随由 `followPose` 读取上游位姿

**示例**

- 素材：640×400 深色底，中央垂直白条宽 80 px（x=280–360）。
- 参数：水平卡尺 y=200，x=200→440，极性 暗→亮 + 亮→暗，`mmPerPixel=0.1`，目标 8.00 ±0.10 mm。
- 期望：`widthPx=80.0`，`widthMM=8.00`，OK。
- 变体：白条宽 84 px → 8.40 mm → NG。

### B4 特征有无 `feature_presence`

**VM 设计流程**

1. 图像源 → 定位/位置修正（可选）
2. ROI
3. 特征模板/轮廓匹配或边缘学习
4. 匹配分数/命中个数
5. 期望个数与分数阈值
6. present/missing 判定

**当前能力**

- `template_match` / `contour_match` / `shape_match` 可输出分数和个数，但没有“有无”语义的统一输出。

**实现方案**

- 新增 `feature_presence` 复合算子（内部复用轮廓/模板匹配内核）：
  - 参数：`asset`（模板）、`mode`（contour/template/blob/edgeLearning）、`rois[]`、`minScore`、`expectedCount`、`followPose`、`mmPerPixel`、`draw`
  - 输出：`present`、`count`、`bestScore`、逐 ROI `items[]`；原始值写入结果总线，`judge` 可选
- 传统模式先做 contour/template/blob；`edgeLearning` 模式保留接口，后续接边缘学习/深度学习“有无检测”。
- 多 ROI 对应 VM 的多工位/多目标有无检测。

**示例**

- 素材：3 个连接器，其中 2 个有 logo，1 个缺失。
- 参数：logo 模板，`minScore=0.6`，期望个数 3。
- 期望：`count=2`，`present=false`，NG；补上第 3 个后 OK。

### B5 斑点计数 `blob_count`

**VM 设计流程**

1. 图像源 → ROI
2. 阈值（单/双阈值，亮/暗背景）
3. 形态学去噪
4. 连通域
5. 按面积/周长/圆形度/位置筛选
6. 计数、面积统计、中心/外接框
7. 数量/面积上下限判定

**当前能力**

- 已有 `blob_count`（Otsu/自适应/固定阈值、面积上下限、开运算、计数），但缺少 ROI、双阈值、周长/圆形度筛选、逐目标输出、单位与判定。

**实现方案**

- 升级现有 `blob_count`（保留算子 id，兼容旧方案）：
  - 新增参数：`rois[]`、`mask`、`thresholdMode`（single/dual/otsu/adaptive）、`low/high`、`polarity`、`minPerimeter`、`maxPerimeter`、`minCircularity`、`maxCircularity`、`expectedCount`、`followPose`、`mmPerPixel`
  - 新增输出：逐 ROI/逐目标 `items[]`、`count`、`totalArea`、`meanArea`；原始值写入结果总线，`judge` 可选
  - 对齐 VM 的 BLOB 分析：双阈值、面积/周长/圆形度筛选、拓扑输出

**示例**

- 素材：640×400 白底，12 个黑点（半径 8–12 px），另有 1 个 2 px 噪点。
- 参数：Otsu 阈值，面积 100–2000 px，圆形度 >0.7，期望 12。
- 期望：噪点被过滤，`count=12`，OK；去掉一个点 → `count=11`，NG。

### B6 灰度比对 `gray_compare`

**VM 设计流程**

1. 图像源 + 标准图/参考 ROI
2. 定位/位置修正（可选）
3. ROI 灰度统计（均值、最大/最小、标准差、直方图）或结构相似性
4. 与标准值/标准图比较
5. 差值/相关性阈值判定

**当前能力**

- 有 `stats`、`compare_hist`、`psnr`、`ssim`，以及灰度模板匹配 `gray_match`；但没有“参考图 + ROI + 比对”的一体化工具。

**语义拆分（重要）**

- `gray_compare` 只做**标准图/参考 ROI 比对**（均值/标准差/直方图/SSIM/像素差），用于检测暗污、缺料、亮度异常。
- `gray_match` 继续负责**灰度模板匹配/NCC**，两者不要混在一个工具里，否则和 VM 的模块语义不一致。

**实现方案**

- 新增 `gray_compare`：
  - 参数：`mode`（goldenImage / roiStats / templateMatch）、`reference`（参考图资产，goldenImage/templateMatch 用）、`rois[]`、`mask`、`metric`（mean/std/histCorr/ssim/pixelDiff）、`meanTol`、`stdTol`、`corrMin`、`followPose`、`draw`
  - 输出：逐 ROI 的 `mean/std/diff/corr/ssim`；原始值写入结果总线，`judge` 可选
- `templateMatch` 模式内部转调 `gray_match`，保持一套模板匹配内核。

**示例**

- 素材：参考图与当前图各一张，ROI 为 200×150 的零件区域；当前图有一块暗污。
- 参数：`mode=goldenImage`，`metric=ssim`，`corrMin=0.90`；参考均值 128，当前均值 95。
- 期望：`meanDiff=-33`，`ssim≈0.82`，条件判定 NG；无污时 SSIM≈0.98，OK。

### B7 颜色有无 `color_presence`

**VM 设计流程**

1. 图像源 → ROI
2. RGB → HSV/Lab
3. 颜色范围（可多段）
4. 形态学去噪
5. 面积/占比统计
6. 占比阈值判定 present/absent

**当前能力**

- `in_range + connected` 可拼出，但没有一体化输出。

**实现方案**

- 新增 `color_presence`：
  - 参数：`rois[]`、`mask`、`colorSpace`、HSV 范围、`multiRange`（多段颜色）、`ratioMin`、`minArea`、`followPose`、`draw`
  - 输出：逐 ROI 的 `present`、`ratio`、`areaPx`；原始值写入结果总线，`judge` 可选

**示例**

- 素材：零件上有绿色端盖（或红色端盖）。
- 参数：HSV 绿色范围，占比 ≥3% 判 present。
- 期望：绿色端盖 `ratio≈8%`，present=true，OK；换成红色端盖 `ratio=0%`，present=false，NG。

### B8 字符识别 `ocr`

**VM 设计流程**

1. 图像源 → 定位/位置修正
2. 字符 ROI
3. 预处理：灰度化、二值化、形态学
4. 字符定位/分割
5. 字符训练（建立字符库）与分类
6. 字符串拼接、格式化
7. 与期望字符串/正则比较，OK/NG

**当前能力**

- 无 OCR。OpenCV 主库不带通用 OCR。

**实现方案（按 VM 三段式拆分，第一版可合并）**

- `ocr_locate`（字符定位，可选）：ROI → 二值化/形态学 → 连通域/投影 → 字符框；复杂背景时单独使用。
- `ocr_read`（字符识别）：字符框 → 归一化 → 固定字库模板分类；训练 UI 建立字符库。
- `text_compare`（字符比较，复用 C9 条件判定）：读取 `ocr_read.text`，做 `equals` / `regex` / 长度/字符集校验。
- 第一版可以先提供一个合并版 `ocr`（内部定位+识别），但保留三个模块的接口，复杂场景拆开用。
- 第二阶段（可选）：Tesseract/PaddleOCR 适配器，替换 `ocr_read` 的分类器，不改变流程。

**示例**

- 素材：白底标签，黑色等宽字体打印 `A1B2C3`。
- 参数：字符 ROI、固定字库；C9 条件判定 `text == A1B2C3`，最小置信度 0.8。
- 期望：`ocr_read.text="A1B2C3"`，逐字符框与置信度；条件判定 OK。
- 变体：`20261206` 日期码，C9 使用正则 `^\d{8}$`。

### B9 读码识别 `code_read`

**VM 设计流程**

1. 图像源 → ROI/定位
2. 选择码类型（1D：Code39/Code128/EAN；2D：QR/DataMatrix）
3. 检测与解码（支持旋转、多码）
4. 输出文本、码类型、外接框、数量
5. 与期望值/正则比较，OK/NG

**当前能力**

- `qrcode` 单 QR；`code_scan` QR + ArUco；没有 1D 条码、DataMatrix、多码和期望值比对。

**实现方案**

- 扩展 `code_read`（或升级 `code_scan`）：
  - 参数：`rois[]`、`types`（qr/code128/code39/ean/datamatrix）、`expectedCount`、`followPose`、`draw`
  - 内部按码型分派：QR 用 `QRCodeDetector::detectAndDecodeMulti`；1D 用 `barcode::BarcodeDetector`；DataMatrix 走可选 ZXing-cpp 适配器。
  - 输出：逐 ROI `codes[]`（text/type/bbox/confidence）、`count`；原始码值写入结果总线。
  - 期望值/正则比较不放进读码工具，统一由 C9 条件判定完成（对齐 VM 的“读码 → 字符比较/条件检测”）。
  - 低置信度/多码策略：`minConfidence`、`maxCodes` 参数。

**示例**

- 素材：产品标签，QR 内容 `SN-0001`，EAN-13 内容 `5901234123457`。
- 参数：类型 QR + EAN-13，期望数量 2；C9 分别校验 QR `SN-0001`、EAN-13 `5901234123457`。
- 期望：`count=2`，码值正确；条件判定 OK。
- 变体：遮挡 QR 或打印模糊 → 解码失败 → 条件判定 NG。

## 5. Track C：公共基础设施

| 编号 | 能力 | 说明 |
|---|---|---|
| C1 | 统一 ROI 编辑器 | 矩形/圆形/多边形；复用搜索区绘制；每个工具保存自己的 ROI |
| C2 | 工具内置快捷判定 | `low/high`、`expectedCount`、`expectedText/regex`；统一输出 `judge.ok`，仅作为便利字段 |
| C3 | 标定与单位 | `mmPerPixel` 或相机标定；同时输出 px 与 mm/mm² |
| C4 | 位置跟随 | 读取上游位姿，把 ROI 随目标平移/旋转；`followPose` 参数 |
| C5 | 结果面板与绘制 | 节点卡片显示主数值/OK-NG；绘制 ROI、卡尺线、边缘点、斑点框、字符框、码框 |
| C6 | 示例生成 | `tools/gen_vision_tool_samples.py` 生成 9 组场景/参考图；`App.vue` 增加 DEMO_SCHEMES |
| C7 | 文档与测试 | 参数表、API 文档、合成图真值测试 |
| C8 | 通用结果总线 | 每个节点把统计结果写入 `ctx.results[nodeId]`，下游按节点号/字段读取；补足 VM 的模块结果端口/订阅能力 |
| C9 | 独立条件判定节点 | 读取 `nodeId + field`，支持 `>`、`<`、`between`、`equals`、`regex`、`expectedCount`；输出 `ok/value/reason`，对齐 VM 的“条件检测/逻辑工具” |
| C10 | 多 ROI + 屏蔽区 | 每个工具支持多个 ROI 实例和屏蔽区，逐 ROI 输出结果；对齐 VM 的基本参数结构 |
| C11 | 格式化/通信（部分完成） | `result_output` 已支持 JSONL 文件与 HTTP POST（结果总线全量 payload、最小间隔、失败状态）；CSV/PLC/机器人专用协议按产线需求再补 |

## 6. 示例清单

| 工具 | 示例场景 | 关键参数 | 期望结果 |
|---|---|---|---|
| 灰度面积 | 200×120 黑矩形 | 灰度 0–100，mm/px=0.1 | 24000 px / 240 mm²，OK |
| 多 ROI + 屏蔽区 | 两个区域各含 1 个暗块，屏蔽第一个暗块的右半 | 2 个 ROI + 1 个屏蔽区，mm/px=0.1 | 74.4 mm²，roiCount=2、maskCount=1，条件 OK |
| 颜色面积 | 红/绿/蓝/黄四个圆 + 黑/白两个圆 | 七个示例分别配置 HSV；面积 27–30 mm² | 彩色 2909 px / 29.09 mm²，黑/白 2820 px / 28.2 mm²，均 OK |
| 宽度测量 | 80 px 白条 | 卡尺暗→亮/亮→暗，mm/px=0.1 | 8.00 mm，OK |
| 特征有无 | 3 个连接器，1 个缺 logo | contour_match，期望 3 | count=2，present=false，NG |
| 斑点计数 | 12 个黑点 + 1 噪点 | 面积 100–2000，圆形度>0.7 | count=12，OK |
| 灰度比对 | 带暗污零件 vs 标准件 | SSIM≥0.90 | SSIM≈0.82，NG |
| 颜色有无 | 绿色端盖 | HSV 绿，占比≥3% | present=true，OK |
| 字符识别 | 标签 `A1B2C3` | 固定字库，置信度≥0.8 | text=A1B2C3，OK |
| 读码识别 | QR `SN-0001` + EAN-13 `5901234123457` | 多码，期望值比对 | count=2，OK |

## 7. 与 VisionMaster 流程对齐评审

### 7.1 已经对齐的部分

- **单工具内部流程**：图像源 → ROI/预处理 → 核心算法 → 测量/识别结果 → 输出，和 VM 的模块内部结构一致。
- **定位先行**：测量/识别工具支持读取上游位姿做位置修正，ROI 可随目标移动/旋转，对应 VM 的“定位 → 位置修正 → 测量/识别”。
- **标定与单位**：支持 mmPerPixel / 相机标定，同时输出 px 与 mm/mm²。
- **轮廓匹配**：特征模型 + 搜索区的结构、模板掩膜、图形 ROI、最终越界过滤已经和 VM 的主流程一致。
- **结果可视化**：ROI、匹配框、测量线、斑点框、字符框、码框都可以叠加绘制。

### 7.2 关键流程偏差

| 偏差 | VisionMaster | 当前计划 | 修正 |
|---|---|---|---|
| **判定位置** | 测量工具只输出数值，OK/NG 由独立的“条件检测/逻辑工具”完成，可继续分支 | 计划把 `judge.ok` 内置到每个工具 | 工具输出原始值 + 可选便捷判定；新增 C9 独立条件判定节点作为标准流程 |
| **结果数据流** | 模块有结果端口/订阅，下游可读取任意模块的任意字段 | 目前只有位姿总线，测量工具的数值没有通用下游通道 | 新增 C8 通用结果总线 `ctx.results[nodeId]` |
| **工具粒度** | 模块化工具 + 条件/逻辑分支，可自由串联 | 计划里的 `gray_area/color_area/feature_presence` 是打包好的复合工具 | 复合工具保留为“快捷预设”，同时暴露底层原语；流程需要灵活时用原语串联 |
| **多 ROI / 屏蔽区** | 基本参数通常是“图像输入 + 多个 ROI + 屏蔽区” | 测量工具已有多个矩形 ROI、屏蔽区和逐 ROI 输出 | C10 已完成 |
| **字符识别模块拆分** | 字符定位 → 字符识别 → 字符比较，可分开替换 | 计划把定位/识别/比较合在一个 `ocr` | 第一版固定字库可以合并；复杂场景再拆成定位/识别/比较三个节点 |
| **读码模块拆分** | 一维码识别、二维码识别通常是独立模块，各自选码型和参数 | 计划用一个 `code_read` 合并 | 用一个节点做类型选择可以接受；内部按码型分派，DataMatrix 需 ZXing 适配 |
| **分支/通信** | 条件分支、逻辑工具、PLC/机器人通信是流程终点 | 管线是线性执行，无分支、无通信节点 | 判定节点先输出 `ok` 供显示/下游使用；分支和通信作为后续可选 Track |

### 7.3 逐工具对齐评级

| 工具 | 对齐度 | 对齐点 | 主要偏差 / 修正 |
|---|---|---|---|
| 轮廓匹配 | 95% | 模板/轮廓建模 → 分数/个数 → `expectedCount` 内置判定 | 多模板已由 `multi_contour_match` 支持；模板组/多模型联动仍可扩展 |
| 灰度面积 | 90% | 灰度区间（含补集语义）→ 面积/占比/数量 → 内置 OK/NG | 多灰度区间统计、ROI 位置跟随未做 |
| 颜色面积 | 90% | HSV 范围 → 面积/占比/数量 → 内置 OK/NG | 多段颜色范围、ROI 位置跟随未做 |
| 宽度测量 | 90% | 卡尺 → 边缘配对 → 亚像素 → 内置上下限判定 | 多卡尺、旋转 ROI、位置跟随未做 |
| 特征有无 | 85% | 轮廓匹配 → 个数 → `expectedCount` 内置 OK/NG | VM 还有边缘学习/DL 有无检测；多 ROI 未做 |
| 斑点计数 | 90% | 阈值/形态学/连通域 → 计数/面积 → 内置判定 | 多灰度区间、位置跟随未做 |
| 灰度比对 | 85% | 标准图/ROI → SSIM/差异 → 内置判定 | `goldenImage`/`roiStats`/`templateMatch` 模式拆分仍可细化 |
| 颜色有无 | 90% | HSV 范围 → 占比 → `present`/OK-NG | 多段颜色、位置跟随未做 |
| 字符识别 | 70% | ROI → 分割 → 固定字库 → 文本/置信度 → 内置判定 | 固定 Hershey 字库；通用 OCR 需 Tesseract/PaddleOCR |
| 读码识别 | 80% | ROI → QR/1D → 文本/框 → 个数/文本内置判定 | 缺 Code128/Code39/DataMatrix；需 ZXing |

### 7.4 对执行计划的修订

1. **M1 增加 C8/C9**：先做结果总线和独立条件判定节点，否则所有工具都只能各自内置判定，和 VM 的流程不一致。
2. **工具输出统一为“原始值 + 可选 judge”**：`judge.ok` 只作为快捷显示；标准方案用条件判定节点。
3. **灰度比对拆模式**：`gray_compare` 做标准图/ROI 比对；`gray_match` 继续做灰度模板匹配，避免重复实现。
4. **字符识别保留拆分可能**：第一版固定字库可合并为 `ocr`；如果后续接 Tesseract/PaddleOCR 或复杂背景，拆成 `ocr_locate` / `ocr_read` / `text_compare`。
5. **读码按码型分派**：`code_read` 内部区分 QR/1D/DataMatrix；DataMatrix 作为可选依赖（ZXing-cpp）。
6. **多 ROI/屏蔽区进入 M1/M2**：测量类工具一开始就按多 ROI 设计，避免后期改参数结构。
7. **分支/通信明确为后续可选**：当前线性管线不强行模拟 VM 的条件分支；先保证单工具和结果判定流程对齐。

### 7.5 差距补齐清单

| 差距 | 补齐项 | 阶段 | 验收 |
|---|---|---|---|
| 判定位置 | C9 独立条件判定节点 | M1 | 工具只输出原始值，C9 完成 OK/NG |
| 结果数据流 | C8 通用结果总线 | M1 | 下游可按 `nodeId + field` 读取任意工具结果 |
| 工具粒度 | 复合工具保留为快捷预设，同时暴露底层原语 | M2–M4 | 简单场景用预设，复杂场景可拆成原语链 |
| 多 ROI / 屏蔽区 | C10 | M1–M2 | 5 个测量工具已支持多 ROI、屏蔽区、逐 ROI 输出 |
| 灰度比对语义 | B6 拆 `goldenImage` / `roiStats` / `templateMatch` 模式 | M2 | 标准图比对与灰度模板匹配不再混用 |
| 字符识别拆分 | `ocr_locate` / `ocr_read` / `text_compare` | M4 | 固定字库可合并；复杂场景可拆开 |
| 读码码型/DataMatrix | B9 按码型分派 + 可选 ZXing | M4 | QR/1D 可用；DataMatrix 可选依赖 |
| 分支/通信 | C11 部分完成（结果输出 JSONL/HTTP） | 后续 | 条件分支跳过执行、PLC/机器人协议按产线需求决定 |
| 模板编辑器/建模 ROI/搜索区编辑/多模板/模型自包含 | A2/A3/A5/A6 | M5 | A2/A3/A5/A6 已完成 |

### 7.6 结论

- **单工具内部流程**：对齐度约 **90%–95%**，剩余可选项是通用 OCR 和更多一维码型。
- **工具间流程**：结果总线 C8 + 独立条件判定 C9 + 结果输出 C11（JSONL/HTTP）已落地，约 **75%–80%**；缺条件分支跳过执行和 PLC/机器人专用协议。
- 完成 C8/C9/C10 与 A1–A6 后，单工具 + 判定流程可以到 **90% 以上**；分支/通信属于架构级扩展，建议按产线需求决定是否做。

### 7.7 内置判定与 VisionMaster 对齐（2026-12-06 补充）

为对齐海康“工具内直接输出 OK/NG”的使用方式，各工具新增统一判定参数：
`judgeEnable`、`judgeField`、`judgeOp`、`judgeLow`、`judgeHigh`；输出 `ok / judgeValue / judgeReason`，启用时 `hit` 同步为 OK/NG。原来的 `condition` 节点继续保留，用于跨工具/多字段复杂逻辑。

| 工具 | VM 判定方式 | 当前内置判定 | 一致性 |
|---|---|---|---|
| 轮廓匹配 | 最小分数 + 匹配数 | `minScore` + `expectedCount`（>0 启用），count ≥ 期望 | ✅ 基本一致 |
| 灰度面积 | 像素统计上下限（面积/占比/数量）；低阈值>高阈值统计补集 | `judgeField=areaMM2/areaPx/areaRatio/count`；`grayMin>grayMax` 已改为补集 | ✅ 基本一致 |
| 颜色面积 | 颜色范围 + 面积/占比上下限 | 同灰度面积，支持 areaMM2/areaPx/areaRatio/count | ✅ 基本一致 |
| 宽度测量 | 卡尺测量值 + 名义值/上下公差 | `judgeField=widthMM/widthPx`，支持 between/ge/le 等 | ✅ 基本一致 |
| 特征有无 | 期望个数 / 有无 | `expectedCount`，count ≥ 期望 → OK | ✅ 基本一致（≥ 而非严格等于） |
| 斑点计数 | BLOB 面积筛选 + 个数/面积判定 | `judgeField=count/totalArea/meanArea` | ✅ 基本一致 |
| 灰度比对 | 相似度/差异阈值判定 | `judgeField=ssim/diffRatio/meanAbsDiff/histCorr/meanDiff` | ✅ 基本一致 |
| 颜色有无 | 颜色占比下限/有无 | `present = ratio ≥ ratioMin`，同步 `ok/hit` | ✅ 一致 |
| 字符识别 | 期望字符串 / 置信度 | `expectedText` + `judgeEnable` + `minConfidence`，支持 equals/contains/regex | ✅ 基本一致（固定字库） |
| 读码识别 | 期望码数 / 文本 | `expectedCount` + `expectedText`，支持 equals/contains/regex | ✅ 基本一致（码型受限） |

验证结果（内置判定）：

| 工具 | 实测 | 判定 |
|---|---|---|
| 轮廓匹配 | count=20，期望 20 | OK |
| 灰度面积 | 240 mm²，230–250 | OK |
| 颜色面积（红/绿/蓝/黄） | 各 29.09 mm²，27–30 | OK |
| 宽度测量 | 7.99 mm，7.9–8.1 | OK |
| 特征有无 | count=2，期望 3 | NG |
| 斑点计数 | count=12，eq 12 | OK |
| 灰度比对 | SSIM=0.9516，≥0.90 | OK |
| 颜色有无 | 绿色占比 6.88%，≥3% | OK |
| 字符识别 | A1B2C3，equals | OK |
| 读码识别 | count=2，期望 ≥2 | OK |

仍未完全对齐的项：多灰度区间统计、ROI 位置跟随、Code128/Code39/DataMatrix、通用 OCR；这些不影响当前十个示例的判定闭环。

## 8. 执行排期

| 阶段 | 内容 | 预估 |
|---|---|---|
| M1 | 公共基础设施 C1–C4 / C8 / C9 / C10 + 轮廓 A1/A4 | 1.5 周 |
| M2 | 灰度面积、颜色面积、灰度比对、颜色有无 + 示例 | 1 周 |
| M3 | 斑点计数升级、特征有无、宽度测量 | 1 周 |
| M4 | 读码识别 + 字符识别（固定字库） | 1.5–2 周 |
| M5 | 轮廓 A2/A3/A5 + 示例/文档/验收 | 1 周 |

总计约 5.5–6.5 周（单人）。OCR 是最高风险项；如只做固定字体，风险可控。若暂不做 A5 多模板，可缩短约 1 周。

## 9. 验收标准

- 9 个工具各有一个内置示例，点击「生成示例」可一键生成方案并运行。
- 合成图真值测试：面积误差 <1%，宽度误差 <0.5 px，斑点计数准确，颜色占比误差 <0.2%，比对判定与真值一致。
- OCR 在固定字体合成样本上字符准确率 ≥95%，单字符置信度可输出；`ocr_locate/ocr_read/text_compare` 可拆可合。
- 读码示例 QR/EAN-13 解码正确；码型分派正确；DataMatrix 如启用可选依赖则通过对应示例。
- 所有工具输出原始值并写入 `ctx.results[nodeId]`；C9 条件判定节点能读取并生成 OK/NG。
- 多 ROI + 屏蔽区生效，逐 ROI 结果可输出；多 ROI 的场景有示例覆盖。
- 模型内嵌缩略图/掩膜预览；模板资产删除后命名模型仍可匹配；方案导出包含引用资产与模型，导入后 id 自动改写、管线可继续运行。
- 结果输出节点能把本帧完整结果总线写入 JSONL 或 POST 到 HTTP 接口，失败状态可读。
- 灰度比对 `goldenImage/roiStats/templateMatch` 三种模式语义清晰，不与 `gray_match` 重复。
- 旧方案、旧模型、旧参数保持兼容。

## 10. 风险与取舍

| 风险 | 应对 |
|---|---|
| OCR 通用性不足 | 明确第一版只做固定字体模板 OCR；通用 OCR 作为可选适配器；注意 Tesseract/PaddleOCR 的许可证和部署体积 |
| OpenCV 1D 条码支持有限 | 先验证 BarcodeDetector 覆盖码型；DataMatrix 需要时再接 ZXing |
| 卡尺亚像素精度 | 先做 1D 梯度投影 + 抛物线亚像素；用合成图验证 |
| 位置跟随涉及坐标变换 | 复用 pose_align/位姿总线；先做平移，再做旋转 |
| 结果总线/条件判定改动管线接口 | C8/C9 先做最小实现：`ctx.results[nodeId] = stats`，条件节点只读；不改变现有节点签名 |
| 分支/通信是架构级扩展 | C11 明确为可选；当前线性管线先保证工具 + 判定流程对齐，不强行模拟 VM 分支 |
| 工作量大 | 按 M1–M5 分批交付，每批都有示例和验收 |

## 11. 参考

- VisionMaster 官方用户手册 V3.0.2（ceiaec.org）
- CSDN：海康 VisionMaster 快速匹配/测量模块笔记
- PLCJS：海康 VisionMaster 之模板匹配（轮廓匹配）
- VisionMaster 常用工具入门（测量/识别/读码）

## 12. 宽度/节距/线序补充（2026-12-06）

### 12.1 工具边界

VM 的“宽度”不是单一工具：单宽度用卡尺边缘对，多引脚宽度/间距/节距用间距检测，槽宽用平行线查找；线序检测属于颜色识别 + 排序，不是宽度测量。本项目按这个边界拆成：

| 节点 | 对应 VM | 职责 |
|---|---|---|
| `width_measure` v2 | 卡尺·边缘对 | 单宽度、线宽、间隙 |
| `spacing_measure` | 间距检测 | 多边缘对、宽度、间隙、节距、数量 |
| `color_sequence` | 颜色识别 + 排序 | 线序、缺线、错位 |
| `parallel_line_measure` / `line_line_measure` | 平行线/线线测量 | P2 后续 |

### 12.2 卡尺公共内核

新增 `backend/src/engine/measure_common.h`：

- 沿卡尺线法线平均采样，支持 `caliperWidth`；
- 一维 `filterSize` 高斯平滑；
- 梯度局部极大值 + 抛物线亚像素；
- 候选边缘对（极性相反、宽度约束、最小边缘分数）；
- 非重叠边缘对选择（加权区间调度）；
- `first/last/widest/narrowest/strongest/weakest/nearest/farthest/all` 选择；
- 统一绘制卡尺带、边缘、边缘对和节距箭头。

`width_measure` 新增参数：`filterSize`、`pairMode`、`idealWidthPx`、`widthTolPx`、`minEdgeScore`；原参数和输出保持兼容。

### 12.3 `spacing_measure`

参数：卡尺线端点、`caliperWidth`、`filterSize`、`polarity`、9 种 `pairMode`、`idealWidthPx`、`widthTolPx`、`minEdgeScore`、`maxResults`、`expectedCount`、`edgeThreshold`、`subpixel`、`mmPerPixel`、`judge*`、`draw`。

输出：

- `count`
- `pairs[]` / `items[]`：`widthPx/MM`、`centerX/Y`、`score`、`gapToPrev`、`pitchToPrev`
- `widthsPx/MM[]`、`gapsPx/MM[]`、`pitchesPx/MM[]`
- `pitchMean/Min/Max/Range/Std`
- `widthMean/Min/Max`、`gapMean`、`spanPx/MM`
- `countOk`、`ok`、`hit`、`judgeValue`、`judgeReason`

节距定义：`pitch = 相邻边缘对中心距`；同时输出 `gap = 相邻边缘对边到边间隙`，避免混淆。

示例：

- `ex-pitchmeasure-scene.png`：8 根白色竖条，宽 24 px、间隙 36 px、节距 60 px；`mmPerPixel=0.1`。
- 实测 `count=8`、`widthMeanMM=2.40`、`pitchMeanMM=6.00`、`pitchRangeMM≈0.003`、OK。
- `ex-pitchmeasure-ng-scene.png`：缺第 4 根针，实测 `count=7`、`pitchMaxMM=12.0`、`countOk=false`、NG。

### 12.4 `color_sequence`

参数：`rois`/矩形 ROI、`orientation`、`expectedSequence`、`minArea`、`maxArea`、`maxCount`、`bgTolerance`、`openSize`、`minConfidence`、`judgeEnable`、`draw`。

流程：

```text
ROI 边框估计背景 Lab
  → 逐像素 Lab 距离阈值得到前景
  → 形态学开闭
  → 连通域 + 面积过滤
  → 连通域平均 HSV 分类（红/橙/黄/绿/青/蓝/紫/黑/白/灰）
  → 按 X/Y 排序
  → 期望序列比较
```

输出：`sequence`、`sequenceCodes`、`expected`、`count`、`match`、`firstMismatch`、`mismatchCount`、`missingCount`、`extraCount`、`detectedCount`、`items[]`。

示例：

- `ex-linesequence-scene.png`：红/绿/蓝/黄/黑/白 6 根线芯；实测 `match=true`、OK。
- `ex-linesequence-ng-scene.png`：黄/蓝互换；实测 `firstMismatch=2`、`mismatchCount=2`、NG。

限制：第一版假设线芯之间有背景间隔；线芯粘连、强反光、复杂背景需要后续加分水岭/实例分割或颜色训练。

### 12.5 前端

- 新增 `spacing_measure` / `color_sequence` 图标。
- `color_sequence` 复用矩形 ROI/屏蔽区编辑器。
- `width_measure` / `spacing_measure` 在预览图上叠加卡尺带、边缘刻度和边缘对。
- 节点卡片显示节距均值/极差、实际颜色序列和错位位置。
- 新增「间距/节距」「间距/节距·缺针」「线序检测」「线序检测·错位」四个内置示例。

### 12.6 验收

| 项目 | 实测 | 结果 |
|---|---|---|
| 宽度测量回归 | 80 px 白条 79.95 px / 7.99 mm | OK |
| 间距/节距 8 针 | count=8，宽 2.40 mm，节距 6.00 mm，极差 0.003 mm | OK |
| 间距/节距 缺针 | count=7，pitchMax 12.0 mm，countOk=false | NG |
| 线序 正常 | 红绿蓝黄黑白，match=true | OK |
| 线序 错位 | 第 3 位不匹配，mismatch=2 | NG |

### 12.7 P2 几何测量（2026-12-06 完成）

- `fit_line` / `hough_lines` 统一输出按长度降序的 `lines[]`，包含 `x1/y1/x2/y2/angle/length`；`fit_line` 额外输出 `residual`。
- `hough_circles` 输出 `circles[]`。
- `line_line_measure`：订阅 `lineSourceA/B`，按 `lineIndex`（-1=最长）取两条直线，输出平均距离、有限线段最小距离、夹角、交点、平行标志。
- `parallel_line_measure`：ROI 内 Canny + HoughLinesP 自动配对平行边，输出槽宽、角度差、四端点距离极差（平行度）。
- 前端 `line_line_measure` 的直线来源改为节点下拉；`parallel_line_measure` 复用矩形 ROI/屏蔽区编辑器。
- 示例：平行线测量 80 px/8.00 mm OK、84 px/8.40 mm NG；线线测量用 `hough_lines → line_line_measure` 验证结果总线，80 px/8.00 mm OK。

### 12.8 P3 几何测量族与多卡尺（2026-12-06 完成）

- `min_circle` / `hough_circles` 输出按半径降序的 `circles[]`。
- `line_circle_measure`：圆心到直线垂距、垂足、半径/直径。
- `circle_circle_measure`：圆心距、半径差、边缘间隙、相交标志。
- `point_line_measure`：点到线距离、垂足、侧别。
- `point_point_measure`：两点距离、ΔX/ΔY、角度。
- 点来源支持 `points[]`、`items[]`、`circles[]` 和顶层中心字段。
- `caliper_array`：沿基线均匀放置 N 个卡尺，输出逐卡尺宽度、均宽/极差、阵列节距、数量判定；实测 8 针均宽 2.39 mm、节距 6.00 mm、OK。
- 示例：「线圆测量」「多卡尺阵列」；`line_circle_measure` 用 `hough_lines → min_circle → line_circle_measure` 验证结果总线。
- 新增 `tools/test_measure.cpp` 和 `test_measure` CMake 目标，用于单图测量算子回归。

### 12.9 彩色斑点计数（2026-12-06）

`blob_count` 增加 `colorMode`：

- `gray`：保持原有灰度/Otsu/自适应/双阈值流程。
- `single`：HSV 单色提取；`colorPreset` 支持红/橙/黄/绿/青/蓝/紫/黑/白，也可用 `hMin/hMax/sMin/sMax/vMin/vMax` 自定义。
- `multi`：ROI 边框估计背景 → Lab 距离前景 → 轮廓 → 平均 HSV 分类；`colorFilter=all` 或 `black,white` 等过滤，输出 `colorCounts`、`unknownCount`。
- 黑白用 S/V 约束：黑 `V≤50`，白 `S≤40 && V≥220`。
- 新增示例：「斑点计数·彩色」12 个六色圆斑、「斑点计数·黑白」4 个、「斑点计数·黑/白」各 2 个；原灰度示例 12 个黑点保持兼容。
- 实测：multi 12/12（每色 2 个），black+white 4/4，single black 2/2，single white 2/2；灰度回归 12/12。

### 12.10 特征/形状匹配重构（2026-12-06）

`feature_match`：

- SIFT 模板描述子缓存（asset + features 作为 key），避免视频逐帧重提模板特征。
- ROI 场景特征提取，坐标偏移回全图。
- knnMatch ratio 筛选 → 按场景位置聚类 → 每簇 RANSAC 单应，支持多实例。
- 输出每个目标的 x/y/angle/scale/scaleX/scaleY/score/inliers/corners/bbox。
- 支持角度/尺度过滤、最大重叠率、排序、expectedCount、内置判定、内点绘制。
- 示例：3 个旋转/缩放窗口目标，实测 count=3，角度约 -32°/-18°/12°，尺度约 1.15/0.85/1.0。

`shape_match`：

- 保留 Hu 矩 `hu1/hu2/hu3`，增加 `minScore`、ROI、输入预处理、maxArea、角度/尺度过滤。
- 输出 score/distance/center/angle/scale/bbox/rotated corners；支持排序、重叠抑制、expectedCount、判定、序号/角度标注。
- 旧 `limit` 参数保留，`minScore<=0` 时继续按 Hu 距离阈值工作。
- 示例：3 个旋转/缩放三角形 + 1 个红色圆形干扰项，实测 count=3，圆形被过滤。

### 12.11 灰度比对差异点与 ROI（2026-12-06）

`gray_compare` 之前只输出 SSIM/均值/直方图，没有把差异像素画出来；ROI 后端支持 `rois`，但示例未展示，界面上容易误以为不支持。

本轮补齐：

- ROI/多 ROI + 屏蔽区继续由 `resolveRoiSet` 和预览框选驱动，示例新增「灰度比对·ROI」。
- `diffMode=abs`：`absdiff > diffThreshold` 的像素为差异点。
- `diffMode=signed`：`diff < diffLow` 为过暗、`diff > diffHigh` 为过亮；分别显示蓝/红。
- `minDiffArea` + `diffOpenSize`：过滤孤立噪点，避免错误显示大量比对点。
- `showDiff` / `drawDiffPoints` / `maxDiffPoints`：差异区域半透明叠加 + 橙色轮廓 + 抽样差异点。
- 输出补充 `diffPixels`、`diffRegions`、`diffMode`、`diffLow`、`diffHigh`、`minDiffArea`；逐 ROI 结果在 `rois[]`。
- 全图示例：暗污区域显示差异点，SSIM 判定 OK；ROI 示例：signed 模式框住暗污，差异占比判定 NG。

VM/HALCON 对应语义：HALCON `check_difference` 使用 `DiffLowerBound/DiffUpperBound/GrayOffset` 输出差异区域；`compare_variation_model` 使用 `AbsThreshold/VarThreshold` 输出差异点。本实现采用同类“参考图 + ROI + 差异阈值 + 差异区域/点”的流程，位置修正建议在上游用 `pose_align`/`gray_match` 完成。

### 12.12 颜色有无多色示例（2026-12-06）

- 新增 `ex-colorpresence-multi-scene.png`：灰底红/绿/蓝/黄/黑/白六个圆斑。
- 新增 6 个单色示例：分别使用对应 ROI + HSV 范围，面积占比约 43.6%，`present=true`，各接条件判定。
- 新增 `ex-colorpresence-missing-scene.png`：缺蓝色圆斑；「颜色有无·缺蓝」在蓝色 ROI 内占比 0%，NG。
- 黑/白仍用 S/V 约束：黑 `V≤50`，白 `S≤40 && V≥220`；背景灰色不会误判。
- 原「颜色有无·绿盖」示例保留，兼容旧样本。

### 12.13 特征有无示例重构（2026-12-06）

原示例：3 个零件、2 个有 logo、1 个缺失，`expectedCount=3` → count=2、present=false、NG。这是刻意演示“缺特征”，不是误判。

本轮：

- 样本拆为 `featurepresence`（3/3 有 logo）和 `featurepresence-missing`（缺第 3 个）。
- 新增「特征有无·全部」→ 3/3、OK。
- 新增「特征有无·缺一个」→ 2/3、missingCount=1、NG。
- 新增「特征有无·单件」→ ROI 只框一个零件，expectedCount=1、OK；对应 VM 特征匹配最常用的单件有无用法。
- 输出补充 `missingCount`、`presentRatio`，便于下游判定。
- 新增 `drawPoints`（默认 true）和 `pointRadius`（默认 2）：把 `ContourMatchOp` 匹配到的特征点以橙色点叠加到结果图，绿色轮廓显示匹配区域，避免只看到 PRESENT/MISSING 文字却无法确认特征点。
- 当前实现仍是“轮廓匹配 + 命中个数 + expectedCount”，没有 VM 的边缘学习/DL 有无检测；后者作为后续扩展。

### 12.14 特征匹配与 SIFT 拆分（2026-12-06）

VisionMaster 的「特征匹配」是边缘特征模板匹配（建模 ROI 学习边缘点 + 梯度方向，搜索时按角度/尺度遍历），与 SIFT 局部描述子是两条不同流程。此前 `feature_match` 实际是 SIFT，与 VM 语义不符，本轮拆分：

- 新增 `FeatureMatchOp`（op 仍为 `feature_match`，标题「特征匹配」），继承 `ContourMatchOp`，复用边缘特征模板、金字塔、角度/尺度搜索内核。
- 参数表按 VM 习惯裁剪：移除 `skew*`、`scaleMode`、`scaleX/Y*`、`autoScale`，共 46 个参数；默认 `matchMode=precise`、`angleMin/Max=-180/180`、`angleStep=2`、`scaleMin/Max=0.5/1.5`、`scaleSteps=6`、`minScore=0.5`、`maxCount=5`、`drawPoints=true`（绘制匹配特征点）。
- `setParams` 对缺省字段注入上述默认值，旧方案加载后行为稳定。
- 原 SIFT 实现迁移为独立节点 `SiftMatchOp`（op `sift_match`，标题「SIFT 特征匹配」，25 个参数），保留 knnMatch ratio、场景聚类、每簇 RANSAC 单应、多实例与内点绘制。
- 前端 `MATCH_MODEL_OPS` 统一包含 `contour_match` / `feature_match` / `fast_match` / `high_precision_match`，特征模型训练、建模 ROI、搜索 ROI 编辑区对 `feature_match` 可见；预览、缩略图、节点摘要同步支持。
- 旧方案兼容：`FlowCanvas.loadGraph` 检测 `feature_match` 节点上的 SIFT 专有参数（`features` / `ratio` / `minInliers`），自动迁移为 `sift_match`，避免旧工程打开后按边缘模型执行。
- 示例：内置「特征匹配」改为边缘特征流程（3 个旋转/缩放目标，count=3、best≈0.95、modelPoints≈2318、OK）；新增「SIFT 特征匹配」示例沿用原 SIFT 参数（count=3、best≈0.92、OK）。
- 示例样本更新：原 4×5 周期方格模板存在 180° 对称歧义，且 0.85/1.15 两个目标落在默认尺度网格（0.5–1.5，6 档：…0.9/1.1/1.3…）之外，实测三项分数仅 0.950/0.887/0.789，`minScore` 提到 0.9 时只剩 1 个目标。现改为 `featurebadge` 非对称徽标（圆环 + L 形块 + 斜条 + 单角缺口 + 细纹理区），目标尺度改用 0.9/1.1/1.3 对齐搜索网格；`minScore=0.9` 下 3/3 命中（0.968–0.974），SIFT 示例同样 3/3。
- 算子总数 176；`/api/operators` 校验 `feature_match` 46 参数、`sift_match` 25 参数，UI 冒烟确认两个示例均 3/3 OK 且模型/搜索区正常渲染。

### 12.15 目标定位与角度定位（2026-12-06）

按 VM 的定位语义新增两个节点（VM 本身没有同名独立算子，这里落成两个能力入口）：

`target_locate` 目标定位：

- `FeatureMatchOp` 的参数裁剪层，底层仍是边缘特征模板 + 金字塔 + 角度/尺度搜索，不另写匹配算法。
- 参数收口为模板/模型、搜索 ROI、`minScore`、`maxCount`、`expectedCount`、角度/尺度、极性/对比度/特征尺度、排序、判定和绘制，共 34 个参数。
- 默认 `expectedCount=1`、`judgeEnable=true`、`judgeField=count`、`judgeOp=ge`、`judgeLow=1`，适合“找目标并输出位姿”。
- 位姿沿用 `feature_match` 的 `items[]` 结构并写入 `ctx.poses` / `lastPose`。
- 示例「目标定位」复用 `featurebadge` 样本：3 个目标、`minScore=0.5` 时 3/3，`ok=true`。

`angle_locate` 角度定位：

- 对齐 VM 直线查找/角平分线：不依赖上游 `fit_line`/`hough_lines`，自带基线 + 卡尺。
- 流程：基线 A/B → 每根卡尺垂直扫描 → 亚像素边缘 → 极性/强度/位置选边 → 鲁棒直线拟合 → 单线角度 / 双线夹角 / 角平分线 → 原点位姿。
- 参数：基线百分比、卡尺数量/长度/宽度/滤波、扫描角、极性、边缘选择、边缘阈值、最小强度、L2/Huber/鲁棒拟合、最大残差、最少内点、离群点剔除、输出角度模式、有向/无向、角度补偿、原点模式、参考框和内置判定，共 38 个参数。
- 输出：`angle/angleDisplay`、`angleA/angleB`、`includedAngle`、`bisectorAngle`、`x/y` 原点、`rms`、`inliers`、`points`、`lineA/lineB`、`intersectionX/Y`；位姿写入总线，可直接接 `pose_align`。
- 单线 0°/180° 歧义：有向模式用基线方向定向；对称/可翻转零件用双线或先用 `target_locate` 粗定位再精测角度。
- 新增示例：
  - 「角度定位·直边」暗底亮区、单一边界；实测 `-18.00°`、RMS `0.09px`、20/20 内点、OK。
  - 「角度定位·角平分线」亮板 V 形槽；实测两条边 `-129.81°/-50.19°`、夹角 `79.61°`、角平分线 `-90.00°`、32/32 内点、OK。
  - 「角度定位·旋转直角件」后端每次实时生成 360 帧 1280×800（完整 360° 旋转）和 10fps MP4，PNG 存 `data/sequences/angle_motion_360`，逐帧真值存 `ground_truth.json`。`searchMode=auto`（Canny + HoughLinesP 找最长直边，24 卡尺精修，亮侧定向输出 0~360°），360/360 帧命中，最大误差 `0.0202°`、平均 `0.0058°`、RMS ≤`0.0961px`、24/24 内点。
- 角度定位新增 `searchMode=caliper/auto`、`angleRange=360`、`angle360` 输出；自动模式用亮侧定向解决单线 180° 歧义。结果绘制改为绿色拟合线/方向箭头、左上角黑底绿字标签，视频分辨率提升到 1280×800。
- 自动双线与角平分线：`searchMode=auto + mode=two_line` 自动找两条不同方向的最长直线，分别卡尺精修；`outputMode=bisector` + `bisectorSide=bright/dark` 在四条平分线方向中采样选亮侧/暗侧，输出连续 0~360° 角。新增 `/api/examples/bisector-motion`：每次生成 360 帧 1280×800、10fps 的 90° 亮楔形整周旋转视频（`data/sequences/bisector_motion_360`）。场景整体偏 -45°，第 0 帧两条边为 -45°/+45°，角平分线初始值为 0°，随后连续转到 359°。实测 360/360 帧命中，最大误差 `0.0173°`、平均 `0.0060°`、RMS ≤`0.1132px`、48/48 内点；内置「角度定位·旋转角平分线」。
- 圆角度标定：`searchMode=circle` 用 HoughCircles 找圆，再用 72 条径向卡尺精修圆心/半径；选最大圆 A 和明显更小的圆 B，用 A→B 圆心向量定义 0~360° 有向角。新增静态图片示例「圆角度标定·图片」（`ex-circleangle-scene.png`，大圆 r64 + 右侧小圆 r24，角度 0°）和视频示例「圆角度标定·旋转」；`/api/examples/circle-angle-motion` 每次生成 360 帧 1280×800、10fps（`data/sequences/circle_angle_motion_360`）。实测 360/360 帧命中，最大误差 `0.0230°`、平均 `0.0045°`；`tools/verify_angle_motion.py --example circle` 可复验。
- 运动视频生成接口：`POST /api/examples/angle-motion` / `POST /api/examples/bisector-motion` / `POST /api/examples/circle-angle-motion` / `POST /api/examples/feature-motion`，各自进度接口；每次点击示例都会重新生成帧和 MP4，旧视频尽量清理。前端「生成示例」已支持按 `videoApi/videoProgressApi` 切换不同视频示例。`tools/verify_angle_motion.py --example angle|bisector` 可一键重新生成并逐帧复验。
- 多目标特征匹配视频：`POST /api/examples/feature-motion` 每次生成 360 帧 1280×800、10fps，每帧 4 个不规则四边形，角度按 5° 步进且四者互不相同，位置围绕四个区域漂移；同一次绘制生成 `mark.png` 模板并注册为「示例·多目标特征模板」。内置「多目标特征匹配·旋转」用 `feature_match`（±180°/step 5、固定尺度、expectedCount=4）→ 条件判定（count==4）→ 标定转换（`manual_demo`，输出全部 4 个目标的 mm 坐标/角度）→ 机器人输出（世界位姿门控）；需先保存 `manual_demo`。实测 360/360 帧 4/4 命中，平均 60.9 ms/帧、最大 67.9 ms；第 0 帧第 1 个目标 `xMM=17.038、yMM=14.977、angleWorld=-80.72°`，机器人 `unit=mm、frame=world、gateOk=1`。
- 标定转换绘制：十字标记、方向箭头和坐标标签由黄色改为绿色 `accentColor()`，与特征匹配框颜色一致。

位姿层：

- 新增 `pose_common.h`：`publishPose()`、角度归一化。
- `feature_match` / `multi_contour_match` 改用统一发布助手；`shape_match` 补齐 `tplW/tplH/modelX/modelY/scaleX/scaleY` 并写入位姿总线。
- 目标定位、角度定位、形状匹配均可接 `pose_align`；后续再补测量/面积工具的 ROI 跟随。

算子总数 178，新增「定位」分类（2 个）。下一步是 2/3/4/N 点平面标定 + `calib_transform`，把像素位姿映射到 mm/机器人坐标。

### 12.16 平面标定与标定转换（2026-12-06）

新增平面标定（图像像素 ↔ 世界/机器人平面），与相机内参/去畸变分开：

- 求解模式：
  - `similarity`：2 点相似变换（平移 + 旋转 + 均匀尺度）；2 点用解析解，3 点以上用 Umeyama 最小二乘。
  - `affine`：3 点仿射；更多点用 `estimateAffine2D` 最小二乘。
  - `homography`：4 点单应；更多点用 `findHomography` 最小二乘。
  - `auto`：按点数自动选择 2 点相似 / 3 点仿射 / 4 点以上单应。
- 输出矩阵、RMS、最大残差、逐点残差、尺度、旋转；每条标定保存到 `data/calib/plane/<id>.json`。
- 后端接口：`GET/POST /api/calib/plane`、`POST /api/calib/plane/solve`、`GET/DELETE /api/calib/plane/{id}`、`POST /api/calib/plane/{id}/validate`。
- 新增 `GET /api/source/image` 返回当前数据源原图，用于几何面板点击取点。
- 前端「相机几何 → 平面标定」页：标定类型、图像/世界点表格、从当前图像点击取点、求解、矩阵/残差展示、保存/载入/删除。
- 新增 `calib_transform` 节点：读取像素位姿和平面标定，输出 `xMM/yMM/angleWorld`；支持 `flipX/flipY`、`angleOffset` 和多目标 `poseIndex`。
- 世界位姿写入 `ctx.worldPoses` / `lastWorldPose`，不覆盖 `ctx.poses`；`pose_align` / ROI 跟随继续使用像素位姿。
- 角度映射：把像素角度转成方向向量，在当前点前进 10px 后再做同一单应变换，最后求世界角度；对相似/仿射/单应都成立。
- 实测：2 点平移+尺度矩阵正确；4 点单应残差 0；90° 旋转+0.1 尺度时，角度 -18° → 72°；`flipY` 后 y 和角度同时反向；`angle_locate → calib_transform` 输出 (32.005, 19.515) mm、-18.0004°。
- 算子总数 179，「定位」分类 3 个（目标定位、角度定位、标定转换）。

### 12.17 模拟机器人通信（2026-12-06）

新增 `robot_output`（机器人输出·模拟），先把机器人报文格式和角度方向跑通，再接真实通信：

- 读取 `ctx.worldPoses`（`calib_transform` 输出的 mm/世界位姿）或 `ctx.poses`（定位节点像素位姿）；`poseSource` 为空时优先 `lastWorldPose`，否则 `lastPose`。
- 支持 JSON / ASCII 两种报文；`angleMode=360/signed`、`angleOffset`、`requireOk`。
- 不建立真实网络连接；把 `seq/valid/ok/x/y/angle/unit/frame/payload` 写入节点 stats，前端节点卡片显示完整报文和“已发送/无效”状态。
- 像素位姿会标记 `unit=px, frame=image`，世界位姿标记 `unit=mm, frame=world`；避免把像素角度误当机器人坐标。
- 内置「机器人输出·模拟」示例：圆角度标定 → 机器人输出，节点卡片显示 `{"seq":1,"valid":1,"ok":1,"x":450.0,"y":300.0,"angle":0.0,"unit":"px","frame":"image"}`。
- 实测：像素位姿输出 x=450,y=300,angle=0；接入 `calib_transform` 后 ASCII 报文为 `RES,1,1,1,45.000,30.000,0.000,mm,1.000`。
- 算子总数 180；下一步在同一节点替换传输层为 TCP Client/Server 或 Modbus TCP，报文格式不变。
- 手动4点标定示例：新增 `ex-manualcalib4-scene.png`（900×600 深色背景 + 四个白色十字标记，(100,100)/(800,100)/(800,500)/(100,500)）和「手动4点标定图」。示例不自动标定，用户打开「相机几何 → 平面标定 → 从当前图像取点」，用鼠标依次点击四个十字（默认点击取点），世界坐标填 (0,0)/(80,0)/(80,50)/(0,50) mm，求解 4 点单应后保存 `manual_demo`；点击取点会自动清掉初始空白行，表格只保留实际点击的 4 个点。生成示例后的提示会列出完整步骤。
- 手动标定·特征匹配输出示例：新增 `ex-manualfeature-scene.png`（单个旋转 12° 的不规则四边形，替代原来的 3 个特征目标）和「不规则矩形特征匹配输出」。流程为 特征匹配 → 条件判定 → 标定转换（`manual_demo`）→ 机器人输出（模拟，`gateSource=条件判定`）；缺少 `manual_demo` 时标定转换节点报错。实测 count=1、best=0.9817、角度 -12.002°，标定输出约 `xMM=40.36, yMM=24.88, angleWorld=-13.10°`，机器人 `angle=346.90°, unit=mm, frame=world, gateOk=1`。新增 `POST /api/calib/point`（ROI 内 Hough/亮斑质心）保留作为取点方式之一，机器人输出 `gateSource` 门控保持。

### 12.18 后续（P3 剩余）

- 卡尺/ROI 位置跟随（读取 `ctx.poses` 做坐标变换）。
- 相机标定接入 mm 当量（当前仍手动 `mmPerPixel`）。
- 线芯粘连分割（分水岭/实例分割）。
- 颜色训练/DL 颜色分类（本轮已完成 `colorMode=custom + customColors` 自定义 HSV 范围和标签，未做学习型颜色模型）。
- 更完整的自动回归测试。
