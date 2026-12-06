# 视觉算子流程、示例与参数详解

> 本文把项目中常用的 8 个视觉算子整理成独立手册，按“功能定位 → 处理流程 → 内置示例 → 参数含义与调参作用 → 输出字段 → 调参建议”的顺序说明。
>
> 覆盖算子：轮廓匹配、灰度面积、颜色面积、宽度测量、特征有无、斑点计数、灰度比对、颜色有无。
>
> 文档基于当前后端算子定义和内置示例配置编写。参数默认值、范围以参数面板和后端 `OpInfo` 为准。

---

## 目录

1. [阅读约定](#阅读约定)
2. [轮廓匹配 `contour_match`](#1-轮廓匹配-contour_match)
3. [灰度面积 `gray_area`](#2-灰度面积-gray_area)
4. [颜色面积 `color_area`](#3-颜色面积-color_area)
5. [宽度测量 `width_measure`](#4-宽度测量-width_measure)
6. [特征有无 `feature_presence`](#5-特征有无-feature_presence)
7. [斑点计数 `blob_count`](#6-斑点计数-blob_count)
8. [灰度比对 `gray_compare`](#7-灰度比对-gray_compare)
9. [颜色有无 `color_presence`](#8-颜色有无-color_presence)
10. [组合流程与调参速查](#9-组合流程与调参速查)

---

## 阅读约定

### ROI、多 ROI 与屏蔽区

- 这 8 个算子中的检测/测量类算子都支持 **ROI**。参数面板里的 `roiX/roiY/roiW/roiH` 是相对整幅图像的百分比矩形；例如 `roiX=10, roiW=50` 表示从图像宽度 10% 处开始，宽度占 50%。
- `rois` 是预览画布上画出的图形 ROI（矩形、圆形、多边形等）序列化后的隐藏参数，普通使用时不需要手工编辑。
- `rois` 中带 `exclude:true` 的图形是 **屏蔽区**。屏蔽区会从所在 ROI 的二值掩膜和用于计算占比/均值的有效面积中扣除。
- 多个 ROI 时，顶层 `areaPx/count/ratio` 等通常是汇总值，逐 ROI 结果在 `rois[]` 中；判定时需要注意当前算子是否要求“每个 ROI 都通过”。

### 判定字段与比较方式

测量/检测类算子通常提供以下内置判定参数：

| 参数 | 含义 |
|---|---|
| `judgeEnable` | 是否启用内置 OK/NG 判定。关闭时算子只输出测量值，`ok` 默认为 true，OK/NG 交给下游 `condition` 节点。 |
| `judgeField` | 用哪个输出字段参与判定，例如 `areaMM2`、`widthMM`、`count`、`ssim`。 |
| `judgeOp` | 比较方式：`ge`（≥）、`le`（≤）、`gt`（>）、`lt`（<）、`between`（闭区间）、`outside`（区间外）、`eq`（等于）。 |
| `judgeLow` | 判定下限；单边判定时作为比较值；`eq` 时作为期望值。 |
| `judgeHigh` | 判定上限，主要用于 `between/outside`。 |

启用判定后，算子把判定结果写入 `ok`、`judgeValue`、`judgeReason`，很多算子还会把 `hit` 同步为 OK/NG。未启用判定时，不同算子对 `hit` 的默认含义不同：有的表示“有结果”，有的表示“算法命中”。

### 单位、坐标和角度

- `mmPerPixel > 0` 时，测量类算子会附带 mm 或 mm² 输出；为 0 时只输出像素值。
- 轮廓匹配的 `angle` 是目标相对模板参考方向的旋转角差，顺时针为正，模板方向记为 0°。
- 角度定位类算子的 `angle360` 是 0~360° 有向角；本文涉及的匹配/测量算子主要使用 `angle`。
- `matchX/matchY` 通常是区域内结果（连通域或颜色区域）的面积加权中心；没有结果时回退到 ROI 中心。

### 绘制开关

`draw` 控制是否在结果图上绘制 ROI、检测框、标签等。关闭 `draw` 不会影响算法计算和 `stats` 输出，只会让结果图保持原始输入（或少画内容）。`drawPoints`、`drawAngle`、`drawIndex`、`showArea`、`showDiff` 等通常是更细的绘制开关，不参与检测逻辑。

---

## 1. 轮廓匹配 `contour_match`

### 1.1 功能定位

轮廓匹配使用模板的边缘点和梯度方向，在输入图中搜索相同轮廓目标，输出目标位置、角度、尺度、分数和匹配点数。它适合：

- 零件定位、抓取点定位；
- 先定位再摆正/测量；
- 多目标计数；
- 特征有无（底层同样使用轮廓匹配）。

它不依赖模板灰度绝对值，主要依赖边缘方向和相对位置，因此对光照变化比灰度模板匹配更稳。

### 1.2 处理流程

```text
参考模板资产/训练模型
  → 灰度化
  → Canny/Sobel 提取边缘点和梯度方向
  → 按对比度、链长、极性、掩膜筛选边缘点
  → 建立模板金字塔
输入图
  → 按搜索 ROI 裁出搜索区域
  → 建立图像金字塔
  → 顶层按 (x, y, θ, scaleX, scaleY, 横切角) 粗搜
  → 用模板边缘梯度方向与图像梯度方向的余弦相似度打分
  → 候选逐层下传、局部爬山、步长减半
  → 底层亚像素精修
  → ROI 二次校验 + 重叠率 NMS
  → 按分数/角度/坐标排序输出
```

关键点：

1. **边缘建模**：模板不是直接拿灰度图做 NCC，而是提取边缘点并记录每个点相对匹配点的位置、梯度方向和幅值。弱梯度会被软门限抑制。
2. **金字塔**：`feature` 是最细层因子，`speed` 是最粗层因子；层数越多、角度/尺度/横切角档位越密，耗时越高。
3. **评分**：用梯度方向余弦相似度累加，分数越高表示轮廓方向和形状越一致。`minScore` 是最终得分阈值，不是“目标存在概率”。
4. **后处理**：重叠率 NMS 去掉重复框；`minCoverage` 再做一次模板点覆盖率校验；最后按 `sort` 排序并写入位姿总线。
5. **搜索区**：只允许匹配点落在搜索区内；`extendThreshold > 0` 时允许目标在图像边缘被截断。

### 1.3 内置示例

| 示例 | 内容 | 关键配置 | 预期结果 |
|---|---|---|---|
| 轮廓匹配 | 1280×1024 白底，20 个 100px 圆角阶梯物体（左 50×100 + 右 50×50，中心 40px 白圆），5×4 布局 | 模板 104×104；角度 ±180°、步长 2°；尺度 0.9~1.1、6 档；`minScore=0.4`；`maxCount=20`；`expectedCount=20`；`sort=xy` | 20/20 命中，约 0.15 s（模型已缓存，Release） |
| 轮廓匹配 + 位置修正 | 同一场景 | 匹配节点关闭绘制，后接 `pose_align` | 按序号取目标，摆正输出 |
| 轮廓匹配（运动视频） | 后端实时生成的目标运动视频 | `backendVideo`，每次生成重新建模 | 视频逐帧定位 |

说明：

- 示例中 `drawCenter=false` 用来关闭红色中心点，避免遮挡中心白圆。
- `minScore > 0.4` 会自动切到更严格的搜索路径：顶层角度/位置步长更细、候选上限更大，召回更稳但耗时明显增加。
- 大图或计算量大时，顶层粗搜可能自动交给 OpenCL；精修仍走 CPU。`stats.oclUsed` 表示本帧是否用了 GPU，`searchMs/refineMs/nmsMs` 分别是粗搜、精修、NMS 耗时。

### 1.4 参数详解

#### 模板、模型与匹配点

| 参数 | 含义 | 调整后的作用 |
|---|---|---|
| `asset` | 参考模板资产 id。必填；模板应只包含要找的目标特征。 | 换模板就是换目标。模板里混入背景边缘会增加误匹配；模板过小会缺少稳定特征。 |
| `model` | 已训练并保存的命名模型（`data/models/contour`）。 | 选择命名模型后直接使用模型里的边缘点、掩膜和训练参数；模板资产被删除时，只要模型文件还在仍可匹配。 |
| `modelRev` | 模型版本/缓存失效标记，通常由训练保存流程维护。 | 一般保持 0；手工改大可用于强制节点重新加载模型缓存。 |
| `mask` | 模板掩膜资产，白色区域参与建模，黑色区域忽略。 | 用来屏蔽模板中不需要的 Logo、孔洞、背景杂物。掩膜过大/过小会改变参与评分的边缘点数量。 |
| `modelX` / `modelY` | 匹配点在模板中的百分比位置，默认 50%/50%（模板中心）。 | 改到目标的实际抓取点/基准点后，输出 `x/y` 和后续位姿会以该点为原点；不影响找到目标，只改变位姿原点。 |

#### 搜索区与边缘截断

| 参数 | 含义 | 调整后的作用 |
|---|---|---|
| `searchMode` | `roi` 只搜索 ROI；`full` 搜索整幅图。 | `roi` 更快、更抗干扰；`full` 适合目标可能出现在任意位置，但耗时和误匹配风险更高。 |
| `roiX/roiY/roiW/roiH` | 百分比矩形搜索区（无图形 ROI 时生效）。 | ROI 越小越快，但目标移出 ROI 会直接漏检；ROI 应覆盖目标可能出现的全部位置并留边。 |
| `roiShapes` | 画布上绘制的矩形/圆形/多边形搜索区，归一化坐标 JSON，多个图形取并集；白色=允许匹配点。 | 比矩形更贴合异形区域，可减少背景干扰。图形过小会漏检，过大则失去加速作用。 |
| `roiMask` | 旧方案的任意形状搜索掩膜资产，白色允许搜索、黑色跳过。 | `roiShapes` 存在时优先用图形；没有图形 ROI 时才用该掩膜。 |
| `extendThreshold` | 延拓阈值 %。`>0` 时允许模板边缘点落在图像外，并按图像内点数归一化评分。 | 目标经常被图像边缘截断时调大，可保住边缘目标；调得过大可能引入边缘误匹配。0 表示严格不延拓。 |
| `calib` | 使用相机标定对输出坐标去畸变（读取相机标定文件）。 | 开启后输出坐标更接近物理坐标；没有相机标定文件时不要开启。它不等同于平面标定 `calib_transform`。 |

#### 角度、尺度与横切角

| 参数 | 含义 | 调整后的作用 |
|---|---|---|
| `angleMin` / `angleMax` | 角度搜索范围，顺时针为正。 | 覆盖零件可能旋转的全部角度。范围越宽越慢；范围过窄会漏掉超出角度的目标。 |
| `angleStep` | 角度搜索步长。 | 调小更精细、更慢；调大更快，但可能漏掉落在档位之间的目标。底层会做亚像素角度精修，所以不必一味调得很小。 |
| `matchMode` | `precise` 精确 / `fast` 快速。 | `fast` 使用更粗的顶层角度/位置步长并关闭亚像素，适合先快速找；`precise` 召回与精度更好但更慢。 |
| `scaleMode` | `uniform` 整体等比缩放 / `xy` X、Y 独立缩放。 | 产品有透视、拉伸或非等比变化时用 `xy`；普通缩放用 `uniform` 更快。 |
| `scaleMin` / `scaleMax` / `scaleSteps` | 整体尺度范围和档数。 | 范围覆盖实际尺寸变化；档数越多越密、越慢。目标尺寸固定时可设 `1/1/1` 大幅提速。 |
| `scaleXMin/scaleXMax/scaleXSteps` | X 方向独立尺度范围与档数。 | 只影响 `scaleMode=xy`；用于横向拉伸/压缩。档数越多越慢。 |
| `scaleYMin/scaleYMax/scaleYSteps` | Y 方向独立尺度范围与档数。 | 只影响 `scaleMode=xy`；用于纵向拉伸/压缩。 |
| `skewMin` / `skewMax` / `skewStep` | 横切角搜索范围和步长。 | 横切角用于描述梯形/斜切变形。范围越宽、步长越小越慢；没有斜切时保持 0/0/1。 |
| `autoScale` | 按模板短边自动选择最粗金字塔层（短边/24），忽略速度尺度的手工选择。 | 模板尺寸变化大或不确定时开启；小模板可能被自动限制到较少层数。 |

#### 边缘建模、评分与结果筛选

| 参数 | 含义 | 调整后的作用 |
|---|---|---|
| `minScore` | 最小匹配分数，0~1，越大越严格。 | 调高减少误匹配但可能漏检弱目标；调低提高召回但误匹配/重复框增多。建议从 0.4~0.6 起调。 |
| `minCoverage` | NMS 后二次校验：最终位姿下匹配到的模板点比例下限，0=关闭。 | 调高可过滤只匹配到局部轮廓的目标；调得过高会误杀被遮挡目标。 |
| `extendThreshold` | 见“搜索区与边缘截断”。 | 同上。 |
| `maxCount` | 最多保留的匹配结果数。 | 调小会截断多目标；目标很多时需调大，太大则增加 NMS/绘制开销。 |
| `expectedCount` | 期望匹配个数。`>0` 时启用内置 count 判定，`count >= expectedCount` 为 OK；0 时不做数量判定，`hit=count>0`。 | 用于多目标计数和 OK/NG。注意是“大于等于期望”，不是严格等于；若要求严格相等，请用下游 `condition` 的 `expectedCount` 或 `eq`。 |
| `overlap` | 最大重叠率；两个候选框重叠超过该比例时抑制其中一个。 | 调低抑制更激进，可去掉重复框但可能误删靠得很近的真实目标；调高保留更多重叠候选，可能重复计数。 |
| `contrast` | 手动阈值模式下的边缘对比度阈值（Canny 高阈值）。 | 调低会保留更多弱边缘，提升弱目标召回但增加噪声；调高只保留强边缘，抗噪但可能漏掉低对比目标。 |
| `thresholdMode` | `manual` 用 `contrast`；`auto` 每层 Otsu；`template` 用模板全分辨率 Otsu 并复用。 | 光照稳定时 `manual` 最可控；光照变化大时 `auto` 自适应；`template` 适合模板与目标对比度接近的场景。 |
| `minChain` | 最小边缘链长，用于过滤短噪点边。 | 调大只保留长边缘，抗噪但可能删掉小目标/被遮挡目标的短边；调小保留更多细节。 |
| `chainMode` | `min` 绝对长度；`ratio` 按模板最大边长的百分比。 | 小模板用 `ratio` 更容易随尺寸自适应；固定尺寸用 `min` 更直观。 |
| `polarity` | `ignore` 忽略明暗方向；`consider` 考虑亮→暗/暗→亮的梯度符号。 | 目标可能明暗翻转时用 `ignore`；需要区分黑白极性时用 `consider`，可减少反极性误匹配。 |
| `noise` | 考虑噪点：降低弱梯度门限。 | 开启提高弱目标/低对比目标召回，但噪点多的图会多出候选；通常在光照差时临时开启。 |
| `speed` | 速度尺度：金字塔最粗层因子。 | 调大更快但顶层更粗，可能漏掉小目标；调小更稳但更慢。 |
| `feature` | 特征尺度：金字塔最细层因子。 | 调大从更粗的层开始，速度快但细节少；调小保留最细层，精度高但慢。 |
| `timeout` | 搜索超时 ms，0=不限。 | 设置上限可避免大图/宽角度搜索卡死；过小会提前返回不完整结果，`stats.timedOut` 会标记。 |

#### 排序、物理单位与绘制

| 参数 | 含义 | 调整后的作用 |
|---|---|---|
| `sort` | 结果排序：`score` 分数、`angle` 角度、`x`、`y`、`xy`（先行后列）。 | 只改变输出顺序和位姿总线的 `items[0]`，不改变检测结果。位置修正按排序后的序号取目标。 |
| `mmPerPixel` | 像素当量，>0 时附加 `xMM/yMM/wMM/hMM`。 | 只影响物理尺寸输出，不影响匹配搜索。 |
| `subpixel` | 底层对 x/y/角度/尺度/横切角做抛物线亚像素精修。 | 开启精度更高、耗时略增；`fast` 模式会忽略该开关。 |
| `lineWidth` | 旋转框线宽 px；0=按图像/目标尺寸自适应。 | 只影响显示，不参与匹配。 |
| `pointsWidth` | `drawPoints=true` 时匹配点连线线宽。 | 只影响显示。 |
| `drawPoints` | 绘制并输出实际匹配到的模板点坐标，按轮廓顺序连线。 | 便于确认匹配到了哪些边缘；会增加 `points` 数据量。关闭可让结果图更干净。 |
| `draw` | 总绘制开关。 | 关闭后仍计算并输出 stats/位姿，只是不画旋转框和文字，适合只取数据。 |
| `drawCenter` | 绘制红色匹配中心点。 | 只影响显示；中心点可能遮挡小目标。 |
| `drawAngle` | 标注目标相对模板的旋转角。 | 只影响显示。 |
| `drawIndex` | 标注 `#序号`，按 `sort` 顺序。 | 只影响显示，序号在 `items[].index` 中仍保留。 |

### 1.5 输出字段

- `count`、`best`、`topScore`、`ok`、`hit`、`judgeValue`、`judgeReason`、`expectedCount`
- `timedOut`、`levels`、`modelPoints`、`searchMs`、`refineMs`、`nmsMs`、`oclUsed`
- `roiShapeCount`、`roiMaskApplied`、`rejectedOutsideRoi`、`extendThreshold`
- `items[]`：`index`、`score`、`x`、`y`、`angle`、`scale`、`scaleX`、`scaleY`、`skew`、`w`、`h`、`tplW`、`tplH`、`modelX`、`modelY`、`matched`、`total`、`outside`、`outsideRatio`、`truncated`、`coverage`、`points`（开启 `drawPoints` 时）

开启 `mmPerPixel` 后每个 item 还会带 `xMM/yMM/wMM/hMM`。

### 1.6 调参顺序建议

1. 固定目标姿态和尺寸，先把 `angleMin=angleMax=0`、`scaleMin=scaleMax=1`、`minScore` 调低到能稳定找到目标。
2. 用 `drawPoints` 看匹配点是否落在目标轮廓上；如果落在背景/杂物上，先修模板、掩膜或 `contrast/minChain`。
3. 逐步扩大角度、尺度、横切角范围，直到覆盖实际变化；不要一开始就把所有范围开到最大。
4. 提高 `minScore` 到刚好能排除误匹配，再用 `minCoverage` 过滤局部匹配。
5. 多目标时调整 `maxCount/overlap/sort/expectedCount`；目标多、图大时再考虑 `speed/feature/autoScale` 和 ROI 缩小。
6. 如果目标在图像边缘被截断，再启用 `extendThreshold`。

---

## 2. 灰度面积 `gray_area`

### 2.1 功能定位

在 ROI 内按灰度范围提取像素，统计面积、占比和连通域数量。适合：

- 白底上的黑块/黑点面积；
- 灰度区间内的污渍、涂层、反光区域；
- 多 ROI 面积汇总；
- 需要面积/数量 OK/NG 的测量工位。

### 2.2 处理流程

```text
输入图 → 灰度化
  → 按 ROI 裁图（可多个 ROI/屏蔽区）
  → grayMin~grayMax 灰度区间二值化（白=保留）
  → 开运算去噪（openSize>0）
  → 扣除屏蔽区
  → 连通域分析
  → 按 minArea/maxArea 过滤连通域
  → 汇总 areaPx/count/areaRatio
  → 计算面积加权中心 matchX/matchY
  → 可选 mm² 换算和内置判定
  → 绘制 ROI/绿色面积覆盖/连通域框
```

说明：

- `grayMin <= grayMax` 时统计区间内像素；`grayMin > grayMax` 时统计 **区间外补集**（低灰度段 + 高灰度段），这是对齐 VisionMaster 像素统计的行为。
- `areaRatio = 有效区域内被统计像素数 / 有效区域面积`；有屏蔽区时，分母是扣除屏蔽区后的面积。
- `count` 是面积过滤后的连通域数量；`components` 是最终保留的连通域条目数（当前实现与 `count` 一致）。

### 2.3 内置示例

| 示例 | 内容 | 关键配置 | 结果 |
|---|---|---|---|
| 灰度面积 | 640×400 白底，中央 200×120 黑矩形 | 灰度 0~100；`mmPerPixel=0.1`；判定 `areaMM2 between 230 250` | `areaPx=24000`、`areaMM2=240`、OK |
| 多 ROI + 屏蔽区 | 两个矩形 ROI 各含一个暗块，另有一个屏蔽区 | `rois` 两个矩形 + 一个 `exclude` 矩形；判定 `areaMM2 between 72 77` | `roiCount=2`、按 ROI 输出面积，屏蔽区从统计中扣除，约 74.4 mm²、OK |

### 2.4 参数详解

| 参数 | 含义 | 调整后的作用 |
|---|---|---|
| `rois` | 画布图形 ROI 数组（归一化矩形/圆形/多边形；`exclude:true` 为屏蔽区）。 | 支持多区域统计和屏蔽干扰。ROI 越贴合目标，占比越有意义；屏蔽区用于排除夹具、反光、文字等。 |
| `roiX/roiY/roiW/roiH` | 百分比矩形 ROI；没有图形 ROI 时生效。 | 缩小 ROI 可排除背景、提高速度；但目标移出 ROI 会漏统计。 |
| `grayMin` / `grayMax` | 灰度区间，0~255，白色（255）为保留。 | 决定“哪些像素算面积”。区间过宽会把背景算进来；过窄会漏掉目标边缘。`grayMin>grayMax` 时统计补集，通常只在需要“排除中间灰度”时使用。 |
| `openSize` | 开运算核尺寸，0=关闭；内部会强制奇数。 | 调大可去掉小噪点/毛刺，但会腐蚀细小目标，导致面积偏小；噪点多时从 3 开始试。 |
| `minArea` | 连通域最小面积，小于该值的连通域被丢弃。 | 调大可过滤噪点和小污渍；调得过高会漏掉真实小目标。 |
| `maxArea` | 连通域最大面积，0=不限。 | 调小可排除大面积背景/整片区域；0 表示不限制。 |
| `mmPerPixel` | 像素当量，>0 时输出 `areaMM2`，并计算 `matchXMM/matchYMM`。 | 只影响物理单位换算，不影响二值化和面积像素数。设置错误会让 OK/NG 整体偏移。 |
| `judgeEnable` | 是否启用内置判定。 | 开启后节点直接输出 OK/NG；关闭则交给下游 `condition`。 |
| `judgeField` | 判定字段：`areaPx` / `areaMM2` / `areaRatio` / `count`。 | 想按面积判定选 `areaMM2`（需设 `mmPerPixel`，否则回退像素面积）；想按数量判定选 `count`。 |
| `judgeOp` | 判定方式：`ge/le/gt/lt/between/outside/eq`。 | 单边公差用 `ge/le`；上下限用 `between`；排除中间区间用 `outside`；精确数量用 `eq`。 |
| `judgeLow` / `judgeHigh` | 判定下限/上限。 | `between/outside` 会取两者的最小/最大值作为区间端点；`eq` 用 `judgeLow` 作为期望值。 |
| `showArea` | 用实心绿色覆盖所有计入面积的像素。 | 只影响显示，便于确认统计区域；关闭后只看 ROI 和连通域框。 |
| `draw` | 绘制 ROI、面积覆盖和连通域。 | 关闭后仍输出 stats，结果图保持输入。 |

### 2.5 输出字段

- 汇总：`areaPx`、`areaMM2`、`areaRatio`、`count`、`components`、`roiCount`、`maskCount`
- 位置：`matchX`、`matchY`；`mmPerPixel>0` 时附加 `matchXMM`、`matchYMM`
- 判定：`ok`、`hit`、`judgeValue`、`judgeField`、`judgeOp`、`judgeLow`、`judgeHigh`、`judgeReason`
- 明细：`rois[]`（每个 ROI 的 `roiPx`、`areaPx`、`areaRatio`、`count`、`matchX/matchY`、`items[]`）、`items[]`（连通域 `x/y/w/h/area/cx/cy`）

### 2.6 调参建议

1. 先打开 `showArea`，确认绿色覆盖正好落在目标上；覆盖不对时先调 `grayMin/grayMax`。
2. 用 `minArea` 去噪点，用 `maxArea` 排除整片背景；不要把 `minArea` 调到接近真实目标面积。
3. 边缘毛刺多时加 `openSize=3`；面积偏小则退回 0 或减小核。
4. 需要 mm² 时先确认 `mmPerPixel`，再设置 `judgeLow/judgeHigh`。
5. 多 ROI 时检查每个 `rois[].areaPx`，确认屏蔽区没有把有效面积过度扣除。

---

## 3. 颜色面积 `color_area`

### 3.1 功能定位

在 ROI 内按 HSV 颜色范围提取像素，统计颜色面积/占比/连通域数量。适合：

- 彩色端盖、胶条、线束面积；
- 红/绿/蓝/黄等颜色区域统计；
- 黑/白目标（通过 V/S 约束）；
- 多颜色分别统计（串联多个 `color_area` 节点）。

### 3.2 处理流程

```text
输入图 → BGR 转 HSV
  → 按 ROI 裁图（可多个 ROI/屏蔽区）
  → H/S/V 上下限二值化（H 下限>上限时跨 0° 两段）
  → 开运算去噪
  → 扣除屏蔽区
  → 连通域分析
  → 按 minArea/maxArea 过滤
  → 汇总 areaPx/areaRatio/count
  → 面积加权中心 matchX/matchY
  → 可选 mm² 换算和内置判定
  → 绘制绿色面积覆盖/连通域框
```

H 是 OpenCV 的 0~180 色相（不是 0~360）：红色通常用 `H 170~10` 表示跨 0°，绿色约 `35~85`，蓝色约 `100~130`，黄色约 `20~35`。黑色没有稳定色相，主要靠 `V` 低；白色靠 `S` 低、`V` 高。

### 3.3 内置示例

| 示例 | 内容 | 关键配置 | 结果 |
|---|---|---|---|
| 颜色面积·红 / 绿 / 蓝 / 黄 | 浅灰底四个直径 60px 圆 | 每个示例只保留对应 HSV 范围；`mmPerPixel=0.1`；判定 `areaMM2 between 27 30` | 每个圆约 2909 px / 29.09 mm²，OK |
| 颜色面积·四色 | 同一张四色图 | 四个 `color_area` 节点串联，各接一个条件判定 | 四个颜色分别统计，均 OK |
| 颜色面积·黑 / 白 | 浅灰底黑圆、白圆 | 黑：`H 0~180, S 0~255, V 0~50`；白：`H 0~180, S 0~40, V 220~255` | 各约 2820 px / 28.2 mm²，OK |

### 3.4 参数详解

颜色面积与灰度面积的 ROI、形态学、面积筛选、判定和绘制参数含义基本一致，下面重点列出颜色相关参数和差异。

| 参数 | 含义 | 调整后的作用 |
|---|---|---|
| `rois` / `roiX/roiY/roiW/roiH` | ROI、多 ROI、屏蔽区，同灰度面积。 | 只统计 ROI 内颜色；屏蔽区从面积和分母中扣除。 |
| `hMin` / `hMax` | 色相范围 0~180。`hMin>hMax` 表示跨 0° 两段（红色常用）。 | 决定选哪种颜色。范围越宽包含的相近颜色越多；范围过窄会漏掉颜色渐变/光照偏移的像素。 |
| `sMin` / `sMax` | 饱和度范围 0~255。 | 提高 `sMin` 可排除灰白低饱和背景；降低 `sMin` 会纳入更多浅色/灰色像素。白色目标通常要求低 `sMax`。 |
| `vMin` / `vMax` | 明度范围 0~255。 | 提高 `vMin` 排除暗背景；降低 `vMax` 可限制过亮区域。黑色目标通常要求低 `vMax`。 |
| `openSize` | 开运算核，0=关闭，内部取奇数。 | 去小噪点/毛刺；调大会腐蚀小色块，导致面积偏小。 |
| `minArea` / `maxArea` | 连通域面积筛选；`maxArea=0` 不限。 | 过滤噪点和大面积背景。调高 `minArea` 会漏掉小色块；调低 `maxArea` 会排除大面积同色区域。 |
| `mmPerPixel` | 像素当量，>0 时输出 `areaMM2`。 | 只影响单位换算；颜色分割本身不受影响。 |
| `judgeEnable` | 启用内置判定。 | 开启后节点直接 OK/NG；关闭交给条件判定。 |
| `judgeField` | `areaPx/areaMM2/areaRatio/count`。 | 按面积、面积占比或连通域数量判定。`areaMM2` 在未设 `mmPerPixel` 时回退为像素面积。 |
| `judgeOp` | `ge/le/gt/lt/between/outside/eq`。 | 单边/区间/排除区间/精确数量。 |
| `judgeLow/judgeHigh` | 判定下限/上限。 | 与 `judgeOp` 配合设置公差。 |
| `showArea` | 实心绿色覆盖计入面积的像素。 | 只影响显示，用于确认颜色分割是否准确。 |
| `draw` | 绘制 ROI/覆盖/连通域。 | 关闭后仍输出数据。 |

### 3.5 输出字段

与灰度面积一致：`areaPx`、`areaMM2`、`areaRatio`、`count`、`components`、`matchX/matchY`、`rois[]`、`items[]`、判定字段；另输出 `hsv` 当前 HSV 范围，便于核对颜色配置。

### 3.6 调参建议

1. 先用 `showArea` 看绿色覆盖；覆盖不全时先调 `sMin` 和 `vMin`，再调 `hMin/hMax`。
2. 红色跨 0° 时保持 `hMin > hMax`；不要把它当成非法输入。
3. 背景是灰白时，提高 `sMin` 通常最有效；黑色/白色目标不要只靠 H，必须配合 V/S。
4. 反光导致面积碎裂时，先用 `openSize=3` 或放宽 S/V；仍然碎裂时考虑减小 `minArea`。
5. 多颜色统计用多个 `color_area` 节点串联，每个节点只负责一个颜色范围，避免一个节点里混合多个不相邻 H 区间。

---

## 4. 宽度测量 `width_measure`

### 4.1 功能定位

沿一条卡尺线扫描一维灰度，找出一对边缘并测量两条边缘之间的距离。适合：

- 条状物宽度、间隙、线宽；
- 单一边缘对的尺寸测量；
- 需要像素/毫米宽度 OK/NG 的工位。

如果一次要测整排引脚、多个间隙或节距，请使用 `spacing_measure`，不是本算子。

### 4.2 处理流程

```text
输入图 → 灰度化
  → 由 (x1Pct,y1Pct) 到 (x2Pct,y2Pct) 建立卡尺线
  → 沿卡尺线取一维灰度剖面
  → 垂直方向多条扫描线平均（caliperWidth）
  → 一维高斯滤波（filterSize）
  → 梯度计算与边缘阈值（edgeThreshold）
  → 按极性筛选边缘（polarity）
  → 组合候选边缘对（相邻边缘）
  → 按 pairMode 选择一对（first/last/widest/...）
  → 可选理想宽度/偏差/最小边缘分数过滤
  → 亚像素插值求宽度
  → 可选 mm 换算和判定
  → 绘制卡尺带、边缘、边缘对和宽度标签
```

说明：卡尺的方向就是起点到终点的方向，宽度沿这条线测量；`caliperWidth` 是在与卡尺垂直方向上的平均宽度，不是目标宽度。

### 4.3 内置示例

| 示例 | 内容 | 关键配置 | 结果 |
|---|---|---|---|
| 宽度测量 | 深色底中央 80px 白色竖条 | 卡尺 30%→70%（水平）；`caliperWidth=5`；`edgeThreshold=20`；`mmPerPixel=0.1`；判定 `widthMM between 7.9 8.1` | `widthPx≈79.92`、`widthMM≈7.99`、OK |

### 4.4 参数详解

| 参数 | 含义 | 调整后的作用 |
|---|---|---|
| `x1Pct/y1Pct` | 卡尺起点百分比坐标。 | 改变测量位置。起点应放在目标一侧的背景/边缘外，确保扫描线穿过完整宽度。 |
| `x2Pct/y2Pct` | 卡尺终点百分比坐标。 | 与起点共同决定扫描方向。终点应穿过另一侧边缘；卡尺太短会扫不到边缘对。 |
| `caliperWidth` | 卡尺宽度（沿垂直卡尺方向平均的扫描线宽度），px。 | 调大平均更多行，抗噪更好，但会模糊斜边/窄目标，可能把邻近边缘混在一起；调小更锐利但更怕噪声。 |
| `filterSize` | 沿扫描方向的一维高斯滤波核，内部取奇数。 | 调大平滑噪声、减少伪边缘，但会削弱弱边缘、让相邻边缘更难分开；边缘清晰时用 1~3。 |
| `polarity` | 起始边缘极性：`any` / `darkToLight` / `lightToDark`。 | 选错极性会找不到边缘对。白条在暗底上通常从暗到亮开始，选 `darkToLight` 更稳；不确定时用 `any`。 |
| `pairMode` | 边缘对选择：`first/last/widest/narrowest/strongest/weakest/nearest`。 | `first` 取最靠前的边缘对；`last` 取最后；`widest/narrowest` 取宽度最大/最小；`strongest/weakest` 取边缘强度；`nearest` 取最接近 `idealWidthPx` 的对。多条边缘干扰时用它锁定目标。 |
| `idealWidthPx` | 理想宽度（像素），供 `nearest` 和宽度偏差过滤使用。 | 设置为产品标称宽度；0 表示不提供参考。它本身不改变测量，只影响候选对选择。 |
| `widthTolPx` | 允许宽度偏差 px，>0 时过滤超出 `idealWidthPx ± widthTolPx` 的候选对。 | 调小可排除邻近干扰边缘，但可能把真实宽度波动过滤掉；0 表示不过滤。 |
| `minEdgeScore` | 最小边缘分数（一对边缘中较弱者的强度下限）。 | 调高只保留强边缘，抗噪但可能漏掉低对比边缘；调低保留弱边缘。 |
| `edgeThreshold` | 梯度阈值，0~255。 | 调低检测更多弱边缘，容易受噪声影响；调高只保留明显边缘，但低对比目标可能找不到。 |
| `subpixel` | 亚像素插值。 | 开启后宽度精度更高；关闭更快，但边缘定位受像素栅格限制。 |
| `mmPerPixel` | 像素当量，>0 时输出 `widthMM`。 | 只影响单位换算；标定错误会让 mm 判定整体偏差。 |
| `judgeEnable` | 启用内置判定。 | 开启后直接输出 OK/NG；关闭交给 `condition`。 |
| `judgeField` | `widthMM` / `widthPx`。 | 有 `mmPerPixel` 时优先用 `widthMM`；没有标定时用 `widthPx`。 |
| `judgeOp` | `ge/le/gt/lt/between/outside/eq`。 | 宽度公差常用 `between`；单边限宽用 `ge/le`。 |
| `judgeLow/judgeHigh` | 判定下限/上限。 | 与 `judgeOp` 配合。 |
| `draw` | 绘制卡尺带、边缘、边缘对和标签。 | 关闭后仍输出测量值。 |

### 4.5 输出字段

- `widthPx`、`widthMM`、`edge1`、`edge2`、`edgeScore`
- `candidateCount`、`candidates[]`、`edges[]`、`pairs[]`
- `centerX`、`centerY`、`angle`
- `polarity`、`selectedPair`
- 判定字段：`ok`、`hit`、`judgeValue`、`judgeField`、`judgeOp`、`judgeLow`、`judgeHigh`、`judgeReason`
- 失败时：`error=卡尺线太短` 或 `error=未找到边缘对`，并输出 `judgeReason`

### 4.6 调参建议

1. 先打开绘制看卡尺是否完整穿过目标两侧边缘；卡尺端点不要落在目标内部。
2. 没有边缘对时，先改 `polarity`，再降低 `edgeThreshold/minEdgeScore`，最后再加大 `caliperWidth/filterSize`。
3. 有多余边缘对时，减小 `caliperWidth`、增大 `minEdgeScore`，或用 `pairMode=nearest + idealWidthPx + widthTolPx` 锁定目标。
4. 宽度重复性差时，开 `subpixel`，适当增大 `caliperWidth`，并保证卡尺与边缘垂直。
5. mm 判定前先确认 `mmPerPixel` 与图像分辨率一致。

---

## 5. 特征有无 `feature_presence`

### 5.1 功能定位

用轮廓匹配在 ROI 内寻找指定模板特征，按命中个数判断“有/无”或“缺几个”。适合：

- Logo、标签、连接器、零件特征有无；
- 多件产品上某个特征是否齐全；
- 单件 ROI 判断特征是否存在。

它是 `contour_match` 的简化封装：内部固定使用精确匹配、自动数量和 `present = count >= expectedCount`。

### 5.2 处理流程

```text
参考模板资产
  → 内部创建 ContourMatchOp（precise、contrast=30、speed=8、feature=1）
  → 在 ROI 内做边缘特征匹配
  → 取命中个数 count、最高分 best
  → present = count >= expectedCount
  → missingCount = max(0, expectedCount - count)
  → presentRatio = count / expectedCount
  → 绘制匹配框/特征点 + PRESENT/MISSING 状态条
```

### 5.3 内置示例

| 示例 | 场景 | 配置 | 结果 |
|---|---|---|---|
| 特征有无·全部 | 3 个零件都有 logo | ROI 全图；`minScore=0.6`；`expectedCount=3`；角度 ±180°/10° | count=3、missing=0、present=true、OK |
| 特征有无·缺一个 | 第 3 个零件缺 logo | 同上 | count=2、missing=1、presentRatio≈0.667、present=false、NG |
| 特征有无·单件 | ROI 只框一个零件 | `expectedCount=1` | count=1、present=true、OK；这是 VisionMaster 做“有无”最常见的用法 |

### 5.4 参数详解

| 参数 | 含义 | 调整后的作用 |
|---|---|---|
| `asset` | 参考模板资产，必填。 | 模板应只包含要判断的特征。模板混入零件背景会降低区分度；模板太小可能匹配到其他相似结构。 |
| `roiX/roiY/roiW/roiH` | 搜索 ROI 百分比矩形。 | 单件判断时把 ROI 收紧到该零件，可避免把相邻零件的相同特征算进来；ROI 太小会漏掉偏移的零件。 |
| `minScore` | 最小匹配分数 0.1~1。 | 调高更严格，缺特征更容易判 NG，但轻微反光/遮挡可能误判 NG；调低更容易判有，但可能把相似结构当成特征。 |
| `expectedCount` | 期望命中个数，最小 1。 | 决定“齐全”的标准。`present = count >= expectedCount`，是大于等于；如果只关心“至少有一个”，设为 1。 |
| `angleMin/angleMax` | 角度搜索范围。 | 零件可能旋转时覆盖其角度；范围越宽越慢。固定姿态可设为 0/0 提速。 |
| `angleStep` | 角度搜索步长。 | 调小更精确但更慢；调大更快，旋转目标可能漏检。 |
| `scaleMin/scaleMax/scaleSteps` | 尺度范围和档数。 | 零件尺寸/拍摄距离变化时覆盖相应范围；档数越多越慢。固定尺寸设 1/1/1。 |
| `draw` | 绘制匹配框、状态条。 | 关闭后仍输出 present/count。 |
| `drawPoints` | 绘制匹配到的特征点。 | 开启便于确认模板到底匹配在哪个位置；关闭结果更干净。 |
| `pointRadius` | 特征点半径 px。 | 只影响显示，调大可看清小特征，但可能遮挡目标。 |

### 5.5 输出字段

- `present`、`hit`、`ok`：三者同步，表示特征是否齐全
- `count`、`expectedCount`、`missingCount`、`presentRatio`、`bestScore`
- `judgeValue`、`judgeField`、`judgeOp`、`judgeLow`、`judgeReason`
- `items[]`：内部轮廓匹配结果，包含 `points`（特征点坐标）
- `error`：模板缺失或匹配失败时返回

### 5.6 调参建议

1. 单件有无优先用“单件 ROI + expectedCount=1”，比全图多目标判断更稳。
2. 先看 `drawPoints` 是否落在真实特征上，再调 `minScore`；不要用分数替代模板质量。
3. 缺件误判为有：提高 `minScore`、缩小 ROI、检查模板是否包含背景特征。
4. 有件误判为缺：降低 `minScore`、检查角度/尺度范围、确认 ROI 覆盖零件偏移范围。
5. 多件计数时 `expectedCount` 设为实际件数；如果只想判断“至少一件”，设为 1。

---

## 6. 斑点计数 `blob_count`

### 6.1 功能定位

在 ROI 内提取斑点（连通域），按面积、周长、圆形度和颜色筛选后计数。支持三种模式：

- `gray`：灰度阈值/Otsu/自适应/双阈值，适合黑白点、孔洞、污点；
- `single`：按 HSV 预设或自定义范围提取一种颜色斑点；
- `multi`：ROI 边框估计背景 → Lab 距离分割 → 逐斑点 HSV 分类，可同时统计多种颜色（包括黑/白）。

### 6.2 处理流程

```text
输入图 + ROI
  ├─ gray 模式：灰度化 → Otsu/adaptive/fixed/dual 阈值 → 可选反相
  ├─ single 模式：BGR→HSV → 预设/自定义 HSV 范围 → 可选反相
  └─ multi 模式：BGR→Lab → ROI 边框估计背景 → Lab 距离分割
                  → 轮廓 → 平均 HSV 分类 → 置信度过滤
  → 开运算去噪
  → 扣除屏蔽区
  → 连通域/轮廓分析
  → 面积、周长、圆形度筛选
  → 颜色过滤（multi）/颜色统计
  → 汇总 count/totalArea/meanArea/colorCounts
  → 绘制轮廓、序号、颜色标签
  → 可选内置判定
```

### 6.3 内置示例

| 示例 | 场景 | 关键配置 | 结果 |
|---|---|---|---|
| 斑点计数 | 白底 12 个黑点 + 1 个 3px 噪点 | `method=otsu`、`invert=true`、面积 100~2000、圆形度 >0.7 | count=12、OK（噪点被过滤） |
| 斑点计数·彩色 | 灰底 12 个红/绿/蓝/黄/黑/白圆斑 + 噪点 | `colorMode=multi`、`colorFilter=all`、`bgTolerance=25`、`minConfidence=0.4` | count=12，每种颜色 2 个 |
| 斑点计数·黑白 | 同上 | `colorFilter=black,white` | count=4 |
| 斑点计数·黑斑 / 白斑 | 同上 | `colorMode=single`、`colorPreset=black/white` | 各 count=2 |

### 6.4 参数详解

#### ROI 与颜色模式

| 参数 | 含义 | 调整后的作用 |
|---|---|---|
| `rois` / `roiX/roiY/roiW/roiH` | ROI、多 ROI、屏蔽区。 | 只统计 ROI 内斑点；屏蔽区从掩膜和统计中排除。多 ROI 时 `count` 为汇总，逐 ROI 在 `rois[]`。 |
| `colorMode` | `gray` / `single` / `multi`。 | 灰度阈值找斑点用 `gray`；只找一种颜色用 `single`；同时统计多种颜色用 `multi`。切换模式后其他颜色参数是否生效不同。 |
| `colorPreset` | `custom/red/orange/yellow/green/cyan/blue/purple/black/white`。 | 非 `custom` 时用预设 HSV 覆盖手动 HSV 范围，减少调参；`custom` 时才使用 `hMin...vMax`。 |
| `colorFilter` | 多色模式颜色过滤，`all` 或逗号分隔的 `red,black,white` 等。 | `all` 统计所有已识别颜色；指定列表只保留这些颜色，其他颜色不计入 count/面积。 |
| `bgTolerance` | 多色模式背景 Lab 距离阈值，1~255。 | 调小只保留与背景差异很大的斑点，可能漏掉浅色；调大纳入更多前景，可能把背景纹理当斑点。 |
| `minConfidence` | 多色模式颜色分类置信度下限，0~1。 | 调高会把不确定颜色归为 unknown 并跳过，减少误分类；调低能统计更多边缘色，但颜色统计更容易出错。 |

#### 灰度模式

| 参数 | 含义 | 调整后的作用 |
|---|---|---|
| `method` | 灰度阈值方式：`otsu` / `adaptive` / `fixed` / `dual`。 | `otsu` 自动找全局阈值，适合背景/目标对比明显；`adaptive` 适合光照不均；`fixed` 用固定 `low`；`dual` 用 `low~high` 区间。 |
| `low` | 固定阈值（fixed）或双阈值下限（dual）。 | fixed 下调保留更多亮斑；dual 下调会扩大灰度区间。otsu/adaptive 不使用。 |
| `high` | 双阈值上限（dual）。 | 只在 `dual` 生效；与 `low` 组成闭区间，区间外不统计。 |
| `invert` | 反相（gray/single）。 | 开启后统计暗斑/暗色；关闭统计亮斑。白色背景上的黑点通常需要开启。 |
| `openSize` | 开运算核，0=关闭，内部取奇数。 | 去噪点/毛刺；调大会腐蚀小斑点，导致面积或数量偏小。 |

#### HSV 单色模式

| 参数 | 含义 | 调整后的作用 |
|---|---|---|
| `hMin` / `hMax` | 色相范围 0~180；`hMin>hMax` 表示跨 0°。 | 选择颜色。范围过窄会漏掉颜色渐变；过宽会混入相近颜色。 |
| `sMin` / `sMax` | 饱和度范围 0~255。 | 提高 `sMin` 排除灰白背景；白色斑点需要低 `sMax`。 |
| `vMin` / `vMax` | 明度范围 0~255。 | 提高 `vMin` 排除暗背景；黑色斑点需要低 `vMax`。 |

#### 形状筛选、输出与判定

| 参数 | 含义 | 调整后的作用 |
|---|---|---|
| `minArea` / `maxArea` | 斑点面积筛选，`maxArea=0` 不限。 | 过滤噪点/超大区域。调高 `minArea` 会漏掉小斑点；调低 `maxArea` 会排除大面积色块。 |
| `minPerimeter` / `maxPerimeter` | 周长筛选，0=不限。 | 过滤细长/毛刺/断裂区域；设置过高会漏掉真实边缘不完整的目标。 |
| `minCircularity` / `maxCircularity` | 圆形度筛选 0~1（1=圆）。 | 调高 `minCircularity` 只保留接近圆的斑点；调低 `maxCircularity` 可排除圆斑、保留不规则斑点。 |
| `maxCount` | 最多标注/绘制多少个斑点。 | **只影响绘制标注数量，不影响 `count` 统计**；斑点很多时用它避免画面过密。 |
| `judgeEnable` | 启用内置判定。 | 开启后输出 OK/NG；关闭时 `ok=true`，`hit=count>0`。 |
| `judgeField` | `count` / `totalArea` / `meanArea` / `colorCount`。 | 按数量、总面积、平均面积或指定颜色数量判定。 |
| `judgeColor` | `colorCount` 判定使用的颜色。 | 只有 `judgeField=colorCount` 时生效，例如只看红色斑点数量。 |
| `judgeOp` | `ge/le/gt/lt/between/outside/eq`。 | 计数通常用 `eq`（精确数量）或 `ge`（至少几个）；面积通常用 `between`。 |
| `judgeLow/judgeHigh` | 判定下限/上限；`eq` 用 `judgeLow` 作为期望值。 | 与 `judgeOp` 配合。 |
| `draw` | 绘制斑点轮廓、序号、颜色标签、判定状态。 | 关闭后仍输出 stats。 |

### 6.5 输出字段

- `count`、`components`、`totalArea`、`meanArea`
- `colorMode`、`colorPreset`、`colorFilter`、`bgTolerance`、`unknownCount`
- `colorCounts`（single/multi）：按颜色码统计的数量
- `items[]`：`area`、`perimeter`、`circularity`、`cx/cy`、`x/y/w/h`、`roi`、`colorCode`、`color`（最多保留 500 条，`maxCount` 只限制绘制标注数）
- `rois[]`：逐 ROI 的 count/components/totalArea/meanArea/colorCounts
- 判定字段：`ok`、`hit`、`judgeValue`、`judgeField`、`judgeColor`、`judgeOp`、`judgeLow`、`judgeHigh`、`judgeReason`

### 6.6 调参建议

1. 灰度斑点先确认 `method`：背景干净用 `otsu`，光照不均用 `adaptive`，需要固定灰度区间用 `dual`。
2. 白底黑点记得开 `invert`；黑底白点不反相。
3. 用 `minArea/openSize` 去掉噪点，用 `maxPerimeter/minCircularity` 去掉细长干扰。
4. 彩色斑点：先用 `single` 调好一种颜色，再切 `multi`；`multi` 的 `bgTolerance` 从 20~30 起调，`minConfidence` 保持 0.4 左右。
5. 多色统计时检查 `colorCounts` 和 `unknownCount`；unknown 很多说明 `minConfidence` 过高或颜色范围不清。
6. 判定数量用 `judgeField=count + judgeOp=eq`；只看某种颜色用 `judgeField=colorCount + judgeColor=...`。

---

## 7. 灰度比对 `gray_compare`

### 7.1 功能定位

将当前图与标准参考图在 ROI 内做灰度/结构比对，输出 SSIM、直方图相关性、平均差、差异像素占比等指标，并可显示差异区域/差异点。适合：

- 标准件 vs 当前件的外观一致性；
- 污渍、缺料、压伤、印刷差异；
- 需要 SSIM/差异占比 OK/NG 的工位。

它要求当前图与参考图 **内容对齐**；如果产品会移动/旋转，先接 `pose_align` 或匹配节点摆正，再做比对。

### 7.2 处理流程

```text
参考图资产 → 灰度化（尺寸不同时缩放到当前图尺寸）
当前图 → 灰度化
  → 按 ROI 裁图（可多个 ROI/屏蔽区）
  → 计算逐像素差：
       abs:    |当前 - 参考| > diffThreshold
       signed: 当前 - 参考 < diffLow（过暗）或 > diffHigh（过亮）
  → 差异掩膜开运算（diffOpenSize）
  → 连通域过滤（minDiffArea）
  → 统计差异像素/差异区域
  → 计算 mean/std/refMean/refStd/meanDiff/meanAbsDiff/histCorr/ssim/diffRatio
  → 多 ROI 按有效面积加权汇总
  → 内置判定
  → 绘制差异区域（橙色轮廓）、差异点（红/蓝）和指标
```

### 7.3 内置示例

| 示例 | 场景 | 关键配置 | 结果 |
|---|---|---|---|
| 灰度比对 | 标准件灰度 128，当前件有暗污 | 全图 ROI；`diffMode=abs`；`diffThreshold=10`；`minDiffArea=4`；判定 `ssim >= 0.90` | `ssim≈0.9516`、OK；暗污区域/差异点可见 |
| 灰度比对·ROI | 用 ROI 框住暗污区域 | `diffMode=signed`；`diffLow=-10`、`diffHigh=10`；判定 `diffRatio <= 0.05` | 差异占比超过 5% → NG；过暗差异点显示为蓝色 |

### 7.4 参数详解

| 参数 | 含义 | 调整后的作用 |
|---|---|---|
| `reference` | 参考图资产 id（标准件），必填。 | 换参考图就是换比对基准。参考图应与当前图光照、视角、内容对齐；尺寸不同会自动缩放，但内容错位不会自动修正。 |
| `rois` / `roiX/roiY/roiW/roiH` | 比对 ROI、多 ROI、屏蔽区。 | 只比对关注区域。屏蔽区用于排除夹具、日期码、反光等非缺陷区域；屏蔽区也从指标分母中扣除。 |
| `diffMode` | `abs` 绝对差 / `signed` 有符号差。 | `abs` 只关心“是否有差异”，适合通用外观比对；`signed` 区分“比标准暗/亮”，适合污渍、压伤、缺料方向判断。 |
| `diffThreshold` | abs 模式的像素差阈值 0~255。 | 调低更敏感，能发现细微差异但噪点更多；调高只保留明显差异。 |
| `diffLow` | signed 模式的过暗阈值（当前-参考 < diffLow 判为过暗）。 | 调低（更负）只抓更明显的暗差异；调高（接近 0）更敏感。 |
| `diffHigh` | signed 模式的过亮阈值（当前-参考 > diffHigh 判为过亮）。 | 调低（接近 0）更敏感；调高只抓明显亮差异。 |
| `minDiffArea` | 差异连通域最小面积 px，0=不限。 | 调大可去掉孤立噪点/小差异，但会漏掉小缺陷；调小更敏感。 |
| `diffOpenSize` | 差异掩膜开运算核，0=关闭，内部取奇数。 | 去孤立噪点；调大会抹掉细小差异，导致 diffPixels/diffRegions 偏小。 |
| `showDiff` | 显示差异区域和差异点。 | 只影响显示。关闭后仍计算指标。 |
| `drawDiffPoints` | 绘制差异点。 | 只影响显示；点太多时用 `maxDiffPoints` 限制。 |
| `maxDiffPoints` | 最多绘制的差异点数，超出按步长抽样。 | 只影响显示，不影响 `diffPixels` 统计。调大可看到更多点，但画面更密。 |
| `judgeEnable` | 启用内置判定。 | 开启后输出 OK/NG；关闭交给下游 `condition`。 |
| `judgeField` | `ssim` / `diffRatio` / `meanAbsDiff` / `histCorr` / `meanDiff`。 | `ssim/histCorr` 越大越相似；`diffRatio/meanAbsDiff` 越小越好；`meanDiff` 是有符号平均差，可判断整体偏亮/偏暗。 |
| `judgeOp` | `ge/le/gt/lt/between/outside/eq`。 | 相似度类用 `ge`；差异类用 `le`；整体亮度偏差可用 `between/outside`。 |
| `judgeLow/judgeHigh` | 判定下限/上限。 | 与 `judgeOp` 配合。注意 `diffRatio` 是 0~1 的小数，5% 要写 0.05。 |
| `draw` | 绘制 ROI、差异区域/点、指标文字。 | 关闭后仍输出数据。 |

### 7.5 输出字段

- 灰度统计：`mean`、`std`、`refMean`、`refStd`
- 差异指标：`meanDiff`（当前-参考，正=偏亮）、`meanAbsDiff`、`histCorr`、`ssim`、`diffRatio`（0~1）、`diffPixels`、`diffRegions`
- 配置回显：`diffMode`、`diffThreshold`、`diffLow`、`diffHigh`、`minDiffArea`、`diffOpenSize`、`reference`、`roiCount`、`maskCount`
- 明细：`rois[]`（每个 ROI 的 mean/refMean/meanDiff/histCorr/ssim/diffPixels/diffRegions/diffRatio）
- 判定字段：`ok`、`hit`、`judgeValue`、`judgeField`、`judgeOp`、`judgeLow`、`judgeHigh`、`judgeReason`

### 7.6 调参建议

1. 先保证参考图和当前图对齐；未对齐时任何阈值都会产生大量差异。
2. 全图比对先用 `ssim`，把阈值设到能区分良品/不良品；需要定位缺陷时再看差异区域和 ROI。
3. 污渍/压伤方向明确时用 `signed`，并分别调 `diffLow/diffHigh`；只关心有无差异时用 `abs`。
4. 用 `minDiffArea/diffOpenSize` 去噪，但不要调到把真实小缺陷也过滤掉。
5. 用 ROI 屏蔽非关注区域；多 ROI 时看逐 ROI 指标，避免一个大 ROI 稀释小缺陷。
6. `diffRatio` 判定用 `le`，`ssim/histCorr` 用 `ge`；方向不要设置反。

---

## 8. 颜色有无 `color_presence`

### 8.1 功能定位

在 ROI 内按 HSV 范围提取颜色，计算颜色像素占有效区域的比例，按 `ratioMin` 判断“有/无”。适合：

- 端盖、卡扣、线束颜色是否到位；
- 指定颜色是否存在；
- 多 ROI 同时确认每个区域都有目标颜色。

它是“占比判定”型工具，不是面积测量工具；需要精确面积请用 `color_area`。

### 8.2 处理流程

```text
输入图 → BGR 转 HSV
  → 按 ROI 裁图（可多个 ROI/屏蔽区）
  → HSV 范围二值化（H 下限>上限时跨 0°）
  → 开运算去噪
  → 扣除屏蔽区
  → 统计颜色像素面积 areaPx
  → 有效面积 = ROI 面积 - 屏蔽区面积
  → ratio = areaPx / 有效面积 × 100%
  → 每个 ROI: present = ratio >= ratioMin
  → 所有 ROI 都 present 才输出 present=true
  → 绘制 ROI 和 PRESENT/ABSENT、占比
```

### 8.3 内置示例

| 示例 | 场景 | 关键配置 | 结果 |
|---|---|---|---|
| 颜色有无·绿盖 | 灰底绿色端盖 | ROI 框住端盖；绿色 HSV；`ratioMin=3%` | 绿色占比约 6.88%，present=true、OK |
| 颜色有无·红/绿/蓝/黄/黑/白 | 灰底六色圆斑 | 每个示例对应颜色 ROI + HSV | 各颜色占比约 43.6%，present=true、OK |
| 颜色有无·缺蓝 | 蓝色位置被替换 | 蓝色 ROI + 蓝色 HSV | 占比 0%，present=false、NG |

### 8.4 参数详解

| 参数 | 含义 | 调整后的作用 |
|---|---|---|
| `rois` / `roiX/roiY/roiW/roiH` | ROI、多 ROI、屏蔽区。 | ROI 应框住可能出现目标颜色的区域，但不要包含大面积同色背景。多 ROI 时要求每个 ROI 都满足占比；屏蔽区从分母中扣除。 |
| `hMin` / `hMax` | 色相范围 0~180；`hMin>hMax` 跨 0°。 | 选择颜色。红色跨 0° 时保持下限大于上限；范围越宽越容易把相近颜色算进来。 |
| `sMin` / `sMax` | 饱和度范围 0~255。 | 提高 `sMin` 排除灰白背景；白色目标用低 `sMax`。 |
| `vMin` / `vMax` | 明度范围 0~255。 | 提高 `vMin` 排除暗背景；黑色目标用低 `vMax`。 |
| `ratioMin` | 最小颜色占比 %，0~100。 | 调低更容易判“有”，但可能把少量杂色当成目标；调高更严格，目标只露出很小面积时可能误判“无”。 |
| `openSize` | 开运算核，0=关闭，内部取奇数。 | 去小噪点/杂色；调大会腐蚀小色块，降低占比，可能导致误判无。 |
| `draw` | 绘制 ROI、PRESENT/ABSENT 和占比文字。 | 关闭后仍输出 present/ratio。 |

### 8.5 输出字段

- `present`、`hit`、`ok`：三者同步；多 ROI 时要求所有 ROI 都 present
- `ratio`（百分比）、`areaPx`、`ratioMin`
- `roiCount`、`maskCount`、`rois[]`（每个 ROI 的 present/ratio/areaPx/roiPx）
- `judgeValue`、`judgeField`、`judgeOp`、`judgeLow`、`judgeReason`：颜色有无没有单独的 `judgeEnable`，始终按 `ratioMin` 判定，`judgeField=ratio`、`judgeOp=ge`
- `hsv`：当前 HSV 范围回显

### 8.6 调参建议

1. 先用绘制结果确认 ROI 内没有大面积同色背景；背景占比会严重稀释目标颜色比例。
2. 从 `ratioMin=3%` 左右开始，观察良品/不良品的实际占比分布，再定阈值。
3. 反光/阴影导致颜色断裂时，适当降低 `sMin` 或 `vMin`，再配合 `openSize=3`。
4. 黑/白目标不要只调 H：黑色用低 V，白色用低 S + 高 V。
5. 多 ROI 时逐个看 `rois[].ratio`，不要把“所有 ROI 都通过”误解为“平均占比通过”。

---

## 9. 组合流程与调参速查

### 9.1 典型节点链

| 目标 | 推荐链路 |
|---|---|
| 定位/抓取 | 数据源 → `contour_match` →（可选 `pose_align`）→ `calib_transform` → `robot_output` |
| 面积检测 | 数据源 → `gray_area` / `color_area` → `condition` |
| 宽度检测 | 数据源 → `width_measure` → `condition` |
| 特征有无 | 数据源 → `feature_presence` → `condition`（`field=present`） |
| 斑点计数 | 数据源 → `blob_count` → `condition`（`field=count` 或 `colorCount`） |
| 外观比对 | 数据源 →（可选 `pose_align`）→ `gray_compare` → `condition` |
| 颜色有无 | 数据源 → `color_presence` → `condition`（`field=present`） |

### 9.2 常见问题

| 现象 | 优先检查 |
|---|---|
| 轮廓匹配分数高但目标错 | 模板是否包含背景；`polarity`、`minChain`、`contrast`；ROI 是否含相似结构 |
| 轮廓匹配漏目标 | 角度/尺度/横切范围；`minScore` 是否过高；`extendThreshold` 是否覆盖边缘截断；模板是否与目标尺寸差异过大 |
| 灰度面积偏大/偏小 | `grayMin/grayMax`；`openSize`；`minArea/maxArea`；`mmPerPixel` |
| 颜色面积统计到背景 | `sMin/vMin` 太低；H 范围过宽；ROI 含同色背景 |
| 宽度测量找不到边缘对 | `polarity` 方向；`edgeThreshold/minEdgeScore`；卡尺端点是否穿过完整宽度 |
| 特征有无明明有却 NG | `expectedCount` 是否大于实际件数；`minScore` 是否过高；角度/尺度范围是否覆盖 |
| 斑点计数多/少 | 阈值方式；`invert`；`minArea/openSize`；`minCircularity`；多色模式的 `bgTolerance/minConfidence` |
| 灰度比对大面积差异 | 参考图与当前图是否对齐；光照是否变化；ROI 内是否有移动部件 |
| 颜色有无误判 | ROI 是否含同色背景；`ratioMin` 是否过低；`openSize` 是否过度腐蚀 |

### 9.3 调参通用顺序

1. **先保证输入和 ROI 正确**：目标在 ROI 内、背景干扰最少。
2. **先让算法看到目标**：降低阈值/放宽角度尺度，确认能出结果。
3. **再用几何/形状/颜色条件排除干扰**：面积、周长、圆形度、极性、掩膜、颜色过滤。
4. **最后收紧判定**：提高分数/降低公差/设置 `judgeLow/judgeHigh`，用良品和不良品各验证一批。
5. **每次只改一个参数**，并同时观察 `stats` 中的测量值、`items[]` 和绘制结果。
