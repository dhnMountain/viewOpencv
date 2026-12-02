# OpenCV 5.0 算子 API 参考手册

> 面向 **Vision Node**（节点式 OpenCV 视觉应用）
> OpenCV 5.0.0 · 后端 C++17 · 前端 Vue 3 + Vue Flow
> 文档版本：2026-12-02（v0.6）

---

## 一、文档覆盖范围

本手册分两部分：

1. **正文**：项目已封装的 **143 个算子**，逐个说明作用、对应的 OpenCV API、参数、输出与耗时。这些是实际可拖入画布使用的节点。
2. **附录**：OpenCV 5.0 全部导出 API 的模块清单与封装状态，未封装的逐条给出原因。

| 项 | 数量 |
|---|---|
| 已封装算子 | 84 |
| 分类 | 15 |
| 对应 OpenCV 函数 | 约 95 个 |
| OpenCV 5.0 导出 API 总量 | 约 380 个 |
| 其中可单帧化的候选 | 约 175 个 |
| 覆盖度（可单帧化） | 48% |
| 覆盖度（无依赖高价值） | 约 90% |

---

## 二、统一调用方式

### 2.1 节点即算子

一个节点 = 一个算子实例。算子链通过 HTTP 下发，后端编译成单链逐帧执行：

```http
PUT /api/pipeline
Content-Type: application/json

{
  "nodes": [
    { "id": "n1", "op": "gaussian", "params": { "ksize": 5, "sigma": 1.2 } },
    { "id": "n2", "op": "canny",    "params": { "low": 100, "high": 200 } }
  ],
  "edges": [
    { "source": "n1", "target": "n2" }
  ]
}
```

热更新单个节点参数：

```http
PATCH /api/pipeline/params
{ "nodeId": "n1", "params": { "sigma": 2.5 } }
```

查询全部算子定义（前端算子库的数据源）：

```http
GET /api/operators
```

### 2.2 参数类型

| 类型 | 前端控件 | 说明 |
|---|---|---|
| `int` | 滑块 / 数字框 | 整型，带 `min` / `max` / `step` |
| `float` | 滑块 | 浮点，带 `min` / `max` / `step` |
| `bool` | 开关 | 布尔 |
| `enum` | 下拉 | 字符串枚举，`options` 给出候选值 |
| `string` | 输入框 | 自由文本（如标注文字） |
| `asset` | 模板选择器 | 模板资产 id（仅模板匹配使用） |

标记 `primary` 的参数会额外显示在节点卡片上，其余只在右侧参数面板出现。

### 2.3 通道与尺寸约定

| 类别 | 行为 |
|---|---|
| 输入 | 单通道（8UC1）或三通道（8UC3，BGR 顺序） |
| 滤波 / 形态学 / 增强 | 保持输入通道数 |
| 边缘 / 阈值 / 特征检测 | 内部转灰度，输出单通道或带标注的 BGR |
| 几何变换 | 可能改变尺寸（缩放、裁剪、金字塔、转置） |
| 检测类 | 输出 BGR 并在原图上绘制标注 |

多数算子在内部做通道自适应：三通道进来先转灰度，灰度进来直接算；需要绘制时再转回 BGR。

### 2.4 状态型算子

以下算子在工作流编译后**常驻状态**，按帧顺序执行才有意义：

`帧差`、`背景建模 MOG2`、`背景建模 KNN`、`稠密光流`、`LK 稀疏光流`、`CamShift 跟踪`、`均值漂移跟踪`、`运动平均`

单张图片上只会得到首帧结果（例如帧差输出全黑）。参数变化时，背景模型和跟踪直方图会自动重建。

### 2.5 耗时基准

本文所有耗时数据来自：**1877×1030 三通道截图、Release 构建、单帧热态**（标注"首"的为首次调用，含对象构建开销）。不同分辨率请按像素数近似线性换算。

---

## 三、算子详解

### 3.1 色彩（7 个）

#### 灰度化 `gray`

把三通道图像转成单通道灰度（加权 0.299R + 0.587G + 0.114B）。已是灰度则原样通过。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::cvtColor(src, dst, cv::COLOR_BGR2GRAY)` |
| 参数 | 无 |
| 输出 | 单通道 8U，尺寸不变 |
| 耗时 | 1.1 ms |

链路起点，为边缘、阈值、特征类算子准备输入。

---

#### 反色 `invert`

按位取反，得到负片效果。常用于增强暗背景下的亮目标对比度。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::bitwise_not(src, dst)` |
| 参数 | 无 |
| 输出 | 与输入同通道、同尺寸 |
| 耗时 | 0.8 ms |

---

#### 色彩空间转换 `cvt_color`

把 BGR 转换到 HSV / Lab / YCrCb / 灰度。HSV 适合按颜色分割，Lab 接近人眼感知，YCrCb 常用于肤色检测。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::cvtColor` |
| 输出 | HSV/Lab/YCrCb 为三通道，gray 为单通道 |
| 耗时 | 2.5 ms |

| 参数 | 说明 | 取值 | 默认 |
|---|---|---|---|
| `space` | 目标空间 | `hsv` / `lab` / `ycrcb` / `gray` | `hsv` |

> 单通道输入会先转 BGR 再转换，避免 cvtColor 报通道数错误。

---

#### 通道提取 `channel`

转换到指定色彩空间后取出其中一个通道，用于单独分析色相、饱和度或某个颜色分量。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::cvtColor` + `cv::extractChannel` |
| 输出 | 单通道 8U |
| 耗时 | 1.6 ms |

| 参数 | 说明 | 取值 | 默认 |
|---|---|---|---|
| `space` | 源空间 | `bgr` / `hsv` / `lab` | `hsv` |
| `idx` | 取第几个通道（1 起） | `1` / `2` / `3` | `1` |

> HSV 的 H 通道范围是 0–179，显示会比预期暗，这是原始值而非错误。

---

#### 伪彩色 `colormap`

把单通道灰度映射成伪彩色，用于热力图、深度图、边缘强度可视化。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::applyColorMap` |
| 输出 | 三通道 8U |
| 耗时 | 2 ms（首 110 ms，含 LUT 构建） |

| 参数 | 说明 | 取值 | 默认 |
|---|---|---|---|
| `map` | 配色方案 | `jet` / `turbo` / `viridis` / `inferno` / `magma` / `plasma` / `rainbow` / `ocean` / `hot` / `deepgreen` | `jet` |

> 彩色输入会先转灰度。`turbo` 与 `viridis` 的可读性优于经典 `jet`。

---

#### 去色增强 `decolor`

在保持对比度的前提下求灰度，比普通灰度更能区分颜色明度接近的区域（例如红绿对比的图案）。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::decolor(src, grayscale, color_boost)` |
| 参数 | 无 |
| 输出 | 单通道 8U |
| 耗时 | 6 ms |

---

#### 通道交换 `channel_swap`

重排 BGR 三个通道，用于纠正通道顺序错误或做通道实验。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::mixChannels` |
| 输出 | 三通道 8U |
| 耗时 | 1.2 ms |

| 参数 | 说明 | 取值 | 默认 |
|---|---|---|---|
| `order` | 目标排列 | `rgb` / `bgr` / `brg` / `gbr` | `rgb` |

> `rgb` 会把 B 与 R 对调，可用来还原被误当 BGR 处理的 RGB 图像。单通道输入原样返回。

---

### 3.2 增强（13 个）

#### 伽马校正 `gamma`

幂律变换 `out = (in/255)^γ × 255`，γ<1 提亮暗部，γ>1 压暗亮部。比线性亮度调整更符合人眼响应。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::LUT`（内部构造 256 项查找表） |
| 输出 | 与输入同通道、同尺寸 |
| 耗时 | 1.5 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `gamma` | 伽马值 | 0.1 – 5.0 | 1.0 |

---

#### 直方图均衡 `equalize`

拉伸灰度分布提升整体对比度。彩色图只处理亮度通道（YCrCb 的 Y），保持色调不变。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::equalizeHist` / `cv::createCLAHE` |
| 输出 | 与输入同通道 |
| 耗时 | 3–8 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `mode` | `clahe` 局部自适应 / `global` 全局均衡 | — | `clahe` |
| `clip` | CLAHE 对比度限幅，越大越强 | 1.0 – 10.0 | 2.0 |
| `tile` | CLAHE 网格数 | 2 – 16 | 8 |

> 全局均衡容易放大噪声，局部（CLAHE）通常更稳。

---

#### 亮度对比度 `brightness`

线性变换 `out = in × alpha + beta`，`alpha` 控制对比度，`beta` 控制亮度。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::Mat::convertTo(dst, -1, alpha, beta)` |
| 输出 | 与输入同通道，自动饱和截断 |
| 耗时 | 1.2 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `alpha` | 对比度倍数 | 0.2 – 3.0 | 1.0 |
| `beta` | 亮度偏移 | -100 – 100 | 0 |

---

#### 锐化 `sharpen`

非锐化掩模（USM）：`out = in + amount × (in − blur(in))`，强化边缘处的局部对比。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::GaussianBlur` + `cv::addWeighted` |
| 输出 | 与输入同通道 |
| 耗时 | 3 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `amount` | 锐化强度 | 0.0 – 3.0 | 0.8 |
| `ksize` | 模糊半径（自动修正为奇数） | 1 – 15 | 3 |

---

#### 归一化 `normalize`

按整幅图像的最小/最大值线性拉伸到指定区间，用于对比度极低或过曝的图像。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::normalize(src, dst, low, high, cv::NORM_MINMAX)` |
| 输出 | 与输入同类型 |
| 耗时 | 2.5 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `low` | 目标下限 | 0 – 255 | 0 |
| `high` | 目标上限 | 0 – 255 | 255 |

> 多通道输入按整体极值拉伸，可能改变通道间的相对关系。

---

#### 色调映射 `tonemap`

HDR 色调映射，把高动态范围压回 8 位显示区间，保留高光与暗部细节。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::createTonemap` / `createTonemapDrago` / `createTonemapMantiuk` |
| 输出 | 三通道 8U |
| 耗时 | 25–60 ms |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `mode` | 算法 | `reinhard` / `drago` / `mantiuk` | `reinhard` |
| `gamma` | 伽马 | 0.5 – 3.0 | 1.0 |

> 内部会先转 32F、归一化到 0–1 再处理，最后转回 8U。

---

#### 细节增强 `detail_enhance`

基于边缘保持分解的细节强化，适合纹理丰富但偏平的画面。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::detailEnhance` |
| 输出 | 三通道 8U |
| 耗时 | 120–300 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `sigmaS` | 空间尺度，越大细节越粗 | 1 – 200 | 10 |
| `sigmaR` | 色阶容差 | 0.01 – 1.0 | 0.15 |

---

#### 边缘保持 `edge_preserve`

在抹平纹理的同时保住边界，常作为分割前的预处理。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::edgePreservingFilter` |
| 输出 | 三通道 8U |
| 耗时 | 30–80 ms |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `mode` | `recurs` 递归滤波（快）/ `normconv` 常规卷积 | — | `recurs` |
| `sigmaS` | 空间 σ | 1 – 200 | 60 |
| `sigmaR` | 色阶 σ | 0.01 – 1.0 | 0.4 |

---

#### 风格化 `stylization`

把照片渲染成绘画风格（保边平滑 + 色阶量化）。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::stylization` |
| 输出 | 三通道 8U |
| 耗时 | 450–700 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `sigmaS` | 空间 σ | 1 – 200 | 60 |
| `sigmaR` | 色阶 σ | 0.01 – 1.0 | 0.45 |

> 重算子，不适合高帧率流水线。

---

#### 铅笔素描 `pencil_sketch`

生成灰度铅笔素描稿（内部同时算彩色稿，本节点只输出灰度）。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::pencilSketch` |
| 输出 | 单通道 8U |
| 耗时 | 600 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `sigmaS` | 空间 σ | 1 – 200 | 60 |
| `sigmaR` | 色阶 σ | 0.01 – 1.0 | 0.07 |
| `shade` | 明暗系数，越大越黑 | 0.001 – 0.1 | 0.02 |

---

#### 颜色迁移 `color_change`

在掩码区域内按系数改写色相，常用于替换产品颜色。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::colorChange(src, mask, dst, r, g, b)` |
| 输出 | 三通道 8U |
| 耗时 | 20–40 ms |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `mask` | 掩码来源（`otsu` / `bright` / `dark`） | — | `otsu` |
| `r` / `g` / `b` | 三通道缩放系数 | 0.0 – 3.0 | 1.0 |
| `invert` | 反选掩码 | — | false |

> 单链没有外部掩码输入，掩码由阈值自动生成。

---

#### 光照变更 `illumination_change`

消除掩码区域内的局部高光/阴影，让光照更均匀。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::illuminationChange` |
| 输出 | 三通道 8U |
| 耗时 | 20–40 ms |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `mask` | 掩码来源 | `otsu` / `bright` / `dark` | `otsu` |
| `alpha` | 光照强度系数 | 0.0 – 2.0 | 0.2 |
| `beta` | 细节保留系数 | 0.0 – 2.0 | 0.4 |
| `invert` | 反选掩码 | — | false |

---

#### 纹理平滑 `texture_flatten`

抹掉掩码区域内的纹理、保留主色，用于去除织物纹理或噪点。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::textureFlattening` |
| 输出 | 三通道 8U |
| 耗时 | 40–90 ms |

| 参数 | 说明 | 取值范围 | 默认 |
|---|---|---|---|
| `mask` | 掩码来源 | `otsu` / `bright` / `dark` | `otsu` |
| `sigmaS` | 空间 σ | 1 – 200 | 10 |
| `sigmaR` | 色阶 σ | 0.01 – 1.0 | 0.15 |
| `threshold` | 边缘保留阈值 | 0 – 1 | 0.03 |
| `invert` | 反选掩码 | — | false |

---

### 3.3 滤波（8 个）

#### 高斯模糊 `gaussian`

高斯卷积，按距离加权平滑，是最常用的去噪与预处理手段。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::GaussianBlur(src, dst, Size(k,k), sigma)` |
| 输出 | 与输入同通道 |
| 耗时 | 2–5 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `ksize` | 核边长（偶数自动 +1） | 1 – 63 | 5 |
| `sigma` | 标准差，0 表示由核推导 | 0 – 20 | 1.2 |

---

#### 均值模糊 `blur`

邻域平均，速度最快，代价是边缘变糊。适合快速降噪或做背景估计。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::blur` |
| 输出 | 与输入同通道 |
| 耗时 | 1.5 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `ksize` | 核边长 | 1 – 63 | 5 |

---

#### 中值滤波 `median`

取邻域中位数，对椒盐噪声效果显著，且比均值更保边。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::medianBlur` |
| 输出 | 与输入同通道 |
| 耗时 | 3–8 ms（核大时上升快） |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `ksize` | 核边长（必须奇数且 ≥3） | 3 – 31 | 5 |

---

#### 双边滤波 `bilateral`

同时考虑空间距离与颜色差，平滑内部、保住边缘。缺点是慢。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::bilateralFilter` |
| 输出 | 三通道（单通道输入内部转 BGR） |
| 耗时 | 60–95 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `d` | 邻域直径 | 1 – 31 | 9 |
| `sigmaColor` | 颜色相似度 σ | 1 – 150 | 75 |
| `sigmaSpace` | 空间距离 σ | 1 – 150 | 75 |

---

#### 方框滤波 `box`

矩形核求和（归一化后等价于均值模糊）。作为可分离滤波的基元，速度快。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::boxFilter(src, dst, -1, Size(k,k))` |
| 输出 | 与输入同通道 |
| 耗时 | 1.2 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `ksize` | 核边长 | 1 – 63 | 5 |
| `normalize` | 是否归一化（除以核面积）。关闭即纯求和，亮部容易溢出，一般只用于求局部积分 | — | true |

---

#### Gabor 纹理 `gabor`

用特定方向与频率的 Gabor 核做卷积，对条状纹理（布纹、划痕、指纹）响应强烈。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::getGaborKernel` + `cv::filter2D` |
| 输出 | 单通道 8U |
| 耗时 | 15–30 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `ksize` | 核边长 | 3 – 63 | 21 |
| `theta` | 方向角（度） | 0 – 180 | 0 |
| `sigma` | 高斯包络 σ | 1 – 20 | 5 |
| `lambda` | 正弦波长，决定纹理频率 | 2 – 50 | 10 |
| `gamma` | 长宽比 | 0.1 – 2.0 | 0.5 |

> 调 `theta` 可匹配不同走向的纹理；`lambda` 应接近目标纹理的周期（像素数）。

---

#### 非局部去噪 `nlmeans`

非局部均值去噪，在高斯噪声上明显优于邻域滤波，代价是计算量大。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::fastNlMeansDenoising` / `fastNlMeansDenoisingColored` |
| 输出 | 与输入同通道 |
| 耗时 | 180–400 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `h` | 去噪强度，越大越平滑 | 1 – 30 | 3 |
| `template` | 模板窗边长 | 3 – 15（奇数） | 7 |
| `search` | 搜索窗边长 | 5 – 35（奇数） | 21 |

---

#### 均值漂移 `pyrmeanshift`

金字塔均值漂移滤波，把图像压成色块状（保边 + 去纹理），常作为分割前置步骤。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::pyrMeanShiftFiltering` |
| 输出 | 三通道 8U |
| 耗时 | 40–90 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `sp` | 空间半径 | 1 – 50 | 10 |
| `sr` | 色值半径 | 1 – 100 | 30 |

---

### 3.4 边缘（5 个）

#### Canny 边缘 `canny`

双阈值 + 非极大抑制的标准边缘检测，输出单像素宽边缘。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::Canny(gray, dst, low, high, aperture)` |
| 输出 | 单通道 8U 二值图 |
| 耗时 | 4–8 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `low` | 低阈值 | 0 – 500 | 100 |
| `high` | 高阈值 | 0 – 500 | 200 |
| `aperture` | 内部 Sobel 孔径 | 3 / 5 / 7 | 3 |

> 建议高低阈值比 1:2 或 1:3。彩色输入内部先转灰度。

---

#### Sobel 梯度 `sobel`

一阶差分求梯度，可选 X 方向、Y 方向或梯度幅值。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::Sobel` + `cv::convertScaleAbs` |
| 输出 | 单通道 8U |
| 耗时 | 3 ms |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `order` | 方向 | `magnitude` / `x` / `y` | `magnitude` |
| `ksize` | 核边长 | 1 – 31（奇数） | 3 |
| `scale` | 增益 | 0.1 – 5.0 | 1.0 |

---

#### 拉普拉斯 `laplacian`

二阶导数，对孤立点与细线敏感，常用于斑点或缺陷增强。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::Laplacian` + `cv::convertScaleAbs` |
| 输出 | 单通道 8U |
| 耗时 | 3 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `ksize` | 核边长 | 1 – 31（奇数） | 3 |
| `scale` | 增益 | 0.1 – 5.0 | 1.0 |

---

#### Scharr 梯度 `scharr`

3×3 核的一阶梯度，方向精度优于同尺寸 Sobel，适合小尺度边缘。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::Scharr` + `cv::convertScaleAbs` |
| 输出 | 单通道 8U |
| 耗时 | 3 ms |

| 参数 | 说明 | 取值 | 默认 |
|---|---|---|---|
| `order` | 方向 | `magnitude` / `x` / `y` | `magnitude` |

---

#### 线段检测 `lsd`

LSD 线段检测器，亚像素精度输出线段端点，比 Hough 更少误检。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::createLineSegmentDetector` + `detect` |
| 输出 | 三通道 8U（原图 + 线段） |
| 耗时 | 80–150 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `minLength` | 过滤最短长度（像素） | 0 – 200 | 20 |
| `draw` | 是否绘制 | — | true |

---

### 3.5 形态学（4 个）

#### 形态学 `morph`

结构元素驱动的七种基本形态学操作：开、闭、腐蚀、膨胀、形态学梯度、顶帽、黑帽。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::morphologyEx` |
| 输出 | 与输入同通道 |
| 耗时 | 2–15 ms |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `mode` | 操作类型 | `open` / `close` / `erode` / `dilate` / `gradient` / `tophat` / `blackhat` | `open` |
| `ksize` | 结构元素边长 | 1 – 63（奇数） | 5 |
| `shape` | 元素形状 | `rect` / `ellipse` / `cross` | `rect` |
| `iterations` | 迭代次数 | 1 – 10 | 1 |

> 典型组合：先 `open` 去小噪点，再 `close` 补断裂。`tophat` 提取亮小目标，`blackhat` 提取暗小目标。

---

#### 距离变换 `distance`

计算每个前景像素到最近背景像素的距离，输出距离灰度图。用于分离粘连目标、找中心。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::distanceTransform(bin, dst, cv::DIST_L2\|DIST_L1\|DIST_C, 5)` |
| 输出 | 单通道 8U（可归一化显示） |
| 耗时 | 30–72 ms |

| 参数 | 说明 | 取值 | 默认 |
|---|---|---|---|
| `normalize` | 是否把距离归一化到 0–255 显示 | — | true |
| `type` | 距离度量：`l2` 欧氏 / `l1` 曼哈顿 / `c` 棋盘 | — | `l2` |

> 内部先用 Otsu 二值化，所以输入应为灰度图。

---

#### 连通域 `connected`

标记连通区域，按面积过滤后随机上色并画外框，输出每个区域的面积。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::connectedComponentsWithStats` |
| 输出 | 三通道 8U（上色 + 标注） |
| 耗时 | 20–40 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `minArea` | 小于此面积忽略 | 0 – 200000 | 100 |
| `colorize` | 随机上色 | — | true |
| `draw` | 画外框与面积 | — | true |

---

#### 漫水填充 `floodfill`

从种子点出发，把颜色相近的连通区域填成指定颜色（类似油漆桶）。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::floodFill` |
| 输出 | 三通道 8U |
| 耗时 | 5–20 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `x` / `y` | 种子点位置（百分比） | 0 – 100 | 50 / 50 |
| `loDiff` / `upDiff` | 颜色容差上下限 | 0 – 255 | 10 |
| `r` / `g` / `b` | 填充色 | 0 – 255 | 0 / 220 / 120 |

---

### 3.6 阈值（2 个）

#### 二值化 `threshold`

三种阈值模式：固定阈值、Otsu 自动阈值、自适应局部阈值。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::threshold` / `cv::adaptiveThreshold` |
| 输出 | 单通道 8U 二值图 |
| 耗时 | 2–5 ms |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `mode` | `binary` 固定 / `otsu` 自动 / `adaptive` 局部 | — | `binary` |
| `value` | 固定模式下的阈值 | 0 – 255 | 128 |
| `maxval` | 通过阈值后的赋值 | 1 – 255 | 255 |
| `invert` | 反相输出（THRESH_BINARY_INV）。深色目标、白底黑物时打开 | — | false |
| `blockSize` | 自适应窗口边长，必须是奇数，越大越平滑 | 3 – 99 | 31 |
| `adaptC` | 自适应偏移 C，从局部均值里减去，越大前景越少 | −20 – 20 | 5 |

> 光照不均用 `adaptive`；整体双峰分布用 `otsu`。`blockSize` / `adaptC` 只在 `adaptive` 下生效，`value` 只在 `binary` 下生效。

---

#### 颜色范围 `in_range`

在 HSV 空间按色相/饱和度/明度区间提取目标颜色，输出二值掩码或保留原色的抠图。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::inRange` |
| 输出 | `mask` 单通道 / `masked` 三通道 |
| 耗时 | 8 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `hmin` / `hmax` | 色相区间（0–179） | 0 – 179 | 0 / 179 |
| `smin` / `smax` | 饱和度区间 | 0 – 255 | 60 / 255 |
| `vmin` / `vmax` | 明度区间 | 0 – 255 | 60 / 255 |
| `mode` | 输出形式 | `mask` / `masked` | `mask` |

> 红色跨越 0/180 边界时，需拆成两个节点分别取值再合并。

---

### 3.7 分割（2 个）

#### GrabCut 分割 `grabcut`

基于颜色统计与图割的前景分割。给定一个矩形粗框，自动分离前景。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::grabCut(src, mask, rect, bgd, fgd, iter, GC_INIT_WITH_RECT)` |
| 输出 | `cutout` 抠图 / `mask` 二值掩码 |
| 耗时 | 470 ms（内部缩放到 480 边长） |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `x` / `y` | 粗框左上角（百分比） | 0 – 99 | 20 |
| `w` / `h` | 粗框尺寸（百分比） | 1 – 100 | 60 |
| `iterations` | 迭代次数 | 1 – 10 | 3 |
| `maxSide` | 内部处理边长，越小越快 | 120 – 1200 | 480 |
| `output` | 输出形式 | `cutout` / `mask` | `cutout` |

> 全分辨率直接跑需 20 秒以上，内部默认降采样到 480 边长，掩码用最近邻回贴。

---

#### 分水岭 `watershed`

基于距离变换的自动分水岭分割，把粘连目标分开并标出区域边界。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::distanceTransform` + `cv::connectedComponents` + `cv::watershed` |
| 输出 | 三通道 8U（边界标红） |
| 耗时 | 39 ms（首 121 ms） |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `fgRatio` | 确定前景的距离阈值占比，越大区域越小 | 0.1 – 0.9 | 0.5 |
| `draw` | 是否标边界 | — | true |

> 内部流程：Otsu 二值化 → 距离变换 → 取距离峰作种子 → 膨胀出确定背景 → 分水岭。种子由算法自动生成，无需人工标记。

---

### 3.8 形状（3 个）

#### 凸包 `convex_hull`

求每个外轮廓的凸包多边形并绘制，用于判断形状是否凸、估算最大外接范围。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::findContours` + `cv::convexHull` |
| 输出 | 三通道 8U |
| 耗时 | 8.9 ms（首 49 ms） |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `prep` | 预处理 | `otsu` / `canny` | `otsu` |
| `minArea` | 最小轮廓面积 | 0 – 200000 | 100 |
| `maxCount` | 最多绘制个数 | 1 – 200 | 20 |

---

#### 最小外接圆 `min_circle`

求每个轮廓的最小覆盖圆，输出圆心、半径，并标注半径值。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::minEnclosingCircle` |
| 输出 | 三通道 8U |
| 耗时 | 52 ms |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `prep` | 预处理 | `otsu` / `canny` | `otsu` |
| `minArea` | 最小轮廓面积 | 0 – 200000 | 100 |
| `maxCount` | 最多绘制个数 | 1 – 200 | 20 |

---

#### 拟合椭圆 `fit_ellipse`

用最小二乘拟合每个轮廓的椭圆，输出长短轴与角度，适合测量颗粒尺寸与朝向。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::fitEllipse` |
| 输出 | 三通道 8U |
| 耗时 | 38 ms |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `prep` | 预处理 | `otsu` / `canny` | `otsu` |
| `minArea` | 最小轮廓面积 | 0 – 200000 | 200 |
| `maxCount` | 最多绘制个数 | 1 – 200 | 20 |

> 轮廓点数少于 5 个时无法拟合，会自动跳过。

---

### 3.9 几何（10 个）

#### 缩放 `resize`

按百分比或目标宽度等比缩放，支持三种插值。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::resize` |
| 输出 | 与输入同通道，尺寸改变 |
| 耗时 | 3–10 ms |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `mode` | `percent` 按比例 / `width` 指定宽度 / `height` 指定高度 | — | `percent` |
| `percent` | 缩放百分比 | 10 – 400 | 100 |
| `width` | 目标宽度（mode=width 时生效） | 64 – 4096 | 640 |
| `height` | 目标高度（mode=height 时生效） | 64 – 4096 | 480 |
| `interp` | 插值 | `linear` / `nearest` / `cubic` / `area` / `lanczos` | `linear` |

> 缩小优先 `area`（不产生摩尔纹），放大用 `cubic` 或 `lanczos` 更锐利；二值图必须用 `nearest`，否则边缘会糊成灰。

---

#### 旋转 `rotate`

绕图像中心旋转并可选缩放，空出的边角按指定方式填充。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::getRotationMatrix2D` + `cv::warpAffine` |
| 输出 | 与输入同通道，尺寸不变 |
| 耗时 | 5–12 ms |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `angle` | 旋转角度（度，逆时针为正） | -180 – 180 | 0 |
| `scale` | 同时缩放 | 0.1 – 3.0 | 1.0 |
| `border` | 边角填充 | `constant` / `replicate` / `reflect` | `constant` |

---

#### 翻转 `flip`

水平、垂直或双向镜像。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::flip(src, dst, code)` |
| 输出 | 与输入同通道，尺寸不变 |
| 耗时 | 1–2 ms |

| 参数 | 说明 | 取值 | 默认 |
|---|---|---|---|
| `mode` | 方向 | `horizontal` / `vertical` / `both` | `horizontal` |

---

#### 裁剪 `crop`

按百分比裁出矩形区域，用于聚焦 ROI。

| 项 | 值 |
|---|---|
| OpenCV API | `Mat(roi).clone()` |
| 输出 | 与输入同通道，尺寸变小 |
| 耗时 | 1–3 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `x` / `y` | 左上角（百分比） | 0 – 99 | 0 |
| `w` / `h` | 宽高（百分比） | 1 – 100 | 100 |

> 超出边界的部分会自动钳制，不会报错。

---

#### 边框填充 `pad`

在四边补边，用于给形态学或卷积留出边界余量。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::copyMakeBorder` |
| 输出 | 与输入同通道，尺寸变大 |
| 耗时 | 1–3 ms |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `top` / `bottom` / `left` / `right` | 四边像素数 | 0 – 200 | 0 |
| `mode` | 填充方式 | `constant` / `replicate` / `reflect` | `constant` |
| `value` | constant 模式下的灰度值 | 0 – 255 | 0 |

---

#### 透视校正 `perspective`

把内缩四边形的四个角拉伸回整幅画面，用于矫正梯形畸变（斜拍文档、屏幕翻拍）。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::getPerspectiveTransform` + `cv::warpPerspective` |
| 输出 | 与输入同通道，尺寸不变 |
| 耗时 | 8–15 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `top` / `bottom` | 上/下边内缩百分比 | 0 – 45 | 0 |
| `left` / `right` | 左/右边内缩百分比 | 0 – 45 | 0 |

> 例如上边比下边窄（近大远小），给 `top` 一个正值即可拉正。

---

#### 极坐标展开 `polar`

把环形区域展开成矩形，用于检测圆环上的字符、齿轮齿数、轴承缺陷。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::warpPolar` |
| 输出 | 与输入同通道，尺寸不变 |
| 耗时 | 10–20 ms |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `radius` | 展开半径（相对短边的百分比） | 10 – 100 | 50 |
| `mode` | 映射方式 | `linear` / `log` | `linear` |

> 中心固定为图像中心；`log` 模式适合跨数量级的同心环。

---

#### 金字塔采样 `pyramid`

上/下采样，每次尺寸减半或加倍。常用来快速降分辨率再处理。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::pyrDown` / `cv::pyrUp` |
| 输出 | 与输入同通道，尺寸变化 |
| 耗时 | 1–4 ms |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `mode` | `down` 缩小 / `up` 放大 | — | `down` |
| `times` | 重复次数 | 1 – 4 | 1 |

---

#### 转置 / 旋90 `transpose`

转置或 90°/180°/270° 旋转，不插值，速度极快。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::transpose` / `cv::rotate` |
| 输出 | 与输入同通道，宽高互换（180° 时不变） |
| 耗时 | 2–6 ms |

| 参数 | 说明 | 取值 | 默认 |
|---|---|---|---|
| `mode` | 方式 | `transpose` / `rot90` / `rot270` / `rot180` | `rot90` |

---

#### 重映射 `remap`

按预设变形重建像素坐标，提供波纹、漩涡、鱼眼、镜像四种效果。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::remap`（逐像素构建 mapx/mapy） |
| 输出 | 与输入同通道，尺寸不变 |
| 耗时 | 78 ms |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `mode` | 变形模式 | `wave` / `swirl` / `fisheye` / `mirror` | `wave` |
| `amount` | 强度 | 0 – 50 | 10 |
| `period` | 波纹周期（wave 模式） | 10 – 200 | 60 |

> 主要用途是数据增强与畸变模拟；逐像素循环构建映射表，比纯 OpenCV 调用慢。

---

### 3.10 检测（14 个）

#### 轮廓检测 `contour`

Otsu/Canny 预处理后提取外轮廓，按面积过滤并画外框与面积值。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::findContours` + `cv::contourArea` + `cv::boundingRect` |
| 输出 | 三通道 8U |
| 耗时 | 20–200 ms（取决于轮廓数量） |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `prep` | 预处理 | `otsu` / `canny` / `raw` | `otsu` |
| `mode` | 层级 | `external` 仅外轮廓 / `all` 全部 | `external` |
| `minArea` | 最小面积 | 0 – 200000 | 100 |
| `maxCount` | 最多绘制 | 1 – 200 | 20 |
| `draw` | 是否画框 | — | true |

> 纹理复杂（文字、噪点）的图像轮廓数可达上万，耗时随之上冲，建议先做形态学开运算。

---

#### 直线检测 `hough_lines`

Canny + 概率 Hough 变换检测直线段，输出端点。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::HoughLinesP` |
| 输出 | 三通道 8U |
| 耗时 | 30–80 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `threshold` | 累加器阈值，越大越严格 | 1 – 300 | 80 |
| `minLength` | 最短线段 | 10 – 1000 | 50 |
| `maxGap` | 同一直线上允许的最大间断 | 1 – 100 | 10 |
| `draw` | 是否画线 | — | true |

---

#### 圆检测 `hough_circles`

Hough 梯度法检测圆，输出圆心与半径。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::HoughCircles`（内部先中值去噪） |
| 输出 | 三通道 8U |
| 耗时 | 200–600 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `minDist` | 圆心最小间距 | 10 – 500 | 50 |
| `param2` | 累加器阈值，越小越灵敏（误检也多） | 10 – 150 | 30 |
| `param1` | Canny 高阈值 | 50 – 300 | 100 |
| `minRadius` / `maxRadius` | 半径范围，0 表示不限 | 0 – 500 | 0 |

> 重算子。已知半径范围时务必填 `minRadius`/`maxRadius`，能显著减少误检与耗时。

---

#### 二维码 `qrcode`

检测并解码二维码，画出四边形并显示文本内容。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::QRCodeDetector::detectAndDecode` |
| 输出 | 三通道 8U |
| 耗时 | 40–120 ms |

| 参数 | 说明 | 默认 |
|---|---|---|
| `draw` | 是否画框与文字 | true |

> 输出的 `stats.text` 为解码结果（截断到 64 字符）。

---

#### Harris 角点 `harris`

Harris 响应函数检测角点，对旋转稳定。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::cornerHarris` |
| 输出 | 三通道 8U |
| 耗时 | 61 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `blockSize` | 邻域大小 | 2 – 10 | 2 |
| `ksize` | Sobel 孔径 | 3 – 31（奇数） | 3 |
| `k` | Harris 常数 | 0.01 – 0.2 | 0.04 |
| `threshold` | 响应阈值 | 1 – 255 | 120 |
| `maxPoints` | 最多绘制 | 1 – 500 | 100 |

---

#### Shi-Tomasi 角点 `shi_tomasi`

最小特征值准则的角点检测（goodFeaturesToTrack），比 Harris 更稳定，是光流跟踪的标准输入。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::goodFeaturesToTrack` |
| 输出 | 三通道 8U |
| 耗时 | 30–60 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `maxCorners` | 最多角点 | 1 – 500 | 100 |
| `quality` | 质量系数（相对最强点） | 0.001 – 0.5 | 0.01 |
| `minDist` | 角点最小间距 | 1 – 50 | 10 |

---

#### FAST 角点 `fast`

高速角点检测，适合实时场景。速度远快于 Harris，但无方向信息。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::FastFeatureDetector::create` |
| 输出 | 三通道 8U |
| 耗时 | 15–30 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `threshold` | 亮度差阈值 | 1 – 100 | 20 |
| `nonmax` | 非极大抑制 | — | true |

---

#### 斑点检测 `blob`

按面积、圆度等条件检测斑点（SimpleBlobDetector），适合药片、气泡、颗粒计数。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::SimpleBlobDetector::create` |
| 输出 | 三通道 8U |
| 耗时 | 100–300 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `minArea` | 最小面积 | 1 – 50000 | 100 |
| `maxArea` | 最大面积 | 100 – 500000 | 50000 |
| `minCircularity` | 最小圆度，0 表示不过滤 | 0 – 1 | 0 |

---

#### MSER 区域 `mser`

最大稳定极值区域检测，常用于文字区域与色块的候选提取。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::MSER::create` |
| 输出 | 三通道 8U |
| 耗时 | 80–200 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `minArea` | 最小面积 | 10 – 50000 | 60 |
| `maxArea` | 最大面积 | 100 – 500000 | 14400 |
| `delta` | 灰度步长 | 1 – 10 | 5 |

---

#### ORB 特征点 `orb`

ORB 关键点 + 描述子，速度快、有方向不变性，是特征匹配的常用前端。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::ORB::create` + `detectAndCompute` |
| 输出 | 三通道 8U（带方向与尺度） |
| 耗时 | 100–450 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `features` | 特征点上限 | 10 – 5000 | 500 |

> 首帧需构建金字塔与描述子表，之后会快一些。

---

#### SIFT 特征点 `sift`

尺度不变特征变换，匹配鲁棒性优于 ORB，代价是慢。算法内置，不需要模型文件。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::SIFT::create` + `detectAndCompute` |
| 输出 | 三通道 8U |
| 耗时 | 430 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `features` | 特征点上限 | 10 – 5000 | 300 |

---

#### 亚像素角点 `corner_subpix`

在 Shi-Tomasi 角点基础上做亚像素细化，精度可达 0.1 像素，用于标定与精密测量。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::goodFeaturesToTrack` + `cv::cornerSubPix` |
| 输出 | 三通道 8U（画十字） |
| 耗时 | 40–80 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `maxCorners` | 最多角点 | 1 – 500 | 100 |
| `quality` | 质量系数 | 0.001 – 0.5 | 0.01 |
| `win` | 细化窗口 | 3 – 15（奇数） | 5 |
| `iterations` | 迭代次数 | 1 – 50 | 20 |

---

#### 棋盘格角点 `chessboard`

检测棋盘格内角点并按顺序连线，输出的坐标可直接用于相机标定。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::findChessboardCorners` + `cv::cornerSubPix` + `cv::drawChessboardCorners` |
| 输出 | 三通道 8U |
| 耗时 | 30–100 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `cols` / `rows` | 内角点数（不是格子数） | 3 – 20 | 9 / 6 |
| `subpix` | 亚像素细化 | — | true |
| `draw` | 绘制 | — | true |

> 内角点数 = 格子数 − 1。例如 10×7 的棋盘格，填 9 和 6。

---

#### ArUco 标记 `aruco`

检测 ArUco 方形标记并返回 id 与四角坐标，用于位姿估计与增强现实标定。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::aruco::ArucoDetector::detectMarkers` + `drawDetectedMarkers` |
| 输出 | 三通道 8U |
| 耗时 | 20–60 ms |

| 参数 | 说明 | 取值 | 默认 |
|---|---|---|---|
| `dict` | 字典族 | `4x4_50` / `5x5_100` / `6x6_250` / `7x7_1000` | `4x4_50` |
| `draw` | 绘制 | — | true |

> 字典是算法内置的编码表，不是训练模型；打印标记时必须与所选字典一致。

---

### 3.11 视频（8 个）

> 本节所有算子依赖跨帧状态，只在视频源或连续帧序列上有意义。

#### 帧差 `frame_diff`

相邻帧求绝对差，检测运动区域。最轻量的运动检测方法。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::absdiff` |
| 输出 | 单通道 8U |
| 耗时 | 2–4 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `threshold` | 大于 0 时对差值二值化 | 0 – 255 | 0 |

> 首帧输出全黑并记录基准帧。`stats.meanDiff` 给出平均变化强度。

---

#### 背景建模 MOG2 `mog2`

高斯混合背景建模，逐帧学习背景，前景（运动目标）标红。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::createBackgroundSubtractorMOG2` |
| 输出 | 三通道 8U（叠加原图）/ 单通道掩码 |
| 耗时 | 65 ms（随历史帧增长趋于稳定） |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `history` | 背景学习的历史帧数 | 10 – 5000 | 500 |
| `varThreshold` | 方差阈值，越小越敏感 | 1 – 100 | 16 |
| `shadows` | 检测并标记阴影（值为 127，默认不算前景） | — | true |
| `overlay` | 叠加到原图；关掉则输出原始掩码 | — | true |

> 刚启动时全部像素都会被判为前景，需几十帧收敛。

---

#### 背景建模 KNN `knn_bg`

KNN 背景建模，对动态背景（树叶、水面）比 MOG2 更稳。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::createBackgroundSubtractorKNN` |
| 输出 | 三通道 8U / 单通道掩码 |
| 耗时 | 60–120 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `history` | 历史帧数 | 10 – 5000 | 500 |
| `dist2Threshold` | 样本距离平方阈值 | 10 – 1000 | 400 |
| `shadows` | 检测阴影 | — | true |
| `overlay` | 叠加到原图 | — | true |

---

#### 稠密光流 `farneback`

Farneback 稠密光流，计算每个像素的运动向量，用 HSV 编码可视化（色相=方向，亮度=速度）。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::calcOpticalFlowFarneback` + `cv::cartToPolar` |
| 输出 | 三通道 8U 彩色光流图 |
| 耗时 | 80–200 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `pyrScale` | 金字塔相邻层缩放比 | 0.1 – 0.9 | 0.5 |
| `levels` | 金字塔层数 | 1 – 5 | 3 |
| `winsize` | 平均窗口 | 5 – 31（奇数） | 15 |
| `iterations` | 每层迭代次数 | 1 – 10 | 3 |
| `polyN` | 多项式邻域 | 5 – 11 | 5 |

---

#### LK 稀疏光流 `lk_flow`

Lucas-Kanade 稀疏光流：先取角点，再逐点跟踪位移，画出运动轨迹。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::goodFeaturesToTrack` + `cv::calcOpticalFlowPyrLK` |
| 输出 | 三通道 8U（轨迹线 + 端点） |
| 耗时 | 20–60 ms（100 点） |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `maxPoints` | 最大跟踪点数 | 10 – 500 | 100 |
| `quality` | 角点质量系数 | 0.001 – 0.5 | 0.01 |
| `minDist` | 角点最小间距 | 1 – 50 | 10 |
| `winSize` | 光流窗口 | 7 – 31（奇数） | 15 |
| `trails` | 画位移轨迹 | — | true |

> 跟踪点少于 10 个时自动重新检测角点。

---

#### CamShift 跟踪 `camshift`

基于色调直方图反投影的均值漂移跟踪，窗口能自适应目标大小，适合跟踪单色物体。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::calcHist` + `cv::calcBackProject` + `cv::CamShift` |
| 输出 | 三通道 8U（椭圆框） |
| 耗时 | 15–40 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `x` / `y` | 初始窗口左上角（百分比） | 0 – 99 | 35 |
| `w` / `h` | 初始窗口尺寸（百分比） | 5 – 90 | 30 |
| `draw` | 绘制跟踪椭圆 | — | true |

> 首帧按初始窗口采样目标直方图。目标颜色与背景反差越大越稳；改窗口参数会重新采样。

---

#### 均值漂移跟踪 `mean_shift`

与 CamShift 同源，但跟踪窗口尺寸固定。目标大小不变时更稳定。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::meanShift` |
| 输出 | 三通道 8U（矩形框） |
| 耗时 | 10–35 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `x` / `y` | 初始窗口左上角（百分比） | 0 – 99 | 35 |
| `w` / `h` | 窗口尺寸（百分比） | 5 – 90 | 30 |
| `draw` | 绘制跟踪框 | — | true |

---

#### 运动平均 `accumulate`

加权累积多帧，得到运动模糊或长曝光效果，也可用于抑制随机噪声。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::accumulateWeighted` |
| 输出 | 与输入同通道 |
| 耗时 | 2–4 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `alpha` | 新帧权重，越小越"长曝光" | 0.01 – 1.0 | 0.1 |

---

### 3.12 分析（4 个）

#### 直方图 `hist`

统计灰度分布并绘制成曲线图（黑底），用于判断曝光与对比度。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::calcHist` |
| 输出 | 三通道 8U（512×256 绘图） |
| 耗时 | 22 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `bins` | 分箱数 | 16 – 256 | 64 |
| `cumulative` | 累积直方图 | — | false |

> 输出的是绘图而非原图，适合放在链路末端做诊断。`stats.peak` 是最高的箱计数。

---

#### 图像统计 `stats`

不改变图像，只采集统计量：尺寸、通道、均值、标准差、最小/最大值、非零像素数。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::meanStdDev` + `cv::minMaxLoc` + `cv::countNonZero` |
| 输出 | 原图副本 |
| 耗时 | 18 ms |

| 参数 | 说明 |
|---|---|
| 无 | — |

> 结果全部在 `stats` 中，右侧参数面板的"输出统计"区域可见。

---

#### 颜色聚类 `kmeans`

K-means 把图像量化为 K 种主色，用于色板提取与区域粗分割。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::kmeans`（内部降采样后回贴） |
| 输出 | 与输入同通道，尺寸不变 |
| 耗时 | 28 ms |

| 参数 | 说明 | 范围 | 默认 |
|---|---|---|---|
| `k` | 簇数 | 2 – 12 | 5 |
| `attempts` | 重复尝试次数 | 1 – 5 | 2 |
| `maxSide` | 内部处理边长，越大越准也越慢 | 120 – 640 | 320 |

> 全分辨率直接聚类会到秒级，内部默认先缩到 320 再最邻近回贴，边缘会有块状感。

---

#### 频谱 `dft`

傅里叶变换后输出中心化的幅度谱（对数刻度），用于分析纹理周期性与频域滤波前观察。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::dft` + `cv::magnitude` |
| 输出 | 单通道 8U，与原图同尺寸 |
| 耗时 | 198 ms |

| 参数 | 说明 | 默认 |
|---|---|---|
| `logScale` | 对数刻度（否则动态范围过大几乎全黑） | true |

> 内部补零到 DFT 最优尺寸（如 1920×1080）再算，最后缩放回原尺寸。亮点代表强周期纹理。

---

### 3.13 绘制（2 个）

#### 文字标注 `draw_text`

在指定位置写文字，可调字号、颜色、线宽，用于结果标注与水印。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::putText` |
| 输出 | 三通道 8U |
| 耗时 | 38 ms |

| 参数 | 说明 | 取值范围 | 默认 |
|---|---|---|---|
| `text` | 文字内容（不支持中文，Hershey 字体仅 ASCII） | — | `HELLO` |
| `x` / `y` | 基线起点（百分比） | 0 – 100 | 5 / 15 |
| `scale` | 字号 | 0.3 – 5.0 | 1.0 |
| `color` | 颜色 | `green` / `red` / `blue` / `white` / `yellow` / `cyan` / `magenta` / `black` | `green` |
| `thickness` | 线宽 | 1 – 8 | 2 |

---

#### 形状标注 `draw_shape`

画矩形、圆、线、椭圆、箭头，坐标用百分比表示，与分辨率无关。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::rectangle` / `circle` / `line` / `ellipse` / `arrowedLine` |
| 输出 | 三通道 8U |
| 耗时 | 2–5 ms |

| 参数 | 说明 | 取值范围 | 默认 |
|---|---|---|---|
| `shape` | 形状 | `rect` / `circle` / `line` / `ellipse` / `arrow` | `rect` |
| `x1` / `y1` | 起点（圆/椭圆的中心） | 0 – 100 | 20 |
| `x2` / `y2` | 终点（圆/椭圆的半径参考点） | 0 – 100 | 60 |
| `color` | 颜色 | 同上 | `green` |
| `thickness` | 线宽 | 1 – 10 | 2 |

---

### 3.14 修复（1 个）

#### 图像修复 `inpaint`

对掩码区域做内容感知填充，用于去水印、去划痕、补小面积缺失。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::inpaint(src, mask, dst, radius, cv::INPAINT_TELEA)` |
| 输出 | 三通道 8U |
| 耗时 | 60–200 ms |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `mask` | 掩码来源：`otsu` 自动阈值 / `bright` 亮区 / `dark` 暗区 | — | `otsu` |
| `radius` | 修复半径，越大越平滑也越慢 | 1 – 20 | 3 |
| `invert` | 反选掩码 | — | false |

> 单链没有外部掩码输入，掩码由阈值自动生成。掩码选错会得到"修没坏的地方"的效果，先接 `统计` 或 `直方图` 确认亮度分布。

---

### 3.15 匹配（1 个）

#### 模板匹配 `template_match`

在图中滑窗搜索模板，按相似度阈值输出多个命中位置，支持非极大抑制避免重复。

| 项 | 值 |
|---|---|
| OpenCV API | `cv::matchTemplate` + `cv::minMaxLoc` |
| 输出 | 三通道 8U（画框 + 分数） |
| 耗时 | 25 ms 起（随模板与图像尺寸增长） |

| 参数 | 说明 | 取值 / 范围 | 默认 |
|---|---|---|---|
| `asset` | 模板资产 id（从模板库选择） | — | 空 |
| `method` | 匹配方法 | `ccoeff` / `ccorr` / `sqdiff` | `ccoeff` |
| `threshold` | 相似度阈值 | 0.0 – 1.0 | 0.7 |
| `maxCount` | 最多命中数 | 1 – 50 | 5 |
| `draw` | 画框 | — | true |

**结果着色**：命中画**绿色**方框 + 绿色分数；一个都没命中时整帧画**红色**边框，左上角红字给出 `NO MATCH 最高分 < 阈值`，并先压暗一条底衬保证可读。线宽与字号按图像宽度自适应（`cols/460`、`cols/900`），缩放到预览尺寸后依然清楚。

> `ccoeff` 对亮度线性变化不敏感，是默认首选；`sqdiff` 是越小越好，内部已转成相似度。模板大于输入图像时报错并原样返回。

---

## 四、附录 A：OpenCV 5.0 模块总览

以下数字由 `D:/opencv/build/include/opencv2` 头文件实际扫描 `CV_EXPORTS_W` 得到（含类声明与重载，因此略高于纯函数数）。

| 模块 | 导出数 | 主要内容 | 封装情况 |
|---|---|---|---|
| `imgproc` | 108 | 滤波、形态学、几何、边缘、轮廓、直方图、绘制 | 主力，已封 45+ |
| `core` | 97 | 矩阵运算、数学、DFT、统计、通道操作 | 按需使用，未单独成节点 |
| `photo` | 42 | 去噪、修复、HDR、计算摄影 | 已封 9 |
| `features` | 22 | 特征检测器与匹配器 | 已封 6 |
| `objdetect` | 14 | 二维码、ArUco、级联、HOG、人脸 | 已封 3 |
| `video` | ~20 | 光流、背景建模、跟踪器、Kalman | 已封 8 |
| `imgcodecs` | 21 | 图像读写编解码 | 非算子（IO） |
| `highgui` | 26 | 窗口、鼠标、滑动条 | 非算子（GUI，本项目用 Web 前端） |
| `calib` / `calib3d` | 10 | 相机标定、单应、位姿 | 需标定参数，不适用单链 |
| `stereo` | 10 | 立体匹配、视差 | 需双图，不适用 |
| `ptcloud` | 9 | 点云处理 | 域外（3D） |
| `stitching` | 1 | 全景拼接 | 需多图 |
| `dnn` / `ml` / `flann` | — | 深度推理、传统机器学习、近邻检索 | 需模型或训练数据 |
| `videoio` | 3 | 摄像头与视频编解码 | 非算子（IO） |

---

## 五、附录 B：未封装的图像类函数清单

以下函数**能**做单步处理，但当前未封装，按原因分组。

### B.1 需双图/多图输入（与单入单出链模型冲突）

| 函数 | 作用 |
|---|---|
| `cv::absdiff` | 两图绝对差（已用于帧差内部） |
| `cv::compare` | 两图逐像素比较 |
| `cv::addWeighted` | 两图加权混合（已用于锐化内部） |
| `cv::seamlessClone` | 无缝克隆，把一个物体贴到另一张图 |
| `cv::blendLinear` | 按权重图线性混合两图 |
| `cv::matchTemplate` | 模板匹配（已封装，模板走资产系统） |
| `cv::phaseCorrelate` | 相位相关配准，求两图位移 |
| `cv::findTransformECC` | ECC 图像配准 |
| `cv::stitching` | 多图全景拼接 |
| `cv::MergeMertens` / `MergeDebevec` | 多曝光 HDR 合成 |
| `cv::AlignMTB` | 多曝光对齐 |

### B.2 需外部标定参数

| 函数 | 作用 |
|---|---|
| `cv::undistort` / `undistortImage` | 去镜头畸变 |
| `cv::initUndistortRectifyMap` | 生成畸变校正映射表 |
| `cv::stereoRectify` / `StereoBM` / `StereoSGBM` | 立体校正与视差计算 |
| `cv::solvePnP` / `calibrateCamera` | 位姿求解与相机标定 |

### B.3 需模型权重（按需求排除）

| 函数 / 类 | 所需文件 |
|---|---|
| `cv::CascadeClassifier` | `haarcascade_*.xml` |
| `cv::HOGDescriptor::setSVMDetector` | HOG 行人 SVM 权重 |
| `cv::FaceDetectorYN` | ONNX 人脸模型 |
| `cv::TrackerMIL` / `TrackerDaSiamRPN` / `TrackerNano` / `TrackerVit` | 部分需 ONNX |
| `cv::BarcodeDetector` | 超分模型 |

### B.4 架构不支持（多输出 / 需交互标记）

| 函数 | 原因 |
|---|---|
| `cv::split` / `cv::merge` | 多输出/多输入；已用 `channel` 单通道提取替代 |
| `cv::drawContours` | 多轮廓输入；已在 `contour` 内部使用 |
| `cv::polylines` / `fillPoly` / `fillConvexPoly` | 多点多边形；已用 `draw_shape` 覆盖常用形状 |
| `cv::HoughLines`（标准版） | 输出极坐标直线，`HoughLinesP` 更实用，已封后者 |
| `cv::GeneralizedHough` 系列 | 需模板图形预训练，参数复杂 |
| `cv::calcBackProject` | 需预先算好的直方图；已在 `camshift` 内部使用 |
| `cv::compareHist` | 需两个直方图 |
| `cv::integral` | 积分图，可视化后几乎全白，无独立价值 |

### B.5 低价值 / 内部实现细节

`cv::demosaicing`、`cv::cvtColorTwoPlane`、`cv::convertMaps`、`cv::getDerivKernels`、`cv::getGaussianKernel`、`cv::getGaborKernel`（已内部使用）、`cv::sepFilter2D`、`cv::sqrBoxFilter`、`cv::spatialGradient`、`cv::preCornerDetect`、`cv::cornerEigenValsAndVecs`、`cv::cornerMinEigenVal`、`cv::clipLine`、`cv::ellipse2Poly`、`cv::findContoursLinkRuns`、`cv::thresholdWithMask`、`cv::createHanningWindow`、`cv::stackBlur`、`cv::drawMarker`、`cv::drawFrameAxes`、`cv::getRectSubPix`、`cv::getTextSize`、`cv::getFontScaleFromHeight`、`cv::accumulate` / `accumulateSquare` / `accumulateProduct`、`cv::dct` / `idct`、`cv::mulSpectrums` / `divSpectrums`、`cv::hconcat` / `vconcat`、`cv::reduce`、`cv::repeat`、`cv::transform`、`cv::perspectiveTransform`、`cv::PCACompute` / `PCAProject` / `PCABackProject`、`cv::SVDecomp`、`cv::sort` / `sortIdx`、`cv::kmeans`（已封）、`cv::flipND`、`cv::transposeND`、`cv::patchNaNs`、`cv::scaleAdd`

这些要么是上述算子的内部步骤，要么使用场景极窄。全部做成节点只会让算子面板失去信噪比。

---

## 六、附录 C：不能做成节点的模块

| 模块 | 为什么不纳入 |
|---|---|
| `imgcodecs` | 图像编解码属于 IO，本项目已由上传接口与 `imread` 处理 |
| `highgui` | 窗口/GUI 功能，B/S 架构下由 Vue 前端承担 |
| `videoio` | 摄像头与视频解码，已由 `video_source` 统一封装 |
| `calib` / `calib3d` | 需要一组标定板图像与内参，输出是相机参数而非图像 |
| `stereo` | 需要左右目两路输入 |
| `ptcloud` | 3D 点云，与 2D 图像链无关 |
| `stitching` | 需要多张有重叠的图 |
| `dnn` | 需要模型文件与预处理/后处理流程，不是单步算子 |
| `ml` | 传统机器学习训练与预测，需样本集 |
| `flann` | 近邻检索，服务于特征匹配内部 |

---

## 七、附录 D：如何新增一个算子

三步，**前端零改动**（`OpPalette` 按 `category` 自动分组，按 `type/control` 自动渲染控件）。

**1. 写算子类**（放到对应分类的头文件，如 `backend/src/engine/ops_filter.h`）

```cpp
class MyFilterOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"my_filter", "我的滤波", "滤波",
                        {mkInt("ksize", "核大小", 1, 63, 5, "int", "slider", true, true)}};
        return i;
    }
    void setParams(const json& p) override {
        ksize_ = oddInt(pInt(p, "ksize", 5, 1, 63), 1, 63);   // 自动修正为奇数
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in);          // 通道自适应
        cv::blur(gray, out, cv::Size(ksize_, ksize_));
        stats["ksize"] = ksize_;            // 会显示在参数面板的"输出统计"
    }
private:
    int ksize_ = 5;
};
```

**2. 注册**（同文件的 `registerXxxOps` 里加一行）

```cpp
r.add("my_filter", [] { return std::make_unique<MyFilterOp>(); });
```

**3. 编译**

```bash
cmake --build build --config Release
```

重新打开应用即可在左侧算子库的"滤波"分类下看到新节点。参数 schema 会随 `GET /api/operators` 自动下发。

### 写算子时的几条硬性约束

| 约束 | 说明 |
|---|---|
| 必须单入单出 | `apply(in, out, stats)` 只有一个输入、一个输出 |
| 必须处理 1/3 通道 | 用 `asGray()` / `asBGR()`，否则灰度链路会崩 |
| 8U 优先 | `connectedComponents`、`findChessboardCorners` 等只接受 8U，`normalize` 记得指定 `CV_8U` |
| 异常会被吞掉 | `Pipeline::run` 捕获 `cv::Exception` 后只返回空 stats，调试时先怀疑 dtype 与通道 |
| 重算子要控制分辨率 | 参考 `grabcut` 的 `maxSide` 降采样 + 最近邻回贴 |
| 跨帧状态放成员变量 | Node 对象在 pipeline 编译后常驻，`prev_`、`model_` 可安全保存；参数变化时记得重建 |

---

## 八、附录 E：v0.3 新增算子速查

2026-12-02 补齐的一批「单图可算」算子，共 31 个。完整参数以 `GET /api/operators` 为准，这里只给关键信息与实测耗时（1280×1024 灰度图）。

### 形状分析（10 个）

| 算子 | OpenCV API | 关键参数 | 输出 / stats | 耗时 |
|---|---|---|---|---|
| `min_area_rect` 最小外接矩形 | `minAreaRect` + `RotatedRect::points` | prep、minArea、maxCount、draw | 画旋转框；`items[].{cx,cy,w,h,angle,area}` | 140 ms |
| `approx_poly` 多边形逼近 | `approxPolyDP` + `arcLength` | epsilon(%)、prep、minArea | 顶点连线 + 顶点圆点；`maxVertices` | 15 ms |
| `moments_feat` 矩特征 | `moments` + `HuMoments` | prep、minArea、maxCount | 质心 + 朝向；`items[].{cx,cy,angle,area,hu1,hu2}` | 36 ms |
| `shape_match` 形状匹配 | `matchShapes` | asset、method(hu1/2/3)、limit、minArea | 绿框=相似、红框=不相似；`best` 分数 | 85 ms |
| `point_in_poly` 点在轮廓内 | `pointPolygonTest` | x%、y%、prep、dist | 十字标记 + 内外着色；`inside`、`nearestDist` | 18 ms |
| `convexity` 凸缺陷 | `convexHull`(索引) + `convexityDefects` | prep、minArea、minDepth | 缺陷三角 + 最深点；`defects`、`maxDepth` | 19 ms |
| `fill_contour` 轮廓填充 | `drawContours`(FILLED) | prep、mode(mask/overlay)、minArea | 实心掩码 / 叠加；`filledPixels`、`fillRatio` | 55 ms |
| `fit_line` 直线拟合 | `fitLine` + `clipLine` | prep(canny/otsu)、minArea | 拟合直线 + 角度；`lastAngle` | 55 ms |
| `min_triangle` 最小外接三角形 | `minEnclosingTriangle` | prep、minArea | 三角框；`maxTriangleArea` | 46 ms |
| `contour_filter` 轮廓筛选 | `arcLength` + `isContourConvex` | 面积上下限、最小圆度、仅凸形 | 命中框 + 面积/圆度标注；`bestCircularity` | 35 ms |

### 分析 / 频域（4 个）

| 算子 | OpenCV API | 关键参数 | 输出 / stats | 耗时 |
|---|---|---|---|---|
| `integral` 积分图 | `integral` | mode(image/stats)、normalize | 归一化积分图或数值卡片；`sum`、`mean` | 46 ms |
| `compare_hist` 直方图比较 | `calcHist` + `normalize` + `compareHist` | asset、method(corr/chi/intersect/bhatt)、bins | 两条曲线对比图 + 分数；`score` | 41 ms |
| `projection` 投影曲线 | `reduce`(SUM) | mode(both/row/col)、binary | 行/列投影曲线；`rowPeak`、`colPeak`、`rowMax`、`colMax` | 44 ms |
| `dct` DCT 低频 | `dct` + `applyColorMap` | block(4–64)、heatmap | 低频块伪彩图；`dc`、`lowEnergyRatio` | 126 ms |

### 滤波 / 边缘 / 阈值（5 个）

| 算子 | OpenCV API | 关键参数 | 输出 / stats | 耗时 |
|---|---|---|---|---|
| `stack_blur` 快速模糊 | `stackBlur` | ksize(1–255) | 模糊图（耗时与核大小无关） | 7 ms |
| `sqr_box` 平方和滤波 | `sqrBoxFilter` | ksize、normalize | 局部平方和 / 归一化图；`max` | 8 ms |
| `local_var` 局部方差 | `boxFilter` + `sqrBoxFilter` | ksize、gain | 纹理强度图；`maxVar` | 15 ms |
| `spatial_gradient` 空间梯度 | `spatialGradient` + `magnitude` | mode(magnitude/x/y)、gain | 梯度图；`max` | 8 ms |
| `threshold_masked` 区域阈值 | `thresholdWithMask` | x/y/w/h %、value、type、outside(zero/keep) | 框内二值化；`roi`、`whitePixels` | 2 ms |

### 检测 / 匹配（5 个）

| 算子 | OpenCV API | 关键参数 | 输出 / stats | 耗时 |
|---|---|---|---|---|
| `hough_lines_std` 标准霍夫 | `HoughLines` + `clipLine` | threshold、maxCount、prep | 无限长直线（裁剪到画面） | 115 ms |
| `corner_eigen` 角点响应图 | `cornerMinEigenVal` + `findNonZero` | blockSize、ksize、threshold、maxPoints | 热力图 + 角点标记；`maxResponse` | 57 ms |
| `circles_grid` 圆点标定板 | `findCirclesGrid` | cols、rows、pattern | 圆心标记；`found`、`count` | 134 ms |
| `aruco_gen` 生成 ArUco 标记 | `generateImageMarker` | id、side、dict、border、margin | 可直接打印的标记图（含白边）；`maxId` | 2 ms |
| `feature_match` 特征匹配 | `SIFT` + `BFMatcher.knnMatch` + `drawMatches` | asset、features、ratio | 并排匹配连线图；`kpt1`、`kpt2`、`count` | 336 ms |

### 视频 / 几何 / 绘制 / 修复 / 增强（7 个）

| 算子 | OpenCV API | 关键参数 | 输出 / stats | 耗时 |
|---|---|---|---|---|
| `phase_correlate` 相位相关位移 | `phaseCorrelate` + `createHanningWindow` | scale、overlay | 位移箭头 + 数值；`dx`、`dy`、`response` | 5 ms |
| `ecc_align` ECC 配准 | `findTransformECC` + `warpAffine` | motion(translation/euclidean/affine)、iterations | 对齐图 + 位移；`score`、`dx`、`dy` | 6 ms |
| `patch` 亚像素取块 | `getRectSubPix` | cx%/cy%、w、h | 指定尺寸小块 | 0.2 ms |
| `draw_marker` 标记点 | `drawMarker` | x%、y%、style、size、color | 十字/星形/菱形标记 | 7 ms |
| `denoise_tvl1` TV-L1 去噪 | `denoise_TVL1` | lambda、iterations | 去噪灰度图 | 731 ms |
| `pixel_math` 像素运算 | `pow`/`sqrt`/`exp`/`log` | op、amount、gain | 逐像素变换（先归一到 0–1） | 42 ms |
| `add_noise` 噪点注入 | `randn`/`randu` + `add` | sigma、type | 加噪图 | 58 ms |

### 踩坑记录

- **`far` 是 MSVC 宏**：变量名用 `far` 会被替换成空，编译报 `C2513`，改用 `farPt`。
- **`magnitude` 只吃 32F/64F**：`spatialGradient` 输出 CV_16S，必须先 `convertTo(CV_32F)`。
- **`thresholdWithMask` 的 dst 是输入输出参数**：传空 Mat 会断言失败，必须按源尺寸预分配。
- **`createHanningWindow` 在 5.0 只有 3 参数形式**：`createHanningWindow(dst, size, type)`。

---

## 九、附录 F：v0.4 补充算子速查

在 v0.3 基础上再补 18 个单图算子。至此「单图可算、无外部依赖」的能力基本吃满，OpenCV 覆盖率 **175/359（48.7%）**。

### 频域与分析（5 个）

| 算子 | OpenCV API | 关键参数 | 输出 / stats | 耗时 |
|---|---|---|---|---|
| `freq_filter` 频域滤波 | `dft` + `mulSpectrums`(手动) + `idft` | mode(低通/高通/带通/带阻)、cutoff%、width% | 频域滤波后的图像；`keptRatio` | 96 ms |
| `phase_spectrum` 相位谱 | `dft` + `phase` | colorMap | 相位谱伪彩图 | 25 ms |
| `dct_filter` DCT 压缩 | `dct` + `idct` | keep%、showDiff | 保留低频重建 / 只看丢失的细节；`keepBlock` | 51 ms |
| `psnr` PSNR 质量 | `PSNR` | asset、overlay | 叠加 dB 数值；`psnr` | 90 ms |
| `arg_extreme` 极值位置 | `reduceArgMax` / `reduceArgMin` | mode(max/min)、axis(col/row) | 极值位置曲线；`samples` | 87 ms |

> 说明：`idft`、`mulSpectrums`、`idct` 无法单独成节点——管线只传 8U 图像，复数频谱没法跨节点传递。所以做成「进图像、出图像」的组合节点。

### 形状（4 个）

| 算子 | OpenCV API | 关键参数 | 输出 / stats | 耗时 |
|---|---|---|---|---|
| `approx_polyn` 顶点数逼近 | `approxPolyN` | sides(3–20)、convex | 指定边数的多边形；`sides` | 22 ms |
| `convex_intersect` 凸包相交 | `intersectConvexConvex` | minArea、maxCount | 两两相交区域；`pairs`、`maxOverlapRatio` | 21 ms |
| `rot_rect_intersect` 旋转矩形相交 | `rotatedRectangleIntersection` | minArea、maxCount | 相交多边形；`full`/`partial` 计数 | 39 ms |
| `min_convex_poly` 最小凸多边形 | `minEnclosingConvexPolygon` | vertices(3–12)、minArea | 指定顶点数的凸包围；`maxArea` | 18 ms |

`fit_ellipse` 增加 `method` 参数（`default` / `ams` / `direct`），覆盖 `fitEllipseAMS` 与 `fitEllipseDirect`。

### 滤波 / 边缘（3 个）

| 算子 | OpenCV API | 关键参数 | 输出 / stats | 耗时 |
|---|---|---|---|---|
| `sep_filter` 可分离滤波 | `sepFilter2D` + `getGaussianKernel` | mode(高斯/均值/边缘)、ksize、sigma | 两次一维卷积结果 | 6–19 ms |
| `corner_eigen_vec` 角点特征向量 | `cornerEigenValsAndVecs` | blockSize、ksize、threshold | λ₂ 热力图 + 主方向线；`maxResponse` | 64 ms |
| `pre_corner` 预角点响应 | `preCornerDetect` | ksize、heatmap | 响应热力图；`maxResponse` | 21 ms |

### 检测（3 个）

| 算子 | OpenCV API | 关键参数 | 输出 / stats | 耗时 |
|---|---|---|---|---|
| `hough_pointset` 点集霍夫 | `HoughLinesPointSet` | threshold、maxPoints、prep(otsu/canny) | 直线；`points`、`count` | 19 ms |
| `chessboard_check` 棋盘格校验 | `checkChessboard` | cols、rows | OK / NO 文本；`found` | 188 ms |
| `chessboard_sharp` 棋盘清晰度 | `findChessboardCorners` + `estimateChessboardSharpness` | cols、rows | 角点 + 清晰度(px)；`overall`/`vertical`/`horizontal` | 1.5 s（无棋盘时最慢） |

### 视频 / 色彩（3 个）

| 算子 | OpenCV API | 关键参数 | 输出 / stats | 耗时 |
|---|---|---|---|---|
| `accumulate_sum` 多帧累积 | `accumulate` / `accumulateSquare` | mode(mean/square)、showDiff | 累积平均帧 / 与当前帧差异；`frames` | 44 ms |
| `demosaic` 去马赛克 | `demosaicing` | pattern(bg/gb/rg/gr) | 三通道彩色图 | 19 ms |
| `insert_channel` 通道插入 | `insertChannel` | channel(b/g/r) | 把灰度写入指定通道 | 3 ms |

### 明确放弃：广义霍夫

`createGeneralizedHoughBallard` / `createGeneralizedHoughGuil` 试过后移除：Guil 在 1280×1024 上直接超时（>90 s），Ballard 即使把模板降到 64px、投票阈值降到 5 仍稳定返回 0 命中。这类"能跑但不可用"的算子不放进面板。

### 新增踩坑

- **`Ptr<Derived>` 不能在三元表达式里转 `Ptr<Base>`**：两个分支类型不同，编译器会尝试错误的重载，改用 `if/else` 分别赋值。
- **`GeneralizedHoughGuil` 没有 `setVotesThreshold`**：只有 Ballard 有，Guil 的调参接口是角度/尺度/thresh 系列。
- **`HoughLinesPointSet` 的阈值含义与 `HoughLines` 不同**：它是投票数绝对计数，1280×1024 图上 20 左右才有结果，100 直接归零。
- **点集霍夫对预处理敏感**：Otsu 区域多、点密，能投出线；Canny 边缘太细，同样阈值下归零。

---

## 十、附录 G：复合算子（v0.5）

单图基础算子已经加满，再往下堆数量没有意义。v0.5 换了个方向：**把常用的多步链路封装成单个节点**，一步到位。

实现方式不是复制代码，而是**在复合算子里直接实例化单步算子并调用其 `apply`**：

```cpp
GaussianOp g;
g.setParams({{"ksize", blur_}, {"sigma", 0.0}});
g.apply(cur, tmp, sub);
cur = tmp;                       // 串到下一级
```

好处是行为与手工连线**完全一致**，改单步算子时复合算子自动跟着变，不会出现两套实现漂移。

| 算子 | 内部链路 | 暴露参数 | 实测 |
|---|---|---|---|
| `edge_pipeline` 边缘提取 | 灰度 → 高斯(可选) → Canny → 闭运算(可选) | blur、low、high、close、iterations | 6.7 ms / 12.5 ms(带连接) |
| `binarize_clean` 二值化清理 | 阈值(Otsu/自适应/固定) → 开运算 → 闭运算 | method、openSize、closeSize、value、blockSize、invert | 10 ms |
| `blob_count` 颗粒计数 | 阈值 → 开运算 → 连通域 → 面积筛选 → 编号 | minArea、maxArea、openSize、method、invert、maxCount | 61 ms（1566 连通域） |
| `enhance_auto` 自动增强 | CLAHE → 自动伽马 → USM 锐化 | clip、amount、gamma(0=自动)、tile | 58 ms（γ=0.536） |
| `shape_locate` 形状定位 | 阈值 → 轮廓 → 最小外接矩形/圆 → 面积筛选 | kind(rect/circle)、minArea、maxArea、prep、maxCount | 21 ms |
| `code_scan` 码识别 | 二维码 + ArUco 双检测 | qr、aruco、dict | 409 ms |

### 设计约定

- **只暴露 3–6 个关键参数**，其余用固定值。想细调就拆成多个节点，两条路都留着。
- **`primary` 参数不超过 2 个**：卡片上放最常动的两个（如边缘提取的 blur 与 low），其余进右侧面板。
- **stats 输出可核对量**：`edgePixels`、`whitePixels`、`components`、`count`、`gammaUsed`，便于确认每一步真的执行了。
- 复合算子的 `category` 是「复合」，在算子面板里单独一组，图标为 `Connection`。

### 与「宏节点」的区别

复合算子是**写死的链路**，参数固定；真正的「宏节点」（把任意画布连线打包成一个可展开节点）需要：
1. 后端支持子图（subgraph）执行与嵌套编译；
2. 前端支持节点折叠/展开与内部参数映射。

那是架构级改动，比这一批工作量大得多，暂未实现。\n
---

## 十一、附录 H：双图算子与相机几何（v0.6）

### 双图算子（4 个）

单图算子只回答「一张图怎么变」，双图算子回答「两张图之间是什么关系」。

| 算子 | `op` | 覆盖的 OpenCV API | 关键参数 | 实测 |
|---|---|---|---|---|
| 双图混合 | `blend` | `addWeighted`、`absdiff`、`subtract`、`multiply`、`divide`、`min`、`max`、`bitwise_and`、`bitwise_or`、`bitwise_xor`、`scaleAdd`、`blendLinear` | mode、alpha、beta、reverse | 81.9 ms |
| 图像拼接 | `concat` | `hconcat`、`vconcat` | dir、gap、fill | 14.4 ms |
| 无缝克隆 | `seamless_clone` | `seamlessClone` | x%、y%、scale、mode | 383.4 ms |
| 乘积累积 | `accumulate_product` | `accumulateProduct` | reset | 34.7 ms |

**为什么 12 个 API 合成一个节点**：它们只差「逐像素怎么合并」一个维度。拆成 12 个节点
会让面板里出现 12 个几乎一样的条目，而用一个 `mode` 枚举表达，用户选一次即可。

**双输入的接线方式**：节点上有两个入口，`in0` 走主路，`in1` 走第二条分支：

```
灰度化 ─┬─→ Canny 边缘 ──→ in0 ┐
        └─→ 亮度对比度 ──→ in1 ┴─→ 双图混合
```

`edges[].targetHandle` 决定进哪一路，缺省 `in0`，旧方案 JSON 全部向后兼容。
第二路缺席时自动退化为第一路（`apply2` 的默认实现调 `apply`）。

### 相机几何（40 个 API）

这些 API 的参数是相机内参、点对、旋转平移矩阵，**没法用几个滑块表达**，
硬做成节点只会让人对着 12 个空输入框发呆。真正合适的载体是一份向导 + 一份持久化参数。

`backend/src/geometry_tools.h`，前端对应顶栏准星 →「相机几何」抽屉。

| 步骤 | 用到的 API | 数据从哪来 |
|---|---|---|
| 1. 棋盘标定 | `findChessboardCorners`、`cornerSubPix`、`calibrateCamera`、`projectPoints`、`calibrationMatrixValues` | 多张棋盘图（`data/calib/samples/`） |
| 2. 位姿估计 | `solvePnP`、`solvePnPRansac`、`solvePnPGeneric`、`solveP3P`、`solvePnPRefineLM`、`solvePnPRefineVVS`、`Rodrigues`、`composeRT`、`matMulDeriv` | 一张棋盘图 + 已标定的 K/dist |
| 3. 去畸变 | `getOptimalNewCameraMatrix`、`initUndistortRectifyMap`、`remap`、`undistort`、`fisheye::*` | 任意图 + K/dist |
| 4. 极线几何 | `findFundamentalMat`、`findEssentialMat`、`computeCorrespondEpilines`、`correctMatches`、`recoverPose`、`decomposeEssentialMat` | 两张图的 ORB 匹配点 |
| 5. 单应 / 仿射 | `findHomography`、`estimateAffine2D`、`estimateAffine3D`、`estimateAffinePartial2D`、`estimateTranslation2D`、`estimateTranslation3D`、`decomposeHomographyMat`、`filterHomographyDecompByVisibleRefpoints` | 同上 |
| 6. 三角化 | `triangulatePoints`、`convertPointsToHomogeneous`、`convertPointsFromHomogeneous`、`undistortPoints`、`fisheye::distortPoints` | 匹配点 + 恢复的位姿 |
| 7. 矩阵分解 | `RQDecomp3x3` | 标定得到的 K |

标定结果存 `data/calib/camera.json`，后续步骤自动读取，不用每次重标。

### 实测（合成标定板，已知真值）

| 指标 | 结果 | 真值 |
|---|---|---|
| 标定 RMS | **0.186 px** | 应 < 0.5 px |
| 畸变 k1 | −0.2417 | −0.24 |
| 位姿 tvec.z | **400.05 mm** | 400 mm |
| 位姿重投影 | 0.022 px | — |
| 立体平移 t2 | **−36.03 px** | 36 px（左右各偏移 18） |
| 立体内点率 | 96.7% | — |

### 六个坑

1. **平面标定会退化**：低噪数据上 fx 与畸变系数互相补偿，解能跑到 1e5 量级。
   默认用 `CALIB_USE_INTRINSIC_GUESS | CALIB_FIX_PRINCIPAL_POINT | CALIB_FIX_FOCAL_LENGTH`
   把解约束在物理范围内；真实拍摄传 `fixIntrinsic=false` 放开。
2. **`undistortPoints` 默认输出归一化坐标**：直接喂 `triangulatePoints` 会得到
   0.x mm 的荒谬深度。必须传第五个参数 `K` 输出像素坐标。
3. **`solveP3P` 只接受 3 或 4 个点**：传 54 个棋盘角点直接断言失败。
4. **`fisheye::*` 只吃 4 个畸变系数**：普通标定给 5–8 个，必须裁剪。
5. **`decomposeProjectionMatrix` 在 OpenCV 5.0（本机构建）会触发 `core/matmul` 断言**：
   3×4 拆成 3×3 与 3×1 后尺寸不匹配，属上游实现问题，改用 `RQDecomp3x3` + 重构误差。
6. **合成标定板必须严格按针孔模型生成**：经验公式摆四个角得到的单应不对应任何合法位姿，
   标定器只能用畸变去补偿，rms 永远在 7 px 打转。改为「3D 板角 → `projectPoints` →
   透视变换 → 逆映射迭代加畸变」后降到 0.19 px。
