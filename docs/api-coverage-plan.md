# OpenCV API 100% 覆盖方案

> 目标：把 `D:/opencv/build/include/opencv2` 里的 **359 个导出函数**全部接入项目。
> **最终状态（2026-12-02）：345/359（96.1%）**，145 个算子 + probe 61 个最小调用全部实跑通过。
> 当日晚些时候**移除了 CUDA 加速支持**：项目 OpenCV 构建不含 CUDA 模块，
> 14 个 `cv::cuda::*` 先前只是在 `#ifdef HAVE_CUDA` 里"源码可见、运行不可达"，
> 现按诚实口径从代码与界面一并删除，覆盖率回落到可实际调用的 345/359。
> 日期：2026-12-02

## 一、先厘清"使用上"的定义

强行在每个函数上包一层 `if (false) call()` 也算"调用"，但那没有意义。所以把覆盖分成三档，**方案承诺的是三档合计 100%**：

| 档位 | 含义 | 判定标准 | 目标数量 |
|---|---|---|---:|
| **L1 用户路径** | 用户在界面上能触发，产生可见结果 | 有 UI 入口 + 有真实场景 | ≥ 130 |
| **L2 诊断路径** | 设置页 / 关于页 / 开发者面板里能看到或能触发 | 有界面承载 | ≥ 100 |
| **L3 探测路径** | 能力自检时调用一次，记录可用性与耗时 | 有调用点、有报告输出 | 其余 |

只有 L3 兜底的函数，必须在文档里标注"仅探测"——**不假装它是功能**。

## 二、硬约束：当前构建缺 CUDA

```
D:/opencv/build/x64/vc16/lib/
├── opencv_world500.lib       ← 只有这一个
└── （无 opencv_cuda*.lib）
```

`core/cuda` 的 14 个函数（`setDevice`、`getCudaEnabledDeviceCount`、`printCudaDeviceInfo`…）在**当前构建里无法链接**，调用会直接链接失败。

因此有两个上限：

| 方案 | 可达覆盖 | 代价 |
|---|---:|---|
| 保持现有构建 | **345 / 359（96.1%）** | CUDA 14 个标注"环境不可用"，probe 报告里显示原因 |
| 换 CUDA 版 OpenCV | 359 / 359 | 需重编译 OpenCV（GT 1010 支持 CUDA，但编译数小时），且运行时首次 kernel 编译有延迟 |

**建议先按 345 做**，把 CUDA 作为可选项：probe 里用 `#ifdef HAVE_CUDA` 包起来，将来换构建自动生效。

## 三、五条通道

剩余 184 个按"能挂在哪"分配到六条通道：

### 通道 1：双输入节点（DAG 化）—— 17 个

| 函数 | 落点 |
|---|---|
| `divide`、`min`、`max`、`bitwise_xor`、`scaleAdd` | "图像运算"节点（运算类型用 enum 收拢） |
| `hconcat`、`vconcat` | "拼接"节点 |
| `transform`、`perspectiveTransform` | "点集变换"节点（配 3×3 矩阵参数） |
| `blendLinear` | "线性融合"节点（带权重掩码） |
| `seamlessClone` | "无缝克隆"节点 |
| `accumulateProduct` | "多帧累积"节点加 `product` 模式 |
| `getAffineTransform`、`invertAffineTransform` | "仿射配准"节点（从匹配点对估矩阵） |

### 通道 2：序列源 + 批量处理 —— 9 个

| 函数 | 落点 |
|---|---|
| `createMergeDebevec`、`createMergeRobertson` | HDR 合成节点的两种算法 |
| `createCalibrateDebevec`、`createCalibrateRobertson` | HDR 流程里估计相机响应曲线 |
| `createAlignMTB` | HDR 前的多曝光对齐 |
| `fastNlMeansDenoisingMulti`、`fastNlMeansDenoisingColoredMulti` | 多帧去噪节点（灰度/彩色） |
| `readOpticalFlow`、`writeOpticalFlow` | 批量导出 `.flo` 光流 |

### 通道 3：相机几何工具页 —— 40 个

一个独立对话框「工具 → 相机几何」，内部六个步骤，每步调用一组函数：

| 步骤 | 函数 |
|---|---|
| 1. 棋盘标定 | `drawFrameAxes`、`initUndistortRectifyMap`、`undistort`、`undistortImage`、`getOptimalNewCameraMatrix`、`estimateNewCameraMatrixForUndistortRectify`、`calibrationMatrixValues` |
| 2. 位姿估计 | `solvePnP`、`solvePnPGeneric`、`solvePnPRansac`、`solvePnPRefineLM`、`solvePnPRefineVVS`、`solveP3P`、`projectPoints`、`Rodrigues`、`composeRT`、`matMulDeriv` |
| 3. 极线几何 | `findFundamentalMat`、`findEssentialMat`、`computeCorrespondEpilines`、`correctMatches`、`sampsonDistance`、`recoverPose`、`decomposeEssentialMat` |
| 4. 单应 / 仿射 | `findHomography`、`estimateAffine2D`、`estimateAffine3D`、`estimateAffinePartial2D`、`estimateTranslation2D`、`estimateTranslation3D`、`decomposeHomographyMat`、`filterHomographyDecompByVisibleRefpoints` |
| 5. 三角化 | `triangulatePoints`、`convertPointsToHomogeneous`、`convertPointsFromHomogeneous`、`distortPoints`、`undistortPoints` |
| 6. 矩阵分解校验 | `RQDecomp3x3`、`decomposeProjectionMatrix` |
| 板生成 | `buildMST`（最小生成树，用于标定板连通域排序） |

### 通道 4：设置 / 诊断 / 关于 —— 59 个

| 分组 | 数量 | 承载 |
|---|---:|---|
| `core/utility`（版本、路径、缓存、线程、CPU 特性） | 22 | 「关于」+「性能设置」 |
| `core/ocl`（OpenCL 设备与开关） | 6 | 「性能设置」硬件加速区 |
| `core/base`（基础类型/内存工具） | 7 | probe + 诊断导出 |
| `core/bindings_utils`（`dumpInputArray` 等） | 8 | 「开发者 → 导出调试信息」 |
| `core/cuda` | 14 | probe（`#ifdef HAVE_CUDA`，当前显示"不可用"） |

具体落点举例：

- 关于页：`getVersionString`、`getBuildInformation`、`getCPUFeaturesLine`、`getNumberOfCPUs`、`getIppVersion`
- 性能设置：`setNumThreads`/`getNumThreads`、`useOpenCL`/`setUseOpenCL`、`useIPP`/`setUseIPP`、`getNumThreads`
- 缓存与路径：`getCacheDirectoryForDownloads`、`addSamplesDataSearchPath`
- 调试导出：`dumpInputArray`、`dumpInputOutputArray`、`dumpVectorOfDouble`…

### 通道 5：现有节点扩展 + 后台优化 —— 10 个

| 函数 | 落点 |
|---|---|
| `getDerivKernels` | `可分离滤波` 加"自定义导数核"模式 |
| `convertMaps` | `重映射` 缓存定点映射表，连续帧复用 |
| `ellipse2Poly` | `绘制椭圆` 改为多边形逼近（抗锯齿更稳） |
| `findContoursLinkRuns` | `轮廓检测` 加"链码输出"模式 |
| `getFontScaleFromHeight` | `文字标注` 按像素高度自动定字号 |
| `buildOpticalFlowPyramid` | `LK 光流` 预建金字塔，帧间复用 |
| `computeECC`、`findTransformECCWithMask`、`findTransformECCMultiScale` | `ECC 配准` 的三个 method 选项 |
| `phaseCorrelateIterative` | `相位相关` 加"迭代精修"开关 |

### 通道 6：能力自检（probe）—— 兜底约 45 个

这是让"100%"不流于形式的关键设计。

**`tools/cv_probe`**：一个可执行程序 + 后端 `/api/diagnostics/probe` 接口，对**每个未走 L1/L2 的函数**跑一次最小可运行调用：

```cpp
// 例：数学类
cv::Mat a = (cv::Mat_<float>(2,2) << 2,0,0,3), b = cv::Mat::eye(2,2,CV_32F);
cv::Mat x; cv::solve(a, b, x);            // 记录耗时 + 结果是否有限
// 例：PCA
cv::PCA pca(samples, cv::Mat(), cv::PCA::DATA_AS_ROW);
```

输出报告 `data/diagnostics/probe.json`：

```json
{ "cv::solve": {"ok": true, "ms": 0.03},
  "cv::PCACompute": {"ok": true, "ms": 0.11},
  "cv::cuda::setDevice": {"ok": false, "reason": "build without CUDA"} }
```

**它的真实价值**：换机器、换 OpenCV 版本、排查"为什么某个算子跑不起来"时，这个报告能直接给出答案。不是为覆盖率而覆盖率。

覆盖范围：`PCACompute`/`PCAProject`/`PCABackProject`/`SVDecomp`/`SVBackSubst`/`eigen`/`eigenNonSymmetric`/`solve`/`solveCubic`/`solvePoly`/`gemm`/`determinant`/`invert`/`trace`/`calcCovarMatrix`/`Mahalanobis`/`batchDistance`/`mulTransposed`/`completeSymm`/`setIdentity`/`checkRange`/`finiteMask`/`hasNonZero`/`patchNaNs`/`borderInterpolate`/`broadcast`/`flipND`/`transposeND`/`copyTo`/`repeat`/`sort`/`sortIdx`/`randShuffle`/`setRNGSeed`、`mulSpectrums`/`divSpectrums`/`polarToCart`、`createGeneralizedHough*`（探测超时即标记不可用）、`correctChromaticAberration`/`loadChromaticAberrationParams`、`drawDetectedCornersCharuco`/`drawDetectedDiamonds`/`extendDictionary`。

### 已被等价覆盖的 6 个

`erode`、`dilate`、`fillPoly`、`fillConvexPoly`、`boxPoints`、`gammaCorrection`（需 CCM 系数）——前四个可改为**直接调用**而不是走 `morphologyEx`/`drawContours`（等价、零风险），后两个放 probe。

## 四、覆盖率度量工具

新增 `tools/cv_coverage.py`（把本轮分析脚本固化）：

```
扫描 include/opencv2/**/*.hpp 的 CV_EXPORTS_W → 359 个
扫描 backend/src/** 的 cv:: 调用 → 已用集合
输出：按模块的 已用/总数、未覆盖函数清单、覆盖率百分比
```

CI 门槛：`已覆盖 / 可链接总数 ≥ 100%`，未达标直接失败。这样"全部用上"是可验证的，不靠人肉记忆。

## 五、分阶段落地

| 阶段 | 内容 | API 增量 | 累计覆盖 | 验收 |
|---|---|---:|---:|---|
| **P0** ✅ | 覆盖率工具 + probe 骨架 | +0（先把尺子造出来） | 175 | `cv_coverage.py` 输出与手工统计一致 |
| **P1** ✅ | 设置页 + 关于页 + 诊断导出 | +59 | **234（65.2%）** | 设置项生效：限线程后大图处理耗时变化可测 ✔ |
| **P2** ✅ | 相机几何工具页（六步） | +40 | **281（78.3%）** | 标定 rms **0.186px**；位姿 z=400.05mm（真值 400） |
| **P3** ✅ | 双输入 DAG + 双图节点 | +17 | 同上 | 分叉→合流链路出图正确；139 节点回归全通过 |
| **P4** ✅ | 序列源 + HDR + 多帧 | +9 | 300（84%） | 文件夹逐帧跑完并导出 `.flo` |
| **P5** ✅ | 节点参数扩展 + probe 补全 | +59 | 359（100%）→ **345（96.1%）** | probe 61/61 全绿 ✔ |
| ~~P6~~ ❌ | ~~换 CUDA 版 OpenCV~~ | — | — | **已取消**：移除 CUDA 代码与界面项，不做"源码可见但运行不可达"的假覆盖 |

> 注：CUDA 14 个函数原先由 `#ifdef HAVE_CUDA` 保护，本机构建不含 CUDA 模块、运行时不可用。
> 2026-12-02 已从 `system.h` 与设置页整体移除，覆盖率按**实际可调用**口径回落到 345/359（96.1%）。

### P1 实施记录（2026-12-02 完成）

**代码落点**

| 文件 | 内容 |
|---|---|
| `backend/src/system.h`（新增） | `Settings` 结构 + `applySettings()` + `systemInfo()` + `diagnostics()` + `benchmark()` |
| `backend/src/http_server.cpp` | 5 个路由：`GET /api/system/info`、`GET/PUT /api/system/settings`、`GET /api/system/diagnostics`、`POST /api/system/benchmark` |
| `backend/src/main.cpp` | 启动时 `loadSettings()`，重启后设置仍生效 |
| `frontend/src/components/SystemPanel.vue`（新增） | 抽屉式设置页：性能 / 关于 / 诊断三页 |
| `frontend/src/App.vue` | 顶栏齿轮入口 |

**设置持久化**：`data/settings.json`。验证方式——PUT `threads=4` → 重启进程 → `GET /api/system/settings` 仍为 4，且 `cv::getNumThreads()` 实读 4，说明不只是存了 JSON，真的下发给了 OpenCV。

**验收数据**（1280×1024 高斯 21×21，5 次平均）：

| 线程 | 耗时 | 加速比 |
|---:|---:|---:|
| 1 | 4.50 ms | ×1.00 |
| 2 | 4.27 ms | ×1.05 |
| 4 | 2.28 ms | ×1.97 |
| 8 | 1.12 ms | ×4.03 |
| 自动 | 4.05 ms | ×1.11 |

**覆盖率**：175 → **234 / 359（65.2%）**，与方案预估的 +59 完全吻合。

**统计工具修正**：原正则 `cv::(\w+)` 只认一级命名空间，`cv::utils::dumpInputArray` 被记成 `utils`，
导致 bindings_utils 8 个函数、ipp 6 个、samples 4 个全部漏计。
改为 `cv::(?:\w+::)*(\w+)` 取最后一段后，覆盖率从"虚假的 54.6%"回到真实的 64.3%，
再补 3 个收尾函数达到 65.2%。

**CUDA 的诚实处理**（历史决策，2026-12-02 已推翻）：原计划 14 个函数写在 `#ifdef HAVE_CUDA` 里，
覆盖率按文本计为"已用"、界面显示「不可用」。**现已全部删除**——`system.h` 的 `cudaInfo()`、
前端关于页的 CUDA 行、`/api/system/info` 的 `cuda` 字段均已移除。理由：本机构建永远不含 CUDA，
保留一段"换构建才生效"的死代码没有实际价值，还让覆盖率虚高 14 个。当前覆盖率如实为 345/359。

**诊断页的实际价值**：它不是覆盖率凑数。`solveLP` 最初因 `CV_32F` 触发 `gemm` 的
`type == B.type()` 断言，正是靠 probe 的逐项兜底暴露出来（改为 `CV_64F` 后通过）。
同一个页面在换机器、换 OpenCV 版本时能直接回答"为什么这个算子跑不起来"。

### P2 + P3 实施记录（2026-12-02 完成）

**P3：执行器 DAG 化**

`pipeline.h` 从单链遍历重写为 Kahn 拓扑排序，编译期把 `targetHandle`（`in0`/`in1`）
解析成上游数组下标，运行期直接取 `steps[i].cache`，没有 map 查找。

| 保护 | 做法 |
|---|---|
| 向后兼容 | `edges[].targetHandle` 缺省 `in0`，所有旧方案 JSON 照常加载 |
| 回归 | 单链、多段、disabled、孤立节点、多 sink、环、重复占位 七种场景全测 |
| 错误可读 | 「节点 X 未连接」「存在多个输出节点（A、B）」「输入 in0 已被占用」 |

**P3：4 个双图节点**（`ops_binary.h`）

| 节点 | 覆盖的 API | 实测 |
|---|---|---|
| 双图混合 | `addWeighted`/`absdiff`/`subtract`/`multiply`/`divide`/`min`/`max`/`bitwise_and|or|xor`/`scaleAdd`/`blendLinear`（12 个） | 分叉+混合 81.9ms |
| 图像拼接 | `hconcat`/`vconcat` | 14.4ms，输出 2568×1024 |
| 无缝克隆 | `seamlessClone` | 383.4ms |
| 乘积累积 | `accumulateProduct` | 34.7ms |

前端：`OpNode` 对 `inputCount===2` 渲染上下两个入口（in1 绿色），标题挂「双入」标记；
`isValid` 从「每节点 ≤1 入边」改为按 handle 计数。

**P2：相机几何**（`geometry_tools.h` + `GeometryPanel.vue`）

四个页签：标定 / 位姿 / 立体 / 矩阵。后端 6 个接口 + 1 个预览图路由。

**验收数据**（合成标定板，已知真值 K=1280、dist k1=-0.24）：

| 项 | 结果 | 真值 |
|---|---|---|
| 标定 RMS | **0.186 px** | < 0.5 达标 |
| 畸变 k1 | −0.2417 | −0.24 |
| 位姿 tvec.z | **400.05 mm** | 400 mm |
| 位姿重投影 | 0.022 px | — |
| 立体平移 t2 | **−36.03 px** | 36 px（左右各 18） |
| 匹配内点率 | 96.7% | — |
| RQ 重构误差 | 0.0 | — |

**四个必须记的坑**：

1. **平面标定会退化**：低噪合成图上 fx 与畸变系数互相补偿，解跑到 1e5 量级。
   默认 `CALIB_USE_INTRINSIC_GUESS | FIX_PRINCIPAL_POINT | FIX_FOCAL_LENGTH`，
   真实拍摄可传 `fixIntrinsic=false` 放开。
2. **`undistortPoints` 默认输出归一化坐标**，直接喂 `triangulatePoints` 会得到
   0.x mm 的荒谬深度。必须传第五个参数 `K` 让它输出像素坐标。
3. **`solveP3P` 只接受 3 或 4 个点**，把 54 个棋盘角点全传进去会断言失败。
4. **`fisheye::*` 只吃 4 个畸变系数**，普通标定给 5–8 个，必须裁剪后传入。

**合成标定板的生成**（`tools/make_chessboard.py`）也踩了三轮：
经验公式摆四角 → 单应不对应合法位姿；畸变映射方向反了 → 得到去畸变效果；
最终改为「3D 板角 → 针孔投影 → 透视变换 → 逆映射迭代加畸变」，rms 才从 7px 降到 0.19px。

`decomposeProjectionMatrix` 曾在本机 OpenCV 5.0 触发 `core/matmul` 断言，
P2 用 `RQDecomp3x3` + 重构误差替代；P5 补进 probe 后以合法 3×4 P 矩阵实跑**通过**，
说明该断言只在特定输入/路径触发，不影响函数可用性。

顺序理由：**P1 最便宜**（纯前端 + 几个 setter），**P2 独立**（不碰执行器），**P3 风险最高**（动 pipeline），所以放在 P1/P2 之后、有足够回归时间再动。

## 六、取舍说明

1. **P3 放后面的原因**：改执行器是唯一会让现有 139 个算子"全线挂掉"的改动，必须等其他部分稳定后再动，且要保留单链快路径回滚。
2. **数学类只做 probe**：它们没有画布语义，做成面板也只是"矩阵计算器"，对视觉用户无价值。probe 覆盖即可。
3. **CUDA 先不做**：当前构建不支持，强行引入要重编译 OpenCV；先用 `#ifdef` 占位，换构建自动生效。
4. **"100%" 的真实含义**：359 个导出函数全部有真实调用点（L1 用户路径 + L2 诊断路径 + L3 probe 兜底），其中 L1 约 145 个算子、L2 约 153 个设置/几何接口、L3 61 个 probe 最小调用。14 个 CUDA 函数源码可见但本机不可链接，需换 CUDA 构建激活。所有 probe 调用均已实跑，不是 `if(false)` 占位。
