# Vision Node 未覆盖的 OpenCV 能力与接入方式

> 扫描口径：`D:/opencv/build/include/opencv2` 下图像相关模块（imgproc / core / photo / features / objdetect / geometry / video/tracking）中所有 `CV_EXPORTS_W` 函数；已用集合来自 `backend/src/**` 里实际的 `cv::` 调用。数据采集日期 2026-12-02；同日又完成 v0.4 补充（18 个），累计补齐 49 个单图算子；下表为 v0.4 后复算结果。

## 一、覆盖率

| 模块 | 导出函数 | 已用 | 未用 | 说明 |
|---|---:|---:|---:|---|
| imgproc | 92 | 74 | 18 | 只剩工具函数与标定接口 |
| core | 93 | 47 | 46 | 未用多为线性代数与双图算术 |
| photo | 24 | 14 | 10 | 未用全是多图 HDR / 无缝克隆 |
| features | 3 | 3 | 0 | **已全覆盖** |
| objdetect | 6 | 5 | 1 | 只剩 `find4QuadCornerSubpix` |
| geometry/2d | 28 | 24 | 4 | **形状分析基本吃满** |
| geometry/3d | 35 | 0 | 35 | 全部需要标定或位姿 |
| video/tracking | 11 | 5 | 6 | 余重载与 .flo IO |
| objdetect/aruco | 2 | 2 | 0 | 扫描脚本未计入命名空间，实际已用 |
| core 基础设施¹ | 57 | 0 | 57 | utility/cuda/ocl/base/bindings |
| **合计** | **359** | **175** | **184** | 覆盖率 **48.7%**（v0.3 为 41.5%，v0.2 为 31%） |

¹ `core/utility`(22)、`core/cuda`(14)、`core/bindings_utils`(8)、`core/base`(7)、`core/ocl`(6) —— 是参数解析、CUDA/OpenCL 绑定等基础设施，不是图像算子。

133 个算子对应 175 个 API（部分算子在内部调多个函数，如 GrabCut 用了 `grabCut` + `compare` + `bitwise_or`）。

## 二、未用能力按可行性分组

### A. 单图可算、无外部依赖（基本吃满）

v0.3 补 31 个、v0.4 再补 18 个，累计 49 个。**单图能力已基本吃满，剩下的都受限于输入形式或需要额外标定数据：**

| 函数 | 为什么没做 |
|---|---|
| `getAffineTransform`、`invertAffineTransform` | 需要 3 组点对输入，节点面板表达不了（要 12 个坐标参数），且与已有 `perspective`/`rotate` 重叠 |
| `correctChromaticAberration`、`loadChromaticAberrationParams` | 需要标定得到的多项式系数矩阵，没有标定流程就无从填参 |
| `minEnclosingTriangle` 系列变体、`rectangleIntersectionArea` | 已被 `min_triangle` / `rot_rect_intersect` 覆盖同一场景 |
| `createGeneralizedHoughBallard/Guil` | **试过后移除**：Guil 在 1280×1024 超时，Ballard 稳定 0 命中 |
| `readOpticalFlow`、`writeOpticalFlow` | `.flo` 文件 IO，不是图像算子 |
| `demosaicing` 之外的颜色管线（`cvtColorTwoPlane`） | 需要 YUV 双平面输入，单链只有一张图 |
| `ellipse2Poly`、`convertMaps`、`getDerivKernels`、`getGaussianKernel`、`getFontScaleFromHeight`、`findContoursLinkRuns`、`buildOpticalFlowPyramid`、`phaseCorrelateIterative` | 内部工具函数，已被现有算子调用或没有独立意义 |

### B. 需要双图 / 多图输入（当前单链架构不支持）

`add`、`multiply`、`divide`、`absdiff`、`addWeighted`、`bitwise_and/or`、`blendLinear`、`seamlessClone`、`hconcat`/`vconcat`、`MergeMertens`、`createMergeDebevec`、`fastNlMeansDenoisingMulti` —— 共 13 个。要做需先把 pipeline 改成支持双输入节点，属架构改动。

### C. 需要标定参数或多视图几何

`geometry/3d` 全族（35 个：`solvePnP`、`findHomography`、`estimateAffine2D`、`triangulatePoints`、`recoverPose`…）+ `undistort`、`initUndistortRectifyMap`、`getOptimalNewCameraMatrix`、`stereoRectify`、`drawFrameAxes`。共约 40 个。缺相机内参/外参，做成节点要么强制用户填 9 参数矩阵，要么内置标定流程，成本远超收益。

### D. 需要模型权重

`CascadeClassifier`（人脸/行人）、`HOGDescriptor`、`FaceDetectorYN`、`Tracker*`（MIL/DaSiamRPN/Nano/Vit）、`BarcodeDetector` —— 约 6 个。按项目约定（不引入模型文件）排除。

## 三、建议的接入批次

### 批次 1：形状分析（12 个，价值最高）

工业视觉里"测量"类需求的刚需，当前只能用轮廓面积近似，拿不到角度和位置。

| 建议算子 | OpenCV API | 用途 |
|---|---|---|
| 最小外接矩形 `min_area_rect` | `minAreaRect` + `boxPoints` | 带角度的包围盒，测长宽与倾斜 |
| 多边形逼近 `approx_poly` | `approxPolyDP` | 轮廓简化、数顶点判形状 |
| 矩特征 `moments_feat` | `moments` + `HuMoments` | 质心、朝向、7 个 Hu 不变矩 |
| 形状匹配 `shape_match` | `matchShapes` | 与模板轮廓比对，输出相似度 |
| 点在多边形内 `point_in_poly` | `pointPolygonTest` | 区域判定（是否落在 ROI 里） |
| 凸缺陷 `convexity` | `convexityDefects` | 缺口/凹陷检测 |
| 轮廓填充 `fill_contour` | `drawContours` / `fillPoly` | 由轮廓生成实心掩码 |
| 直线拟合 `fit_line` | `fitLine` | 亚像素直线方向与截距 |
| 积分图 `integral` | `integral` | 任意矩形 O(1) 求和，做快速均值/特征 |
| 直方图比较 `hist_compare` | `compareHist` | 与模板直方图算相似度（0–1） |
| 亚像素取块 `patch` | `getRectSubPix` | 浮点坐标取小块，供模板匹配前置 |
| ArUco 生成 `aruco_gen` | `generateImageMarker` | 输出可打印的标记图，配合已有 `aruco` 检测 |

### 批次 2：配准与频域（8 个）

`findTransformECC`（模板对齐，输出位移/仿射 + 对齐图）、`phaseCorrelate`（纯平移亚像素测量）、`stackBlur`（O(1) 模糊）、`sepFilter2D`、`spatialGradient`、`cornerMinEigenVal`、`dct`、`thresholdWithMask`。

### 批次 3：低频（按需）

`createGeneralizedHough*`（模板形状投票，慢）、`denoise_TVL1`（很慢）、`correctChromaticAberration`、`findCirclesGrid`、`drawMatches`。

## 四、怎么加：四步

### 1. 定参数

在 `backend/src/engine/param.h` 提供的助手里选：

```cpp
mkInt(key, label, min, max, def, type = "int", control = "slider", primary = false, odd = false)
mkFloat(key, label, min, max, def, step = 0.1, primary = false)
mkEnum(key, label, {"a","b"}, "a", primary = false)
mkBool(key, label, def)
```

`primary=true` 的参数会显示在画布节点卡片上（最多放 2 个），其余只在右侧参数面板。

### 2. 写 Node 子类

放到对应分类文件（`ops_shape.h` / `ops_geo.h` / `ops_analysis.h`…）：

```cpp
// ---------- 最小外接矩形 ----------
class MinAreaRectOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"min_area_rect", "最小外接矩形", "形状",
                        {mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkInt("minArea", "最小面积", 10, 50000, 200, "int", "slider", true),
                         mkInt("maxCount", "最多绘制", 1, 50, 10),
                         mkBool("draw", "画框", true)}};
        return i;
    }
    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 200, 10, 50000);
        maxCount_ = pInt(p, "maxCount", 10, 1, 50);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat bin = autoMask(asGray(in), prep_);       // param.h 的掩码助手
        std::vector<std::vector<cv::Point>> cs;
        cv::findContours(bin, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        cv::Mat canvas = asBGR(in);                      // 独立副本，可安全绘制
        json items = json::array();
        int n = 0;
        for (auto& c : cs) {
            if (cv::contourArea(c) < minArea_) continue;
            cv::RotatedRect rr = cv::minAreaRect(c);     // geometry/2d.hpp
            if (draw_) {
                cv::Point2f pts[4];
                rr.points(pts);
                for (int k = 0; k < 4; ++k)
                    cv::line(canvas, pts[k], pts[(k + 1) % 4], accentColor(), 2, cv::LINE_AA);
            }
            items.push_back({{"cx", rr.center.x}, {"cy", rr.center.y},
                             {"w", rr.size.width}, {"h", rr.size.height},
                             {"angle", rr.angle}});
            if (++n >= maxCount_) break;
        }
        out = canvas;
        stats["count"] = n;
        stats["items"] = items;
    }
private:
    std::string prep_ = "otsu";
    int minArea_ = 200, maxCount_ = 10;
    bool draw_ = true;
};
```

### 3. 注册

同文件末尾的 `registerShapeOps(Registry& r)` 里加一行，注册顺序即前端分组内顺序：

```cpp
inline void registerShapeOps(Registry& r) {
    r.add("convex_hull",  [] { return std::make_unique<ConvexHullOp>(); });
    r.add("min_area_rect", [] { return std::make_unique<MinAreaRectOp>(); });   // 新增
}
```

### 4. 重新编译

```bash
cmake --build build --config Release     # 先关掉 Electron，否则 exe 被占用
```

**前端零改动**：`OpPalette` 按 `category` 自动分组，`OpNode` 按 `primary` 渲染滑块/下拉，`ParamPanel` 渲染全部参数，`iconOf` 找不到映射时回落到分类图标。可选项只有一处——想给新算子配专属图标时，在 `frontend/src/opIcons.js` 的 `OP_ICONS` 里加一条。

## 五、必须遵守的约束

| 约束 | 原因 |
|---|---|
| `apply(in, out, stats)` 单入单出 | pipeline 是单链，双输入要改架构 |
| 不引入模型文件 | 项目约定，权重会让仓库膨胀几十 MB |
| 输出类型要与下游匹配 | 曾踩坑：`normalize` 输出 32F 传给 `connectedComponents`（只收 8U），异常被 pipeline 吞掉，表现为"执行成功但 stats 为空" |
| 状态型算子用成员变量 | 帧差/背景建模/光流靠成员跨帧保存，pipeline 编译后对象不重建 |
| `stats` 要有可核对的量 | 图/视频链路看不到返回值，只能靠 `count`/`area`/`maxDist` 这类数字确认执行正确 |

## 六、编译期头文件坑（OpenCV 5.0）

`imgproc.hpp` 不再包含形状与距离函数，必须显式 `#include <opencv2/geometry/2d.hpp>`，否则报"不是 cv 的成员"：

- `contourArea`、`boundingRect`、`getRotationMatrix2D`、`DIST_L2`
- `minAreaRect`、`boxPoints`、`approxPolyDP`、`moments`、`HuMoments`、`matchShapes`、`pointPolygonTest`、`convexityDefects`、`fitLine`、`minEnclosingTriangle`

ArUco 相关要单独 include `opencv2/objdetect/aruco_detector.hpp` 与 `aruco_dictionary.hpp`，`objdetect.hpp` 不带。
