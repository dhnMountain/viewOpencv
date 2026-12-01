#pragma once
#include "param.h"

#include <opencv2/geometry/2d.hpp>   // OpenCV 5: convexHull / minEnclosingCircle / fitEllipse
#include <opencv2/imgproc.hpp>

namespace ops {

// ==================== 形状分析 ====================

// 提取外轮廓（三种算子共用）
inline std::vector<std::vector<cv::Point>> shapeContours(const cv::Mat& gray,
                                                        const std::string& prep) {
    cv::Mat bin;
    if (prep == "canny") cv::Canny(gray, bin, 50, 150);
    else cv::threshold(gray, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    return contours;
}

// ---------- 凸包 ----------
class ConvexHullOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"convex_hull", "凸包", "形状",
                        {mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkInt("minArea", "最小面积", 0, 200000, 100, "int", "slider", true),
                         mkInt("maxCount", "最多绘制", 1, 200, 20)}};
        return i;
    }
    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 100, 0, 200000);
        maxCount_ = pInt(p, "maxCount", 20, 1, 200);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        cv::Mat canvas = asBGR(in);
        int drawn = 0;
        for (const auto& c : contours) {
            if (cv::contourArea(c) < minArea_) continue;
            if (drawn >= maxCount_) break;
            std::vector<cv::Point> hull;
            cv::convexHull(c, hull);
            cv::polylines(canvas, hull, true, accentColor(), 2, cv::LINE_AA);
            ++drawn;
        }
        out = canvas;
        stats["count"] = drawn;
    }
private:
    std::string prep_ = "otsu";
    int minArea_ = 100, maxCount_ = 20;
};

// ---------- 最小外接圆 ----------
class MinCircleOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"min_circle", "最小外接圆", "形状",
                        {mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkInt("minArea", "最小面积", 0, 200000, 100, "int", "slider", true),
                         mkInt("maxCount", "最多绘制", 1, 200, 20)}};
        return i;
    }
    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 100, 0, 200000);
        maxCount_ = pInt(p, "maxCount", 20, 1, 200);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        cv::Mat canvas = asBGR(in);
        int drawn = 0;
        double maxR = 0;
        for (const auto& c : contours) {
            if (cv::contourArea(c) < minArea_) continue;
            if (drawn >= maxCount_) break;
            cv::Point2f center;
            float radius = 0;
            cv::minEnclosingCircle(c, center, radius);
            maxR = std::max(maxR, static_cast<double>(radius));
            cv::circle(canvas, center, static_cast<int>(radius), accentColor(), 2, cv::LINE_AA);
            cv::circle(canvas, center, 2, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
            drawTag(canvas, cv::Point(static_cast<int>(center.x), static_cast<int>(center.y) - 6),
                    fmtNum(radius, 1));
            ++drawn;
        }
        out = canvas;
        stats["count"] = drawn;
        stats["maxRadius"] = maxR;
    }
private:
    std::string prep_ = "otsu";
    int minArea_ = 100, maxCount_ = 20;
};

// ---------- 拟合椭圆 ----------
class FitEllipseOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"fit_ellipse", "拟合椭圆", "形状",
                        {mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkInt("minArea", "最小面积", 0, 200000, 200, "int", "slider", true),
                         mkInt("maxCount", "最多绘制", 1, 200, 20)}};
        return i;
    }
    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 200, 0, 200000);
        maxCount_ = pInt(p, "maxCount", 20, 1, 200);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        cv::Mat canvas = asBGR(in);
        int drawn = 0;
        for (const auto& c : contours) {
            if (cv::contourArea(c) < minArea_) continue;
            if (c.size() < 5) continue;          // fitEllipse 至少需要 5 个点
            if (drawn >= maxCount_) break;
            cv::RotatedRect e = cv::fitEllipse(c);
            cv::ellipse(canvas, e, accentColor(), 2, cv::LINE_AA);
            drawTag(canvas, cv::Point(static_cast<int>(e.center.x), static_cast<int>(e.center.y)),
                    fmtNum(e.size.width, 0) + "x" + fmtNum(e.size.height, 0));
            ++drawn;
        }
        out = canvas;
        stats["count"] = drawn;
    }
private:
    std::string prep_ = "otsu";
    int minArea_ = 200, maxCount_ = 20;
};

inline void registerShapeOps(Registry& r) {
    r.add("convex_hull", [] { return std::make_unique<ConvexHullOp>(); });
    r.add("min_circle",  [] { return std::make_unique<MinCircleOp>(); });
    r.add("fit_ellipse", [] { return std::make_unique<FitEllipseOp>(); });
}

} // namespace ops
