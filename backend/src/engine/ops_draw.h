#pragma once
#include "param.h"

#include <opencv2/imgproc.hpp>

namespace ops {

// ==================== 绘制 ====================

inline cv::Scalar namedColor(const std::string& n) {
    if (n == "red") return cv::Scalar(0, 0, 255);
    if (n == "blue") return cv::Scalar(255, 0, 0);
    if (n == "white") return cv::Scalar(255, 255, 255);
    if (n == "black") return cv::Scalar(0, 0, 0);
    if (n == "yellow") return cv::Scalar(0, 255, 255);
    if (n == "cyan") return cv::Scalar(255, 255, 0);
    if (n == "magenta") return cv::Scalar(255, 0, 255);
    return accentColor();
}

// ---------- 文字标注 ----------
class DrawTextOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"draw_text", "文字标注", "绘制",
                        {mkStr("text", "文字", "HELLO", true),
                         mkInt("x", "X %", 0, 100, 5, "int", "slider", true),
                         mkInt("y", "Y %", 0, 100, 15, "int", "slider", true),
                         mkFloat("scale", "字号", 0.3, 5.0, 1.0, 0.1),
                         mkEnum("color", "颜色",
                                {"green", "red", "blue", "white", "yellow", "cyan", "magenta", "black"},
                                "green"),
                         mkInt("thickness", "线宽", 1, 8, 2),
                         mkBool("byHeight", "按像素高度定字号", false),
                         mkInt("height", "像素高度", 8, 200, 28)}};
        return i;
    }
    void setParams(const json& p) override {
        text_ = pStr(p, "text", "HELLO");
        x_ = pInt(p, "x", 5, 0, 100);
        y_ = pInt(p, "y", 15, 0, 100);
        scale_ = pNum(p, "scale", 1.0, 0.3, 5.0);
        color_ = pStr(p, "color", "green");
        thickness_ = pInt(p, "thickness", 2, 1, 8);
        byHeight_ = pBool(p, "byHeight", false);
        height_ = pInt(p, "height", 28, 8, 200);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat canvas = asBGR(in);
        cv::Point org(canvas.cols * x_ / 100, canvas.rows * y_ / 100);
        // 按像素高度反推字号：比手调 scale 直观，也避免不同字号看起来一样大
        const double scale = byHeight_
            ? cv::getFontScaleFromHeight(cv::FONT_HERSHEY_SIMPLEX, height_, thickness_)
            : scale_;
        cv::putText(canvas, text_, org, cv::FONT_HERSHEY_SIMPLEX, scale,
                    namedColor(color_), thickness_, cv::LINE_AA);
        out = canvas;
        stats["text"] = text_;
        stats["scaleUsed"] = scale;
    }

private:
    std::string text_ = "HELLO", color_ = "green";
    int x_ = 5, y_ = 15, thickness_ = 2, height_ = 28;
    bool byHeight_ = false;
    double scale_ = 1.0;
};

// ---------- 形状标注 ----------
class DrawShapeOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"draw_shape", "形状标注", "绘制",
                        {mkEnum("shape", "形状", {"rect", "circle", "line", "ellipse", "arrow"},
                                "rect", true),
                         mkInt("x1", "起点 X %", 0, 100, 20, "int", "slider", true),
                         mkInt("y1", "起点 Y %", 0, 100, 20, "int", "slider", true),
                         mkInt("x2", "终点 X %", 0, 100, 60),
                         mkInt("y2", "终点 Y %", 0, 100, 60),
                         mkEnum("color", "颜色",
                                {"green", "red", "blue", "white", "yellow", "cyan", "magenta", "black"},
                                "green"),
                         mkInt("thickness", "线宽", 1, 10, 2),
                         mkBool("smooth", "椭圆多边形逼近", true)}};
        return i;
    }
    void setParams(const json& p) override {
        shape_ = pStr(p, "shape", "rect");
        x1_ = pInt(p, "x1", 20, 0, 100);
        y1_ = pInt(p, "y1", 20, 0, 100);
        x2_ = pInt(p, "x2", 60, 0, 100);
        y2_ = pInt(p, "y2", 60, 0, 100);
        color_ = pStr(p, "color", "green");
        thickness_ = pInt(p, "thickness", 2, 1, 10);
        smooth_ = pBool(p, "smooth", true);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat canvas = asBGR(in);
        cv::Point p1(canvas.cols * x1_ / 100, canvas.rows * y1_ / 100);
        cv::Point p2(canvas.cols * x2_ / 100, canvas.rows * y2_ / 100);
        cv::Scalar c = namedColor(color_);

        if (shape_ == "circle") {
            int radius = std::max(1, static_cast<int>(cv::norm(p2 - p1)));
            cv::circle(canvas, p1, radius, c, thickness_, cv::LINE_AA);
        } else if (shape_ == "line") {
            cv::line(canvas, p1, p2, c, thickness_, cv::LINE_AA);
        } else if (shape_ == "ellipse") {
            cv::Size axes(std::max(1, std::abs(p2.x - p1.x)), std::max(1, std::abs(p2.y - p1.y)));
            if (smooth_) {
                // 多边形逼近：把椭圆离散成折线，抗锯齿更稳，也便于后续取顶点
                std::vector<cv::Point> poly;
                cv::ellipse2Poly(p1, axes, 0, 0, 360, 6, poly);
                cv::polylines(canvas, poly, false, c, thickness_, cv::LINE_AA);
            } else {
                cv::ellipse(canvas, p1, axes, 0, 0, 360, c, thickness_, cv::LINE_AA);
            }
        } else if (shape_ == "arrow") {
            cv::arrowedLine(canvas, p1, p2, c, thickness_, cv::LINE_AA);
        } else {
            cv::rectangle(canvas, p1, p2, c, thickness_, cv::LINE_AA);
        }
        out = canvas;
        stats["shape"] = shape_;
    }

private:
    std::string shape_ = "rect", color_ = "green";
    int x1_ = 20, y1_ = 20, x2_ = 60, y2_ = 60, thickness_ = 2;
    bool smooth_ = true;
};

// ---------- 标记点 ----------
class DrawMarkerOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"draw_marker", "标记点", "绘制",
                        {mkInt("x", "X %", 0, 100, 50, "int", "slider", true),
                         mkInt("y", "Y %", 0, 100, 50, "int", "slider", true),
                         mkEnum("style", "样式", {"cross", "tilted", "star", "diamond", "square"},
                                "cross", true),
                         mkInt("size", "尺寸", 4, 100, 20),
                         mkEnum("color", "颜色",
                                {"green", "red", "blue", "white", "yellow", "cyan", "magenta", "black"},
                                "red"),
                         mkInt("thickness", "线宽", 1, 10, 2)}};
        return i;
    }
    void setParams(const json& p) override {
        x_ = pInt(p, "x", 50, 0, 100);
        y_ = pInt(p, "y", 50, 0, 100);
        style_ = pStr(p, "style", "cross");
        size_ = pInt(p, "size", 20, 4, 100);
        color_ = pStr(p, "color", "red");
        thickness_ = pInt(p, "thickness", 2, 1, 10);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        const int type = style_ == "tilted"  ? cv::MARKER_TILTED_CROSS
                       : style_ == "star"    ? cv::MARKER_STAR
                       : style_ == "diamond" ? cv::MARKER_DIAMOND
                       : style_ == "square"  ? cv::MARKER_SQUARE
                                             : cv::MARKER_CROSS;
        cv::Mat canvas = asBGR(in);
        const cv::Point p(canvas.cols * x_ / 100, canvas.rows * y_ / 100);
        cv::drawMarker(canvas, p, namedColor(color_), type, size_, thickness_, cv::LINE_AA);
        out = canvas;
        stats["x"] = p.x;
        stats["y"] = p.y;
    }
private:
    int x_ = 50, y_ = 50, size_ = 20, thickness_ = 2;
    std::string style_ = "cross", color_ = "red";
};

inline void registerDrawOps(Registry& r) {
    r.add("draw_text",   [] { return std::make_unique<DrawTextOp>(); });
    r.add("draw_shape",  [] { return std::make_unique<DrawShapeOp>(); });
    r.add("draw_marker", [] { return std::make_unique<DrawMarkerOp>(); });
}

} // namespace ops
