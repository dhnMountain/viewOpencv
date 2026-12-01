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
                         mkInt("thickness", "线宽", 1, 8, 2)}};
        return i;
    }
    void setParams(const json& p) override {
        text_ = pStr(p, "text", "HELLO");
        x_ = pInt(p, "x", 5, 0, 100);
        y_ = pInt(p, "y", 15, 0, 100);
        scale_ = pNum(p, "scale", 1.0, 0.3, 5.0);
        color_ = pStr(p, "color", "green");
        thickness_ = pInt(p, "thickness", 2, 1, 8);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat canvas = asBGR(in);
        cv::Point org(canvas.cols * x_ / 100, canvas.rows * y_ / 100);
        cv::putText(canvas, text_, org, cv::FONT_HERSHEY_SIMPLEX, scale_,
                    namedColor(color_), thickness_, cv::LINE_AA);
        out = canvas;
        stats["text"] = text_;
    }

private:
    std::string text_ = "HELLO", color_ = "green";
    int x_ = 5, y_ = 15, thickness_ = 2;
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
                         mkInt("thickness", "线宽", 1, 10, 2)}};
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
            cv::ellipse(canvas, p1, axes, 0, 0, 360, c, thickness_, cv::LINE_AA);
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
};

inline void registerDrawOps(Registry& r) {
    r.add("draw_text",  [] { return std::make_unique<DrawTextOp>(); });
    r.add("draw_shape", [] { return std::make_unique<DrawShapeOp>(); });
}

} // namespace ops
