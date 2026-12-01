#pragma once
#include "param.h"

#include <opencv2/imgproc.hpp>

namespace ops {

// ==================== 边缘 ====================

// ---------- Sobel 梯度 ----------
class SobelOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"sobel", "Sobel 梯度", "边缘",
                        {mkEnum("order", "方向", {"magnitude", "x", "y"}, "magnitude", true),
                         mkInt("ksize", "核大小", 1, 31, 3, "int", "slider", false, true),
                         mkFloat("scale", "增益", 0.1, 5.0, 1.0, 0.1)}};
        return i;
    }
    void setParams(const json& p) override {
        order_ = pStr(p, "order", "magnitude");
        ksize_ = oddInt(pInt(p, "ksize", 3, 1, 31), 1, 31);
        scale_ = pNum(p, "scale", 1.0, 0.1, 5.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in);
        if (order_ == "x" || order_ == "y") {
            cv::Mat g;
            cv::Sobel(gray, g, CV_16S, order_ == "x" ? 1 : 0, order_ == "y" ? 1 : 0,
                      ksize_, scale_);
            cv::convertScaleAbs(g, out);
        } else {
            cv::Mat gx, gy, ax, ay;
            cv::Sobel(gray, gx, CV_16S, 1, 0, ksize_, scale_);
            cv::Sobel(gray, gy, CV_16S, 0, 1, ksize_, scale_);
            cv::convertScaleAbs(gx, ax);
            cv::convertScaleAbs(gy, ay);
            cv::addWeighted(ax, 0.5, ay, 0.5, 0.0, out);
        }
        stats["order"] = order_;
    }
private:
    std::string order_ = "magnitude";
    int ksize_ = 3;
    double scale_ = 1.0;
};

// ---------- 拉普拉斯 ----------
class LaplacianOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"laplacian", "拉普拉斯", "边缘",
                        {mkInt("ksize", "核大小", 1, 31, 3, "int", "slider", true, true),
                         mkFloat("scale", "增益", 0.1, 5.0, 1.0, 0.1)}};
        return i;
    }
    void setParams(const json& p) override {
        ksize_ = oddInt(pInt(p, "ksize", 3, 1, 31), 1, 31);
        scale_ = pNum(p, "scale", 1.0, 0.1, 5.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), g;
        cv::Laplacian(gray, g, CV_16S, ksize_, scale_);
        cv::convertScaleAbs(g, out);
        stats["ksize"] = ksize_;
    }
private:
    int ksize_ = 3;
    double scale_ = 1.0;
};

// ---------- Scharr 梯度 ----------
class ScharrOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"scharr", "Scharr 梯度", "边缘",
                        {mkEnum("order", "方向", {"magnitude", "x", "y"}, "magnitude", true)}};
        return i;
    }
    void setParams(const json& p) override { order_ = pStr(p, "order", "magnitude"); }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in);
        if (order_ == "x" || order_ == "y") {
            cv::Mat g;
            cv::Scharr(gray, g, CV_16S, order_ == "x" ? 1 : 0, order_ == "y" ? 1 : 0);
            cv::convertScaleAbs(g, out);
        } else {
            cv::Mat gx, gy, ax, ay;
            cv::Scharr(gray, gx, CV_16S, 1, 0);
            cv::Scharr(gray, gy, CV_16S, 0, 1);
            cv::convertScaleAbs(gx, ax);
            cv::convertScaleAbs(gy, ay);
            cv::addWeighted(ax, 0.5, ay, 0.5, 0.0, out);
        }
        stats["order"] = order_;
    }
private:
    std::string order_ = "magnitude";
};

// ---------- 线段检测（LSD） ----------
class LsdOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"lsd", "线段检测", "边缘",
                        {mkFloat("minLength", "最短长度", 0.0, 200.0, 20.0, 1.0, true),
                         mkBool("draw", "画线", true)}};
        return i;
    }
    void setParams(const json& p) override {
        minLength_ = pNum(p, "minLength", 20.0, 0.0, 200.0);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        if (!lsd_) lsd_ = cv::createLineSegmentDetector(cv::LSD_REFINE_STD);
        cv::Mat gray = asGray(in);
        std::vector<cv::Vec4f> lines;
        lsd_->detect(gray, lines);

        cv::Mat canvas = asBGR(in);
        int drawn = 0;
        for (const auto& l : lines) {
            cv::Point2f a(l[0], l[1]), b(l[2], l[3]);
            if (cv::norm(b - a) < minLength_) continue;
            if (draw_) cv::line(canvas, a, b, accentColor(), 2, cv::LINE_AA);
            ++drawn;
        }
        out = canvas;
        stats["count"] = drawn;
    }
private:
    double minLength_ = 20.0;
    bool draw_ = true;
    cv::Ptr<cv::LineSegmentDetector> lsd_;
};

inline void registerEdgeOps(Registry& r) {
    r.add("sobel",     [] { return std::make_unique<SobelOp>(); });
    r.add("laplacian", [] { return std::make_unique<LaplacianOp>(); });
    r.add("scharr",    [] { return std::make_unique<ScharrOp>(); });
    r.add("lsd",       [] { return std::make_unique<LsdOp>(); });
}

} // namespace ops
