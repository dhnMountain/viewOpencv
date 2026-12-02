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

// ---------- 空间梯度（Sobel 3x3 的合并输出） ----------
class SpatialGradientOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"spatial_gradient", "空间梯度", "边缘",
                        {mkEnum("mode", "输出", {"magnitude", "x", "y"}, "magnitude", true),
                         mkFloat("gain", "增益", 0.1, 8.0, 1.0, 0.1, true)}};
        return i;
    }
    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "magnitude");
        gain_ = pNum(p, "gain", 1.0, 0.1, 8.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat dx, dy;
        cv::spatialGradient(asGray(in), dx, dy);
        cv::Mat vis;
        if (mode_ == "x") {
            cv::convertScaleAbs(dx, vis, gain_);
        } else if (mode_ == "y") {
            cv::convertScaleAbs(dy, vis, gain_);
        } else {
            // magnitude 只接受 32F/64F，spatialGradient 给的是 16S
            cv::Mat fx, fy, mag;
            dx.convertTo(fx, CV_32F);
            dy.convertTo(fy, CV_32F);
            cv::magnitude(fx, fy, mag);
            mag.convertTo(vis, CV_8U, gain_);
        }
        out = vis;
        double mx = 0;
        cv::minMaxLoc(vis, nullptr, &mx);
        stats["max"] = mx;
    }
private:
    std::string mode_ = "magnitude";
    double gain_ = 1.0;
};

// ---------- 角点特征值与方向 ----------
class CornerEigenVecOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"corner_eigen_vec", "角点特征向量", "边缘",
                        {mkInt("blockSize", "窗口", 3, 31, 5, "int", "slider", true, true),
                         mkInt("ksize", "Sobel 核", 3, 7, 3),
                         mkFloat("threshold", "方向线阈值", 0.0, 1.0, 0.08, 0.01, true),
                         mkInt("maxLines", "最多方向线", 10, 800, 200),
                         mkBool("heatmap", "伪彩显示", true)}};
        return i;
    }
    void setParams(const json& p) override {
        blockSize_ = oddInt(pInt(p, "blockSize", 5, 3, 31), 3, 31);
        ksize_ = oddInt(pInt(p, "ksize", 3, 3, 7), 3, 7);
        threshold_ = pNum(p, "threshold", 0.08, 0.0, 1.0);
        maxLines_ = pInt(p, "maxLines", 200, 10, 800);
        heat_ = pBool(p, "heatmap", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat eig;
        cv::cornerEigenValsAndVecs(asGray(in), eig, blockSize_, ksize_);
        std::vector<cv::Mat> ch(6);
        cv::split(eig, ch);

        double mx = 0;
        cv::minMaxLoc(ch[1], nullptr, &mx);      // λ2 即角点响应
        cv::Mat norm;
        if (mx > 0) ch[1].convertTo(norm, CV_8U, 255.0 / mx);
        else norm = cv::Mat::zeros(eig.size(), CV_8U);

        cv::Mat canvas;
        if (heat_) cv::applyColorMap(norm, canvas, cv::COLORMAP_PLASMA);
        else cv::cvtColor(norm, canvas, cv::COLOR_GRAY2BGR);

        int drawn = 0;
        const int step = std::max(1, std::min(eig.rows, eig.cols) / 240);
        const float thr = static_cast<float>(mx * threshold_);
        for (int y = step; y < eig.rows - step && drawn < maxLines_; y += step) {
            for (int x = step; x < eig.cols - step && drawn < maxLines_; x += step) {
                if (ch[1].at<float>(y, x) < thr) continue;
                const float vx = ch[2].at<float>(y, x), vy = ch[3].at<float>(y, x);
                const float len = 8.f;
                cv::line(canvas, cv::Point(cvRound(x - vx * len), cvRound(y - vy * len)),
                         cv::Point(cvRound(x + vx * len), cvRound(y + vy * len)),
                         cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
                ++drawn;
            }
        }
        out = canvas;
        stats["lines"] = drawn;
        stats["maxResponse"] = mx;
    }
private:
    int blockSize_ = 5, ksize_ = 3, maxLines_ = 200;
    double threshold_ = 0.08;
    bool heat_ = true;
};

// ---------- 预角点响应 ----------
class PreCornerOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"pre_corner", "预角点响应", "边缘",
                        {mkInt("ksize", "Sobel 核", 3, 7, 3, "int", "slider", true, true),
                         mkBool("heatmap", "伪彩显示", true)}};
        return i;
    }
    void setParams(const json& p) override {
        ksize_ = oddInt(pInt(p, "ksize", 3, 3, 7), 3, 7);
        heat_ = pBool(p, "heatmap", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat resp;
        cv::preCornerDetect(asGray(in), resp, ksize_);
        double mx = 0;
        cv::minMaxLoc(resp, nullptr, &mx);
        cv::Mat norm;
        if (mx > 0) resp.convertTo(norm, CV_8U, 255.0 / mx);
        else norm = cv::Mat::zeros(resp.size(), CV_8U);
        if (heat_) cv::applyColorMap(norm, out, cv::COLORMAP_JET);
        else out = norm;
        stats["maxResponse"] = mx;
    }
private:
    int ksize_ = 3;
    bool heat_ = true;
};

inline void registerEdgeOps(Registry& r) {
    r.add("sobel",     [] { return std::make_unique<SobelOp>(); });
    r.add("laplacian", [] { return std::make_unique<LaplacianOp>(); });
    r.add("scharr",    [] { return std::make_unique<ScharrOp>(); });
    r.add("lsd",       [] { return std::make_unique<LsdOp>(); });
    r.add("spatial_gradient", [] { return std::make_unique<SpatialGradientOp>(); });
    r.add("corner_eigen_vec", [] { return std::make_unique<CornerEigenVecOp>(); });
    r.add("pre_corner",       [] { return std::make_unique<PreCornerOp>(); });
}

} // namespace ops
