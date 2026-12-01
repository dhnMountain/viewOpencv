#pragma once
#include "param.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>

namespace ops {

// ==================== 滤波 ====================

// ---------- 均值模糊 ----------
class BlurOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"blur", "均值模糊", "滤波",
                        {mkInt("ksize", "核大小", 1, 63, 5, "int", "slider", true, true)}};
        return i;
    }
    void setParams(const json& p) override {
        ksize_ = oddInt(pInt(p, "ksize", 5, 1, 63), 1, 63);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::blur(in, out, cv::Size(ksize_, ksize_));
        stats["ksize"] = ksize_;
    }
private:
    int ksize_ = 5;
};

// ---------- 中值滤波 ----------
class MedianOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"median", "中值滤波", "滤波",
                        {mkInt("ksize", "核大小", 3, 31, 5, "int", "slider", true, true)}};
        return i;
    }
    void setParams(const json& p) override {
        ksize_ = oddInt(pInt(p, "ksize", 5, 3, 31), 3, 31);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::medianBlur(in, out, ksize_);
        stats["ksize"] = ksize_;
    }
private:
    int ksize_ = 5;
};

// ---------- 双边滤波 ----------
class BilateralOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"bilateral", "双边滤波", "滤波",
                        {mkInt("d", "邻域直径", 1, 31, 9, "int", "slider", true),
                         mkFloat("sigmaColor", "颜色 σ", 1.0, 150.0, 75.0, 1.0, true),
                         mkFloat("sigmaSpace", "空间 σ", 1.0, 150.0, 75.0, 1.0)}};
        return i;
    }
    void setParams(const json& p) override {
        d_ = pInt(p, "d", 9, 1, 31);
        sigmaColor_ = pNum(p, "sigmaColor", 75.0, 1.0, 150.0);
        sigmaSpace_ = pNum(p, "sigmaSpace", 75.0, 1.0, 150.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        // bilateralFilter 仅接受 8UC1 / 8UC3
        cv::Mat src = in.channels() == 3 ? in : asBGR(in);
        cv::bilateralFilter(src, out, d_, sigmaColor_, sigmaSpace_);
        stats["d"] = d_;
    }
private:
    int d_ = 9;
    double sigmaColor_ = 75.0, sigmaSpace_ = 75.0;
};

// ---------- 方框滤波 ----------
class BoxFilterOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"box", "方框滤波", "滤波",
                        {mkInt("ksize", "核大小", 1, 63, 5, "int", "slider", true, true),
                         mkBool("normalize", "归一化", true)}};
        return i;
    }
    void setParams(const json& p) override {
        ksize_ = oddInt(pInt(p, "ksize", 5, 1, 63), 1, 63);
        normalize_ = pBool(p, "normalize", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::boxFilter(in, out, -1, cv::Size(ksize_, ksize_), cv::Point(-1, -1), normalize_);
        stats["ksize"] = ksize_;
    }
private:
    int ksize_ = 5;
    bool normalize_ = true;
};

// ---------- Gabor 纹理 ----------
class GaborOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"gabor", "Gabor 纹理", "滤波",
                        {mkInt("ksize", "核大小", 3, 63, 21, "int", "slider", true, true),
                         mkFloat("theta", "方向 °", 0.0, 180.0, 0.0, 5.0, true),
                         mkFloat("sigma", "σ", 1.0, 20.0, 5.0, 0.5),
                         mkFloat("lambda", "波长", 2.0, 50.0, 10.0, 0.5),
                         mkFloat("gamma", "长宽比", 0.1, 2.0, 0.5, 0.05)}};
        return i;
    }
    void setParams(const json& p) override {
        ksize_ = oddInt(pInt(p, "ksize", 21, 3, 63), 3, 63);
        theta_ = pNum(p, "theta", 0.0, 0.0, 180.0);
        sigma_ = pNum(p, "sigma", 5.0, 1.0, 20.0);
        lambda_ = pNum(p, "lambda", 10.0, 2.0, 50.0);
        gamma_ = pNum(p, "gamma", 0.5, 0.1, 2.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in);
        cv::Mat kernel = cv::getGaborKernel(
            cv::Size(ksize_, ksize_), sigma_, theta_ * CV_PI / 180.0, lambda_, gamma_, 0.0,
            CV_32F);
        cv::Mat resp;
        cv::filter2D(gray, resp, CV_32F, kernel);
        cv::convertScaleAbs(resp, out);
        stats["theta"] = theta_;
    }
private:
    int ksize_ = 21;
    double theta_ = 0.0, sigma_ = 5.0, lambda_ = 10.0, gamma_ = 0.5;
};

// ---------- 非局部均值去噪 ----------
class NlMeansOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"nlmeans", "非局部去噪", "滤波",
                        {mkFloat("h", "强度", 1.0, 30.0, 3.0, 0.5, true),
                         mkInt("template", "模板窗", 3, 15, 7, "int", "slider", false, true),
                         mkInt("search", "搜索窗", 5, 35, 21, "int", "slider", false, true)}};
        return i;
    }
    void setParams(const json& p) override {
        h_ = pNum(p, "h", 3.0, 1.0, 30.0);
        template_ = oddInt(pInt(p, "template", 7, 3, 15), 3, 15);
        search_ = oddInt(pInt(p, "search", 21, 5, 35), 5, 35);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        if (in.channels() == 1) {
            cv::fastNlMeansDenoising(in, out, static_cast<float>(h_), template_, search_);
        } else {
            cv::Mat bgr = asBGR(in);
            cv::fastNlMeansDenoisingColored(bgr, out, static_cast<float>(h_),
                                            static_cast<float>(h_), template_, search_);
        }
        stats["h"] = h_;
    }
private:
    double h_ = 3.0;
    int template_ = 7, search_ = 21;
};

// ---------- 均值漂移平滑 ----------
class PyrMeanShiftOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"pyrmeanshift", "均值漂移", "滤波",
                        {mkFloat("sp", "空间半径", 1.0, 50.0, 10.0, 1.0, true),
                         mkFloat("sr", "色值半径", 1.0, 100.0, 30.0, 1.0, true)}};
        return i;
    }
    void setParams(const json& p) override {
        sp_ = pNum(p, "sp", 10.0, 1.0, 50.0);
        sr_ = pNum(p, "sr", 30.0, 1.0, 100.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat bgr = asBGR(in);
        cv::pyrMeanShiftFiltering(bgr, out, sp_, sr_);
        stats["sp"] = sp_;
    }
private:
    double sp_ = 10.0, sr_ = 30.0;
};

inline void registerFilterOps(Registry& r) {
    r.add("blur",         [] { return std::make_unique<BlurOp>(); });
    r.add("median",       [] { return std::make_unique<MedianOp>(); });
    r.add("bilateral",    [] { return std::make_unique<BilateralOp>(); });
    r.add("box",          [] { return std::make_unique<BoxFilterOp>(); });
    r.add("gabor",        [] { return std::make_unique<GaborOp>(); });
    r.add("nlmeans",      [] { return std::make_unique<NlMeansOp>(); });
    r.add("pyrmeanshift", [] { return std::make_unique<PyrMeanShiftOp>(); });
}

} // namespace ops
