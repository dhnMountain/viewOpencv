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

// ---------- 快速模糊（stackBlur，耗时与核大小无关） ----------
class StackBlurOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"stack_blur", "快速模糊", "滤波",
                        {mkInt("ksize", "核大小", 1, 255, 15, "int", "slider", true)}};
        return i;
    }
    void setParams(const json& p) override {
        ksize_ = oddInt(pInt(p, "ksize", 15, 1, 255), 1, 255);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::stackBlur(in, out, cv::Size(ksize_, ksize_));
        stats["ksize"] = ksize_;
    }
private:
    int ksize_ = 15;
};

// ---------- 平方和滤波（局部能量，纹理/缺陷用） ----------
class SqrBoxOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"sqr_box", "平方和滤波", "滤波",
                        {mkInt("ksize", "核大小", 1, 63, 5, "int", "slider", true, true),
                         mkBool("normalize", "归一化显示", true)}};
        return i;
    }
    void setParams(const json& p) override {
        ksize_ = oddInt(pInt(p, "ksize", 5, 1, 63), 1, 63);
        norm_ = pBool(p, "normalize", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), sq;
        cv::Mat f;
        gray.convertTo(f, CV_32F);
        cv::sqrBoxFilter(f, sq, CV_32F, cv::Size(ksize_, ksize_));
        if (norm_) cv::normalize(sq, out, 0, 255, cv::NORM_MINMAX, CV_8U);
        else sq.convertTo(out, CV_8U);
        double mx = 0;
        cv::minMaxLoc(sq, nullptr, &mx);
        stats["ksize"] = ksize_;
        stats["max"] = mx;
    }
private:
    int ksize_ = 5;
    bool norm_ = true;
};

// ---------- 局部方差（纹理强度图） ----------
class LocalVarianceOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"local_var", "局部方差", "滤波",
                        {mkInt("ksize", "窗口", 3, 31, 7, "int", "slider", true, true),
                         mkFloat("gain", "增益", 0.1, 20.0, 4.0, 0.1, true)}};
        return i;
    }
    void setParams(const json& p) override {
        ksize_ = oddInt(pInt(p, "ksize", 7, 3, 31), 3, 31);
        gain_ = pNum(p, "gain", 4.0, 0.1, 20.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat f;
        asGray(in).convertTo(f, CV_32F);
        const cv::Size k(ksize_, ksize_);
        cv::Mat mean, meanSq, var;
        cv::boxFilter(f, mean, CV_32F, k);
        cv::sqrBoxFilter(f, meanSq, CV_32F, k);
        cv::Mat mean2;
        cv::multiply(mean, mean, mean2);
        cv::subtract(meanSq, mean2, var);          // E[x²] - E[x]²
        cv::Mat vis;
        var.convertTo(vis, CV_8U, gain_);          // 小方差也能看见
        out = vis;
        double mx = 0;
        cv::minMaxLoc(var, nullptr, &mx);
        stats["ksize"] = ksize_;
        stats["maxVar"] = mx;
    }
private:
    int ksize_ = 7;
    double gain_ = 4.0;
};

// ---------- 可分离滤波（1D 核两次卷积） ----------
class SepFilterOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"sep_filter", "可分离滤波", "滤波",
                        {mkEnum("mode", "核类型", {"gaussian", "mean", "edge"}, "gaussian", true),
                         mkInt("ksize", "核大小", 3, 31, 7, "int", "slider", true, true),
                         mkFloat("sigma", "高斯 σ", 0.3, 10.0, 1.5, 0.1),
                         mkFloat("gain", "增益", 0.1, 4.0, 1.0, 0.1)}};
        return i;
    }
    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "gaussian");
        ksize_ = oddInt(pInt(p, "ksize", 7, 3, 31), 3, 31);
        sigma_ = pNum(p, "sigma", 1.5, 0.3, 10.0);
        dx_ = pInt(p, "dx", 1, 0, 2);
        dy_ = pInt(p, "dy", 0, 0, 2);
        gain_ = pNum(p, "gain", 1.0, 0.1, 4.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat kx, ky;
        if (mode_ == "gaussian") {
            kx = cv::getGaussianKernel(ksize_, sigma_, CV_32F);
            ky = kx;
        } else if (mode_ == "edge") {
            kx = (cv::Mat_<float>(1, 3) << -1.f, 0.f, 1.f);   // 一阶差分
            ky = (cv::Mat_<float>(3, 1) << 0.25f, 0.5f, 0.25f); // 纵向平滑
        } else if (mode_ == "deriv") {
            // Sobel 的 ksize 只允许 1/3/5/7，超出会断言
            int dk = std::min(7, ksize_);
            if (dk % 2 == 0) ++dk;
            cv::getDerivKernels(kx, ky, dx_, dy_, dk, true, CV_32F);
        } else {
            kx = cv::Mat::ones(1, ksize_, CV_32F) / ksize_;
            ky = cv::Mat::ones(ksize_, 1, CV_32F) / ksize_;
        }
        cv::Mat res;
        cv::sepFilter2D(asGray(in), res, CV_32F, kx, ky);
        if (mode_ == "edge" || mode_ == "deriv") cv::convertScaleAbs(res, out, gain_);
        else res.convertTo(out, CV_8U, gain_);
        stats["mode"] = mode_;
        stats["ksize"] = ksize_;
        if (mode_ == "deriv") {
            stats["kernelX"] = kx.rows * kx.cols;
            stats["dx"] = dx_;
            stats["dy"] = dy_;
        }
    }
private:
    std::string mode_ = "gaussian";
    int ksize_ = 7, dx_ = 1, dy_ = 0;
    double sigma_ = 1.5, gain_ = 1.0;
};

inline void registerFilterOps(Registry& r) {
    r.add("blur",         [] { return std::make_unique<BlurOp>(); });
    r.add("median",       [] { return std::make_unique<MedianOp>(); });
    r.add("bilateral",    [] { return std::make_unique<BilateralOp>(); });
    r.add("box",          [] { return std::make_unique<BoxFilterOp>(); });
    r.add("gabor",        [] { return std::make_unique<GaborOp>(); });
    r.add("nlmeans",      [] { return std::make_unique<NlMeansOp>(); });
    r.add("pyrmeanshift", [] { return std::make_unique<PyrMeanShiftOp>(); });
    r.add("stack_blur",   [] { return std::make_unique<StackBlurOp>(); });
    r.add("sqr_box",      [] { return std::make_unique<SqrBoxOp>(); });
    r.add("local_var",    [] { return std::make_unique<LocalVarianceOp>(); });
    r.add("sep_filter",   [] { return std::make_unique<SepFilterOp>(); });
}

} // namespace ops
