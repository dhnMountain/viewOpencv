#pragma once
#include "param.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>

#include <cstdlib>

namespace ops {

// ==================== 色彩 ====================

// ---------- 色彩空间转换 ----------
class CvtColorOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"cvt_color", "色彩空间转换", "色彩",
                        {mkEnum("space", "目标空间", {"hsv", "lab", "ycrcb", "gray"}, "hsv", true)}};
        return i;
    }
    void setParams(const json& p) override { space_ = pStr(p, "space", "hsv"); }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat bgr;
        if (in.channels() == 1) cv::cvtColor(in, bgr, cv::COLOR_GRAY2BGR);
        else if (in.channels() == 4) cv::cvtColor(in, bgr, cv::COLOR_BGRA2BGR);
        else bgr = in;

        if (space_ == "gray") cv::cvtColor(bgr, out, cv::COLOR_BGR2GRAY);
        else if (space_ == "lab") cv::cvtColor(bgr, out, cv::COLOR_BGR2Lab);
        else if (space_ == "ycrcb") cv::cvtColor(bgr, out, cv::COLOR_BGR2YCrCb);
        else cv::cvtColor(bgr, out, cv::COLOR_BGR2HSV);

        stats["space"] = space_;
        stats["channels"] = out.channels();
    }

private:
    std::string space_ = "hsv";
};

// ---------- 通道提取 ----------
class ChannelOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"channel", "通道提取", "色彩",
                        {mkEnum("space", "空间", {"bgr", "hsv", "lab"}, "hsv", true),
                         mkEnum("idx", "通道", {"1", "2", "3"}, "1", true)}};
        return i;
    }
    void setParams(const json& p) override {
        space_ = pStr(p, "space", "hsv");
        index_ = std::clamp(std::atoi(pStr(p, "idx", "1").c_str()), 1, 3) - 1;
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        if (in.channels() == 1) {
            out = in;
            stats["channel"] = 1;
            return;
        }
        cv::Mat src;
        if (in.channels() == 4) cv::cvtColor(in, src, cv::COLOR_BGRA2BGR);
        else src = in;

        int code = cv::COLOR_BGR2HSV;
        if (space_ == "lab") code = cv::COLOR_BGR2Lab;
        else if (space_ == "bgr") code = -1;

        cv::Mat conv = src;
        if (code != -1) cv::cvtColor(src, conv, code);
        cv::extractChannel(conv, out, index_);
        stats["space"] = space_;
        stats["channel"] = index_ + 1;
    }

private:
    std::string space_ = "hsv";
    int index_ = 0;
};

// ==================== 增强 ====================

// ---------- 伽马校正 ----------
class GammaOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"gamma", "伽马校正", "增强",
                        {mkFloat("gamma", "γ", 0.1, 5.0, 1.0, 0.05, true)}};
        return i;
    }
    void setParams(const json& p) override { gamma_ = pNum(p, "gamma", 1.0, 0.1, 5.0); }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat src;
        if (in.depth() != CV_8U) in.convertTo(src, CV_8U);
        else src = in;

        cv::Mat lut(1, 256, CV_8U);
        for (int i = 0; i < 256; ++i) {
            lut.at<uchar>(i) = cv::saturate_cast<uchar>(
                std::pow(i / 255.0, gamma_) * 255.0);
        }
        cv::LUT(src, lut, out);
        stats["gamma"] = gamma_;
    }

private:
    double gamma_ = 1.0;
};

// ---------- 直方图均衡 ----------
class EqualizeOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"equalize", "直方图均衡", "增强",
                        {mkEnum("mode", "方式", {"clahe", "global"}, "clahe", true),
                         mkFloat("clip", "CLAHE 限幅", 1.0, 10.0, 2.0, 0.5, true),
                         mkInt("tile", "网格数", 2, 16, 8)}};
        return i;
    }
    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "clahe");
        clip_ = pNum(p, "clip", 2.0, 1.0, 10.0);
        tile_ = pInt(p, "tile", 8, 2, 16);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto enhance = [&](const cv::Mat& src, cv::Mat& dst) {
            if (mode_ == "global") {
                cv::equalizeHist(src, dst);
            } else {
                auto clahe = cv::createCLAHE(clip_, cv::Size(tile_, tile_));
                clahe->apply(src, dst);
            }
        };

        if (in.channels() == 1) {
            enhance(in, out);
        } else {
            // 彩色：只处理亮度通道，保持色调
            cv::Mat bgr;
            if (in.channels() == 4) cv::cvtColor(in, bgr, cv::COLOR_BGRA2BGR);
            else bgr = in;
            cv::Mat ycc;
            cv::cvtColor(bgr, ycc, cv::COLOR_BGR2YCrCb);
            std::vector<cv::Mat> ch;
            cv::split(ycc, ch);
            enhance(ch[0], ch[0]);
            cv::merge(ch, ycc);
            cv::cvtColor(ycc, out, cv::COLOR_YCrCb2BGR);
        }
        stats["mode"] = mode_;
    }

private:
    std::string mode_ = "clahe";
    double clip_ = 2.0;
    int tile_ = 8;
};

// ---------- 亮度与对比度 ----------
class BrightnessOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"brightness", "亮度对比度", "增强",
                        {mkFloat("alpha", "对比度", 0.2, 3.0, 1.0, 0.05, true),
                         mkInt("beta", "亮度", -100, 100, 0, "int", "slider", true)}};
        return i;
    }
    void setParams(const json& p) override {
        alpha_ = pNum(p, "alpha", 1.0, 0.2, 3.0);
        beta_ = pInt(p, "beta", 0, -100, 100);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        // convertTo 会按目标类型自动饱和，不会溢出
        in.convertTo(out, -1, alpha_, beta_);
        stats["alpha"] = alpha_;
        stats["beta"] = beta_;
    }

private:
    double alpha_ = 1.0;
    int beta_ = 0;
};

// ---------- 锐化（USM） ----------
class SharpenOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"sharpen", "锐化", "增强",
                        {mkFloat("amount", "强度", 0.0, 3.0, 0.8, 0.05, true),
                         mkInt("ksize", "半径", 1, 15, 3, "int", "slider", false, true)}};
        return i;
    }
    void setParams(const json& p) override {
        amount_ = pNum(p, "amount", 0.8, 0.0, 3.0);
        ksize_ = oddInt(pInt(p, "ksize", 3, 1, 15), 1, 15);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat blur;
        cv::GaussianBlur(in, blur, cv::Size(ksize_, ksize_), 0);
        // out = in + amount * (in - blur)
        cv::addWeighted(in, 1.0 + amount_, blur, -amount_, 0.0, out);
        stats["amount"] = amount_;
    }

private:
    double amount_ = 0.8;
    int ksize_ = 3;
};

// ---------- 伪彩色 ----------
class ColorMapOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"colormap", "伪彩色", "色彩",
                        {mkEnum("map", "配色",
                                {"jet", "turbo", "viridis", "inferno", "magma", "plasma",
                                 "rainbow", "ocean", "hot", "deepgreen"},
                                "jet", true)}};
        return i;
    }
    void setParams(const json& p) override { map_ = pStr(p, "map", "jet"); }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        int id = cv::COLORMAP_JET;
        if (map_ == "turbo") id = cv::COLORMAP_TURBO;
        else if (map_ == "viridis") id = cv::COLORMAP_VIRIDIS;
        else if (map_ == "inferno") id = cv::COLORMAP_INFERNO;
        else if (map_ == "magma") id = cv::COLORMAP_MAGMA;
        else if (map_ == "plasma") id = cv::COLORMAP_PLASMA;
        else if (map_ == "rainbow") id = cv::COLORMAP_RAINBOW;
        else if (map_ == "ocean") id = cv::COLORMAP_OCEAN;
        else if (map_ == "hot") id = cv::COLORMAP_HOT;
        else if (map_ == "deepgreen") id = cv::COLORMAP_DEEPGREEN;

        cv::Mat gray = asGray(in);
        cv::applyColorMap(gray, out, id);
        stats["map"] = map_;
    }

private:
    std::string map_ = "jet";
};

// ---------- 去色增强 ----------
class DecolorOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"decolor", "去色增强", "色彩", {}};
        return i;
    }
    void setParams(const json&) override {}

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        // decolor 在保持对比度的前提下求灰度，比普通灰度更能保留色差
        cv::Mat bgr = asBGR(in), boost;
        cv::decolor(bgr, out, boost);
        stats["channels"] = out.channels();
    }
};

// ---------- 通道交换 ----------
class ChannelSwapOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"channel_swap", "通道交换", "色彩",
                        {mkEnum("order", "排列", {"rgb", "bgr", "brg", "gbr"}, "rgb", true)}};
        return i;
    }
    void setParams(const json& p) override { order_ = pStr(p, "order", "rgb"); }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        if (in.channels() != 3) {
            out = in.clone();
            stats["warn"] = "仅支持三通道";
            return;
        }
        int fromTo[6] = {0, 0, 1, 1, 2, 2};
        if (order_ == "rgb")      { int f[] = {0, 2, 1, 1, 2, 0}; std::copy(f, f + 6, fromTo); }
        else if (order_ == "brg") { int f[] = {0, 1, 1, 2, 2, 0}; std::copy(f, f + 6, fromTo); }
        else if (order_ == "gbr") { int f[] = {0, 2, 1, 0, 2, 1}; std::copy(f, f + 6, fromTo); }

        out.create(in.size(), in.type());
        cv::mixChannels(&in, 1, &out, 1, fromTo, 3);
        stats["order"] = order_;
    }

private:
    std::string order_ = "rgb";
};


// ---------- Bayer 去马赛克 ----------
class DemosaicOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"demosaic", "去马赛克", "色彩",
                        {mkEnum("pattern", "Bayer 排列", {"bg", "gb", "rg", "gr"}, "bg", true)}};
        return i;
    }
    void setParams(const json& p) override { pattern_ = pStr(p, "pattern", "bg"); }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        const int code = pattern_ == "gb" ? cv::COLOR_BayerGB2BGR
                       : pattern_ == "rg" ? cv::COLOR_BayerRG2BGR
                       : pattern_ == "gr" ? cv::COLOR_BayerGR2BGR
                                          : cv::COLOR_BayerBG2BGR;
        cv::demosaicing(asGray(in), out, code);
        stats["pattern"] = pattern_;
        stats["channels"] = out.channels();
    }
private:
    std::string pattern_ = "bg";
};

// ---------- 通道插入 ----------
class InsertChannelOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"insert_channel", "通道插入", "色彩",
                        {mkEnum("channel", "写入通道", {"b", "g", "r"}, "b", true)}};
        return i;
    }
    void setParams(const json& p) override { ch_ = pStr(p, "channel", "b"); }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat canvas = asBGR(in);
        const int idx = ch_ == "g" ? 1 : ch_ == "r" ? 2 : 0;
        cv::insertChannel(asGray(in), canvas, idx);
        out = canvas;
        stats["channel"] = ch_;
    }
private:
    std::string ch_ = "b";
};

inline void registerColorOps(Registry& r) {
    r.add("cvt_color",    [] { return std::make_unique<CvtColorOp>(); });
    r.add("channel",      [] { return std::make_unique<ChannelOp>(); });
    r.add("colormap",     [] { return std::make_unique<ColorMapOp>(); });
    r.add("decolor",      [] { return std::make_unique<DecolorOp>(); });
    r.add("channel_swap", [] { return std::make_unique<ChannelSwapOp>(); });
    r.add("demosaic",       [] { return std::make_unique<DemosaicOp>(); });
    r.add("insert_channel", [] { return std::make_unique<InsertChannelOp>(); });
}

// ---------- 归一化 ----------
class NormalizeOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"normalize", "归一化", "增强",
                        {mkFloat("low", "目标下限", 0.0, 255.0, 0.0, 1.0, true),
                         mkFloat("high", "目标上限", 0.0, 255.0, 255.0, 1.0, true)}};
        return i;
    }
    void setParams(const json& p) override {
        low_ = pNum(p, "low", 0.0, 0.0, 255.0);
        high_ = pNum(p, "high", 255.0, 0.0, 255.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        // 按整体最小/最大值线性拉伸到 [low, high]
        cv::normalize(in, out, low_, high_, cv::NORM_MINMAX);
        double mn = 0, mx = 0;
        cv::minMaxLoc(asGray(out), &mn, &mx);
        stats["min"] = mn;
        stats["max"] = mx;
    }
private:
    double low_ = 0.0, high_ = 255.0;
};

// ---------- HDR 色调映射 ----------
class TonemapOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"tonemap", "色调映射", "增强",
                        {mkEnum("mode", "算法", {"reinhard", "drago", "mantiuk"}, "reinhard", true),
                         mkFloat("gamma", "γ", 0.5, 3.0, 1.0, 0.05, true)}};
        return i;
    }
    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "reinhard");
        gamma_ = pNum(p, "gamma", 1.0, 0.5, 3.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat bgr = asBGR(in), f;
        bgr.convertTo(f, CV_32FC3, 1.0 / 255.0);

        cv::Ptr<cv::Tonemap> t;
        float g = static_cast<float>(gamma_);
        if (mode_ == "drago") t = cv::createTonemapDrago(g);
        else if (mode_ == "mantiuk") t = cv::createTonemapMantiuk(std::max(1.0f, g));
        else t = cv::createTonemap(g);

        cv::Mat o;
        t->process(f, o);
        o.convertTo(out, CV_8UC3, 255.0);
        stats["mode"] = mode_;
    }
private:
    std::string mode_ = "reinhard";
    double gamma_ = 1.0;
};

// ---------- 细节增强 ----------
class DetailEnhanceOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"detail_enhance", "细节增强", "增强",
                        {mkFloat("sigmaS", "空间 σ", 1.0, 200.0, 10.0, 1.0, true),
                         mkFloat("sigmaR", "色阶 σ", 0.01, 1.0, 0.15, 0.01, true)}};
        return i;
    }
    void setParams(const json& p) override {
        sigmaS_ = pNum(p, "sigmaS", 10.0, 1.0, 200.0);
        sigmaR_ = pNum(p, "sigmaR", 0.15, 0.01, 1.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat bgr = asBGR(in);
        cv::detailEnhance(bgr, out, static_cast<float>(sigmaS_), static_cast<float>(sigmaR_));
        stats["sigmaS"] = sigmaS_;
    }
private:
    double sigmaS_ = 10.0, sigmaR_ = 0.15;
};

// ---------- 边缘保持滤波 ----------
class EdgePreserveOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"edge_preserve", "边缘保持", "增强",
                        {mkEnum("mode", "算法", {"recurs", "normconv"}, "recurs", true),
                         mkFloat("sigmaS", "空间 σ", 1.0, 200.0, 60.0, 1.0, true),
                         mkFloat("sigmaR", "色阶 σ", 0.01, 1.0, 0.4, 0.01)}};
        return i;
    }
    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "recurs");
        sigmaS_ = pNum(p, "sigmaS", 60.0, 1.0, 200.0);
        sigmaR_ = pNum(p, "sigmaR", 0.4, 0.01, 1.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        int flags = mode_ == "normconv" ? cv::NORMCONV_FILTER : cv::RECURS_FILTER;
        cv::Mat bgr = asBGR(in);
        cv::edgePreservingFilter(bgr, out, flags, static_cast<float>(sigmaS_),
                                 static_cast<float>(sigmaR_));
        stats["mode"] = mode_;
    }
private:
    std::string mode_ = "recurs";
    double sigmaS_ = 60.0, sigmaR_ = 0.4;
};

// ---------- 风格化 ----------
class StylizationOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"stylization", "风格化", "增强",
                        {mkFloat("sigmaS", "空间 σ", 1.0, 200.0, 60.0, 1.0, true),
                         mkFloat("sigmaR", "色阶 σ", 0.01, 1.0, 0.45, 0.01, true)}};
        return i;
    }
    void setParams(const json& p) override {
        sigmaS_ = pNum(p, "sigmaS", 60.0, 1.0, 200.0);
        sigmaR_ = pNum(p, "sigmaR", 0.45, 0.01, 1.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat bgr = asBGR(in);
        cv::stylization(bgr, out, static_cast<float>(sigmaS_), static_cast<float>(sigmaR_));
        stats["sigmaS"] = sigmaS_;
    }
private:
    double sigmaS_ = 60.0, sigmaR_ = 0.45;
};

// ---------- 铅笔素描 ----------
class PencilSketchOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"pencil_sketch", "铅笔素描", "增强",
                        {mkFloat("sigmaS", "空间 σ", 1.0, 200.0, 60.0, 1.0, true),
                         mkFloat("sigmaR", "色阶 σ", 0.01, 1.0, 0.07, 0.01),
                         mkFloat("shade", "明暗系数", 0.001, 0.1, 0.02, 0.001, true)}};
        return i;
    }
    void setParams(const json& p) override {
        sigmaS_ = pNum(p, "sigmaS", 60.0, 1.0, 200.0);
        sigmaR_ = pNum(p, "sigmaR", 0.07, 0.01, 1.0);
        shade_ = pNum(p, "shade", 0.02, 0.001, 0.1);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat bgr = asBGR(in), graySketch, colorSketch;
        cv::pencilSketch(bgr, graySketch, colorSketch, static_cast<float>(sigmaS_),
                         static_cast<float>(sigmaR_), static_cast<float>(shade_));
        out = graySketch;   // 输出单通道铅笔稿
        stats["channels"] = out.channels();
    }
private:
    double sigmaS_ = 60.0, sigmaR_ = 0.07, shade_ = 0.02;
};

// ---------- 颜色迁移 ----------
class ColorChangeOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"color_change", "颜色迁移", "增强",
                        {mkEnum("mask", "掩码", {"otsu", "bright", "dark"}, "otsu", true),
                         mkFloat("r", "红系数", 0.0, 3.0, 1.0, 0.1, true),
                         mkFloat("g", "绿系数", 0.0, 3.0, 1.0, 0.1),
                         mkFloat("b", "蓝系数", 0.0, 3.0, 1.0, 0.1),
                         mkBool("invert", "反选掩码", false)}};
        return i;
    }
    void setParams(const json& p) override {
        mask_ = pStr(p, "mask", "otsu");
        r_ = pNum(p, "r", 1.0, 0.0, 3.0);
        g_ = pNum(p, "g", 1.0, 0.0, 3.0);
        b_ = pNum(p, "b", 1.0, 0.0, 3.0);
        invert_ = pBool(p, "invert", false);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat bgr = asBGR(in);
        cv::Mat mask = autoMask(asGray(in), mask_, invert_);
        cv::colorChange(bgr, mask, out, static_cast<float>(r_), static_cast<float>(g_),
                        static_cast<float>(b_));
        stats["maskPixels"] = cv::countNonZero(mask);
    }
private:
    std::string mask_ = "otsu";
    double r_ = 1.0, g_ = 1.0, b_ = 1.0;
    bool invert_ = false;
};

// ---------- 光照变更 ----------
class IlluminationChangeOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"illumination_change", "光照变更", "增强",
                        {mkEnum("mask", "掩码", {"otsu", "bright", "dark"}, "otsu", true),
                         mkFloat("alpha", "α", 0.0, 2.0, 0.2, 0.05, true),
                         mkFloat("beta", "β", 0.0, 2.0, 0.4, 0.05),
                         mkBool("invert", "反选掩码", false)}};
        return i;
    }
    void setParams(const json& p) override {
        mask_ = pStr(p, "mask", "otsu");
        alpha_ = pNum(p, "alpha", 0.2, 0.0, 2.0);
        beta_ = pNum(p, "beta", 0.4, 0.0, 2.0);
        invert_ = pBool(p, "invert", false);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat bgr = asBGR(in);
        cv::Mat mask = autoMask(asGray(in), mask_, invert_);
        cv::illuminationChange(bgr, mask, out, static_cast<float>(alpha_),
                               static_cast<float>(beta_));
        stats["maskPixels"] = cv::countNonZero(mask);
    }
private:
    std::string mask_ = "otsu";
    double alpha_ = 0.2, beta_ = 0.4;
    bool invert_ = false;
};

// ---------- 纹理平滑 ----------
class TextureFlattenOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"texture_flatten", "纹理平滑", "增强",
                        {mkEnum("mask", "掩码", {"otsu", "bright", "dark"}, "otsu", true),
                         mkFloat("sigmaS", "空间 σ", 1.0, 200.0, 10.0, 1.0),
                         mkFloat("sigmaR", "色阶 σ", 0.01, 1.0, 0.15, 0.01),
                         mkFloat("threshold", "阈值", 0.0, 1.0, 0.03, 0.01),
                         mkBool("invert", "反选掩码", false)}};
        return i;
    }
    void setParams(const json& p) override {
        mask_ = pStr(p, "mask", "otsu");
        sigmaS_ = pNum(p, "sigmaS", 10.0, 1.0, 200.0);
        sigmaR_ = pNum(p, "sigmaR", 0.15, 0.01, 1.0);
        threshold_ = pNum(p, "threshold", 0.03, 0.0, 1.0);
        invert_ = pBool(p, "invert", false);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat bgr = asBGR(in);
        cv::Mat mask = autoMask(asGray(in), mask_, invert_);
        cv::textureFlattening(bgr, mask, out, static_cast<float>(sigmaS_),
                              static_cast<float>(sigmaR_), static_cast<float>(threshold_));
        stats["maskPixels"] = cv::countNonZero(mask);
    }
private:
    std::string mask_ = "otsu";
    double sigmaS_ = 10.0, sigmaR_ = 0.15, threshold_ = 0.03;
    bool invert_ = false;
};

// ---------- 逐像素数学变换 ----------
class PixelMathOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"pixel_math", "像素运算", "增强",
                        {mkEnum("op", "运算", {"pow", "sqrt", "exp", "log"}, "pow", true),
                         mkFloat("amount", "强度", 0.1, 5.0, 1.0, 0.1, true),
                         mkFloat("gain", "增益", 0.1, 5.0, 1.0, 0.1)}};
        return i;
    }
    void setParams(const json& p) override {
        op_ = pStr(p, "op", "pow");
        amount_ = pNum(p, "amount", 1.0, 0.1, 5.0);
        gain_ = pNum(p, "gain", 1.0, 0.1, 5.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat f;
        in.convertTo(f, CV_32F, 1.0 / 255.0);      // 归一到 0..1，避免 pow/exp 溢出
        cv::Mat r;
        if (op_ == "sqrt") {
            cv::sqrt(f, r);
        } else if (op_ == "exp") {
            cv::Mat scaled;
            cv::multiply(f, cv::Scalar::all(amount_), scaled);
            cv::exp(scaled, r);
            r -= 1.0;                              // exp(0)-1 = 0，黑场不变
        } else if (op_ == "log") {
            cv::Mat one = cv::Mat::ones(f.size(), f.type());
            cv::Mat base;
            cv::multiply(f, cv::Scalar::all(amount_), base);
            cv::add(base, one, base);
            cv::log(base, r);
        } else {
            cv::pow(f, amount_, r);
        }
        r.convertTo(out, CV_8U, 255.0 * gain_);
        stats["op"] = op_;
        double mn = 0, mx = 0;
        cv::minMaxLoc(out.reshape(1), &mn, &mx);
        stats["min"] = mn;
        stats["max"] = mx;
    }
private:
    std::string op_ = "pow";
    double amount_ = 1.0, gain_ = 1.0;
};

// ---------- 噪点注入 ----------
class NoiseOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"add_noise", "噪点注入", "增强",
                        {mkFloat("sigma", "噪声强度", 1.0, 100.0, 20.0, 1.0, true),
                         mkEnum("type", "噪声类型", {"gaussian", "uniform"}, "gaussian", true)}};
        return i;
    }
    void setParams(const json& p) override {
        sigma_ = pNum(p, "sigma", 20.0, 1.0, 100.0);
        type_ = pStr(p, "type", "gaussian");
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat noise(in.size(), CV_32FC(in.channels()));
        if (type_ == "uniform") cv::randu(noise, -sigma_, sigma_);
        else cv::randn(noise, 0, sigma_);

        cv::Mat f;
        in.convertTo(f, CV_32F);
        cv::Mat sum;
        cv::add(f, noise, sum);
        sum.convertTo(out, CV_8U);                 // 饱和截断
        stats["sigma"] = sigma_;
        stats["type"] = type_;
    }
private:
    double sigma_ = 20.0;
    std::string type_ = "gaussian";
};

inline void registerEnhanceOps(Registry& r) {
    r.add("gamma",          [] { return std::make_unique<GammaOp>(); });
    r.add("equalize",       [] { return std::make_unique<EqualizeOp>(); });
    r.add("brightness",     [] { return std::make_unique<BrightnessOp>(); });
    r.add("sharpen",        [] { return std::make_unique<SharpenOp>(); });
    r.add("normalize",      [] { return std::make_unique<NormalizeOp>(); });
    r.add("tonemap",        [] { return std::make_unique<TonemapOp>(); });
    r.add("detail_enhance", [] { return std::make_unique<DetailEnhanceOp>(); });
    r.add("edge_preserve",  [] { return std::make_unique<EdgePreserveOp>(); });
    r.add("stylization",    [] { return std::make_unique<StylizationOp>(); });
    r.add("pencil_sketch",  [] { return std::make_unique<PencilSketchOp>(); });
    r.add("color_change",   [] { return std::make_unique<ColorChangeOp>(); });
    r.add("illumination_change", [] { return std::make_unique<IlluminationChangeOp>(); });
    r.add("texture_flatten",     [] { return std::make_unique<TextureFlattenOp>(); });
    r.add("pixel_math",     [] { return std::make_unique<PixelMathOp>(); });
    r.add("add_noise",      [] { return std::make_unique<NoiseOp>(); });
}

} // namespace ops
