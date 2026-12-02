#pragma once
#include "param.h"

#include <opencv2/imgproc.hpp>

namespace ops {

// ==================== 阈值 / 分割 ====================

// ---------- HSV 颜色范围提取 ----------
class InRangeOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"in_range", "颜色范围", "阈值",
                        {mkInt("hmin", "色相下限", 0, 179, 0, "int", "slider", true),
                         mkInt("hmax", "色相上限", 0, 179, 179, "int", "slider", true),
                         mkInt("smin", "饱和度下限", 0, 255, 60),
                         mkInt("smax", "饱和度上限", 0, 255, 255),
                         mkInt("vmin", "明度下限", 0, 255, 60),
                         mkInt("vmax", "明度上限", 0, 255, 255),
                         mkEnum("mode", "输出", {"mask", "masked"}, "mask", true)}};
        return i;
    }

    void setParams(const json& p) override {
        hmin_ = pInt(p, "hmin", 0, 0, 179);
        hmax_ = pInt(p, "hmax", 179, 0, 179);
        smin_ = pInt(p, "smin", 60, 0, 255);
        smax_ = pInt(p, "smax", 255, 0, 255);
        vmin_ = pInt(p, "vmin", 60, 0, 255);
        vmax_ = pInt(p, "vmax", 255, 0, 255);
        mode_ = pStr(p, "mode", "mask");
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat bgr;
        if (in.channels() == 1) cv::cvtColor(in, bgr, cv::COLOR_GRAY2BGR);
        else if (in.channels() == 4) cv::cvtColor(in, bgr, cv::COLOR_BGRA2BGR);
        else bgr = in;

        cv::Mat hsv, mask;
        cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
        cv::inRange(hsv,
                    cv::Scalar(std::min(hmin_, hmax_), std::min(smin_, smax_), std::min(vmin_, vmax_)),
                    cv::Scalar(std::max(hmin_, hmax_), std::max(smin_, smax_), std::max(vmin_, vmax_)),
                    mask);

        if (mode_ == "masked") cv::bitwise_and(bgr, bgr, out, mask);
        else out = mask;

        stats["whitePixels"] = cv::countNonZero(mask);
        if (hmin_ > hmax_)
            stats["warn"] = "色相下限大于上限（红色环绕需拆成两个节点）";
    }

private:
    int hmin_ = 0, hmax_ = 179, smin_ = 60, smax_ = 255, vmin_ = 60, vmax_ = 255;
    std::string mode_ = "mask";
};

// ==================== 分割 ====================

// ---------- GrabCut 交互式分割 ----------
class GrabCutOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"grabcut", "GrabCut 分割", "分割",
                        {mkInt("x", "左边界 %", 0, 99, 20, "int", "slider", true),
                         mkInt("y", "上边界 %", 0, 99, 20, "int", "slider", true),
                         mkInt("w", "宽度 %", 1, 100, 60),
                         mkInt("h", "高度 %", 1, 100, 60),
                         mkInt("iterations", "迭代次数", 1, 10, 3),
                         mkInt("maxSide", "处理边长", 120, 1200, 480, "int", "slider", false),
                         mkEnum("output", "输出", {"cutout", "mask"}, "cutout", true)}};
        return i;
    }
    void setParams(const json& p) override {
        x_ = pInt(p, "x", 20, 0, 99);
        y_ = pInt(p, "y", 20, 0, 99);
        w_ = pInt(p, "w", 60, 1, 100);
        h_ = pInt(p, "h", 60, 1, 100);
        iterations_ = pInt(p, "iterations", 3, 1, 10);
        maxSide_ = pInt(p, "maxSide", 480, 120, 1200);
        output_ = pStr(p, "output", "cutout");
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat bgr = asBGR(in);
        // 全分辨率跑 GrabCut 要 20 秒以上，先缩到 maxSide 再回贴掩码
        double scale = std::min(1.0, static_cast<double>(maxSide_) / std::max(bgr.cols, bgr.rows));
        cv::Mat small;
        if (scale < 1.0) cv::resize(bgr, small, cv::Size(), scale, scale, cv::INTER_AREA);
        else small = bgr;

        cv::Rect rect(std::min(small.cols * x_ / 100, small.cols - 2),
                      std::min(small.rows * y_ / 100, small.rows - 2),
                      std::max(1, std::min(small.cols * w_ / 100,
                                           small.cols - small.cols * x_ / 100 - 1)),
                      std::max(1, std::min(small.rows * h_ / 100,
                                           small.rows - small.rows * y_ / 100 - 1)));

        cv::Mat mask = cv::Mat::zeros(small.size(), CV_8U), bgd, fgd;
        cv::grabCut(small, mask, rect, bgd, fgd, iterations_, cv::GC_INIT_WITH_RECT);

        cv::Mat maskFull;
        if (scale < 1.0) cv::resize(mask, maskFull, bgr.size(), 0, 0, cv::INTER_NEAREST);
        else maskFull = mask;

        cv::Mat fg, pr, foreground;
        cv::compare(maskFull, cv::GC_FGD, fg, cv::CMP_EQ);
        cv::compare(maskFull, cv::GC_PR_FGD, pr, cv::CMP_EQ);
        cv::bitwise_or(fg, pr, foreground);

        if (output_ == "mask") {
            out = foreground;
        } else {
            cv::Mat canvas = bgr.clone();
            cv::Mat background;
            cv::bitwise_not(foreground, background);
            canvas.setTo(cv::Scalar::all(0), background);
            out = canvas;
        }
        stats["fgPixels"] = cv::countNonZero(foreground);
        stats["scale"] = scale;
    }
private:
    int x_ = 20, y_ = 20, w_ = 60, h_ = 60, iterations_ = 3, maxSide_ = 480;
    std::string output_ = "cutout";
};

// ---------- 分水岭分割 ----------
class WatershedOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"watershed", "分水岭", "分割",
                        {mkFloat("fgRatio", "前景比例", 0.1, 0.9, 0.5, 0.05, true),
                         mkBool("draw", "标边界", true)}};
        return i;
    }
    void setParams(const json& p) override {
        fgRatio_ = pNum(p, "fgRatio", 0.5, 0.1, 0.9);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), bin;
        cv::threshold(gray, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

        cv::Mat dist, distN;
        cv::distanceTransform(bin, dist, cv::DIST_L2, 5);
        // 必须落到 8U：connectedComponents 只接受 8U 单通道
        cv::normalize(dist, distN, 0, 255, cv::NORM_MINMAX, CV_8U);
        cv::Mat sureFg;
        cv::threshold(distN, sureFg, 255.0 * fgRatio_, 255, cv::THRESH_BINARY);

        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
        cv::Mat sureBg;
        cv::dilate(bin, sureBg, kernel, cv::Point(-1, -1), 3);

        cv::Mat unknown;
        cv::subtract(sureBg, sureFg, unknown);

        cv::Mat markers;
        cv::connectedComponents(sureFg, markers);
        markers = markers + 1;
        markers.setTo(0, unknown);

        cv::Mat bgr = asBGR(in);
        cv::watershed(bgr, markers);

        cv::Mat boundary = (markers == -1);   // MatExpr 直接求值为 8U 掩码
        cv::Mat canvas = bgr.clone();
        if (draw_) canvas.setTo(cv::Scalar(0, 0, 255), boundary);

        out = canvas;
        stats["boundaryPixels"] = cv::countNonZero(boundary);
    }
private:
    double fgRatio_ = 0.5;
    bool draw_ = true;
};

// ---------- 区域阈值（只在框内做二值化） ----------
class MaskedThresholdOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"threshold_masked", "区域阈值", "阈值",
                        {mkInt("x", "左边界 %", 0, 99, 10, "int", "slider", true),
                         mkInt("y", "上边界 %", 0, 99, 10, "int", "slider", true),
                         mkInt("w", "宽度 %", 1, 100, 80),
                         mkInt("h", "高度 %", 1, 100, 80),
                         mkInt("value", "阈值", 0, 255, 128),
                         mkEnum("type", "类型", {"binary", "binary_inv"}, "binary"),
                         mkEnum("outside", "框外", {"zero", "keep"}, "zero")}};
        return i;
    }
    void setParams(const json& p) override {
        x_ = pInt(p, "x", 10, 0, 99);
        y_ = pInt(p, "y", 10, 0, 99);
        w_ = pInt(p, "w", 80, 1, 100);
        h_ = pInt(p, "h", 80, 1, 100);
        value_ = pInt(p, "value", 128, 0, 255);
        type_ = pStr(p, "type", "binary");
        outside_ = pStr(p, "outside", "zero");
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in);
        const int x0 = std::min(gray.cols * x_ / 100, gray.cols - 1);
        const int y0 = std::min(gray.rows * y_ / 100, gray.rows - 1);
        const int cw = std::max(1, std::min(gray.cols * w_ / 100, gray.cols - x0));
        const int ch = std::max(1, std::min(gray.rows * h_ / 100, gray.rows - y0));

        cv::Mat mask = cv::Mat::zeros(gray.size(), CV_8U);
        cv::rectangle(mask, cv::Rect(x0, y0, cw, ch), cv::Scalar(255), cv::FILLED);

        // thresholdWithMask 的 dst 是输入输出参数，必须先按源尺寸/类型分配
        cv::Mat dst = cv::Mat::zeros(gray.size(), gray.type());
        const int type = type_ == "binary_inv" ? cv::THRESH_BINARY_INV : cv::THRESH_BINARY;
        cv::thresholdWithMask(gray, dst, mask, value_, 255, type);

        if (outside_ == "keep") {
            cv::Mat keep = gray.clone();
            dst.copyTo(keep, mask);
            out = keep;
        } else {
            out = dst;
        }
        stats["roi"] = {x0, y0, cw, ch};
        stats["whitePixels"] = cv::countNonZero(out);
    }
private:
    int x_ = 10, y_ = 10, w_ = 80, h_ = 80, value_ = 128;
    std::string type_ = "binary", outside_ = "zero";
};

inline void registerSegmentOps(Registry& r) {
    r.add("in_range", [] { return std::make_unique<InRangeOp>(); });
    r.add("threshold_masked", [] { return std::make_unique<MaskedThresholdOp>(); });
}

inline void registerSplitOps(Registry& r) {
    r.add("grabcut",   [] { return std::make_unique<GrabCutOp>(); });
    r.add("watershed", [] { return std::make_unique<WatershedOp>(); });
}

} // namespace ops
