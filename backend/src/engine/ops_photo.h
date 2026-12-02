#pragma once
#include "param.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>

namespace ops {

// ==================== 修复 ====================

// ---------- 图像修复 ----------
class InpaintOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"inpaint", "图像修复", "修复",
                        {mkEnum("mask", "掩码来源", {"otsu", "bright", "dark"}, "otsu", true),
                         mkFloat("radius", "修复半径", 1.0, 20.0, 3.0, 0.5, true),
                         mkBool("invert", "反选掩码", false)}};
        return i;
    }
    void setParams(const json& p) override {
        mask_ = pStr(p, "mask", "otsu");
        radius_ = pNum(p, "radius", 3.0, 1.0, 20.0);
        invert_ = pBool(p, "invert", false);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), mask;
        if (mask_ == "bright") cv::threshold(gray, mask, 200, 255, cv::THRESH_BINARY);
        else if (mask_ == "dark") cv::threshold(gray, mask, 55, 255, cv::THRESH_BINARY_INV);
        else cv::threshold(gray, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        if (invert_) cv::bitwise_not(mask, mask);

        cv::Mat bgr = asBGR(in);
        cv::inpaint(bgr, mask, out, radius_, cv::INPAINT_TELEA);
        stats["maskPixels"] = cv::countNonZero(mask);
    }

private:
    std::string mask_ = "otsu";
    double radius_ = 3.0;
    bool invert_ = false;
};

// ---------- TV-L1 去噪 ----------
class Tvl1Op : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"denoise_tvl1", "TV-L1 去噪", "修复",
                        {mkFloat("lambda", "平滑强度", 0.5, 60.0, 15.0, 0.5, true),
                         mkInt("iterations", "迭代次数", 5, 200, 30, "int", "slider", true)}};
        return i;
    }
    void setParams(const json& p) override {
        lambda_ = pNum(p, "lambda", 15.0, 0.5, 60.0);
        iterations_ = pInt(p, "iterations", 30, 5, 200);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat f;
        asGray(in).convertTo(f, CV_32F);
        std::vector<cv::Mat> obs{f};
        cv::Mat res;
        cv::denoise_TVL1(obs, res, lambda_, iterations_);
        res.convertTo(out, CV_8U);
        stats["lambda"] = lambda_;
        stats["iterations"] = iterations_;
    }
private:
    double lambda_ = 15.0;
    int iterations_ = 30;
};

inline void registerRestoreOps(Registry& r) {
    r.add("inpaint",       [] { return std::make_unique<InpaintOp>(); });
    r.add("denoise_tvl1",  [] { return std::make_unique<Tvl1Op>(); });
}

} // namespace ops
