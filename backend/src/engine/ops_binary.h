#pragma once
// 双输入算子：需要两张图同时在场（对比、融合、算术、拼接）
//
// 与单图算子的区别只有两点：
//   1. inputCount() 返回 2，前端据此渲染两个输入口
//   2. 实现 apply2(a, b, ...) 而不是 apply(in, ...)
// 其余（参数、注册、统计）完全一致。

#include "param.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>

namespace ops {
namespace binary {

// 把 b 对齐到 a 的尺寸与通道数：单通道自动转三通道，尺寸不同则缩放
inline cv::Mat alignTo(const cv::Mat& b, const cv::Mat& a) {
    cv::Mat m = b;
    if (m.channels() == 1 && a.channels() == 3) cv::cvtColor(m, m, cv::COLOR_GRAY2BGR);
    else if (m.channels() == 3 && a.channels() == 1) cv::cvtColor(m, m, cv::COLOR_BGR2GRAY);
    if (m.size() != a.size()) cv::resize(m, m, a.size(), 0, 0, cv::INTER_LINEAR);
    if (m.type() != a.type()) m.convertTo(m, a.type());
    return m;
}

// ---------- 双图混合 ----------
// 一个节点覆盖 addWeighted / absdiff / subtract / multiply / divide /
// min / max / bitwise_and|or|xor / scaleAdd / blendLinear 共 12 个 API：
// 它们的差别只在"逐像素怎么合并"，用 mode 枚举表达比拆 12 个节点更合理。
class BlendOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"blend", "双图混合", "双图",
                        {mkEnum("mode", "模式",
                                {"addW", "absdiff", "subtract", "multiply", "divide",
                                 "min", "max", "and", "or", "xor", "scaleAdd", "blendLinear"},
                                "addW", true),
                         mkFloat("alpha", "权重 α", 0.0, 2.0, 0.5, 0.05, true),
                         mkFloat("beta", "偏移 β", -100.0, 100.0, 0.0, 1.0),
                         mkBool("reverse", "交换两路", false)}};
        return i;
    }
    int inputCount() const override { return 2; }

    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "addW");
        alpha_ = pNum(p, "alpha", 0.5, 0.0, 2.0);
        beta_ = pNum(p, "beta", 0.0, -100.0, 100.0);
        reverse_ = pBool(p, "reverse", false);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        apply2(in, in, out, stats);
    }

    void apply2(const cv::Mat& a, const cv::Mat& b, cv::Mat& out, json& stats) override {
        cv::Mat x = a, y = alignTo(b, a);
        if (reverse_) std::swap(x, y);
        if (x.empty() || y.empty()) {
            out = x;
            stats["error"] = "输入为空";
            return;
        }

        if (mode_ == "addW") {
            cv::addWeighted(x, alpha_, y, 1.0 - alpha_, beta_, out);
        } else if (mode_ == "absdiff") {
            cv::absdiff(x, y, out);
        } else if (mode_ == "subtract") {
            cv::subtract(x, y, out, cv::noArray(), -1);
        } else if (mode_ == "multiply") {
            cv::multiply(x, y, out, alpha_);
        } else if (mode_ == "divide") {
            cv::divide(x, y, out, alpha_);
        } else if (mode_ == "min") {
            cv::min(x, y, out);
        } else if (mode_ == "max") {
            cv::max(x, y, out);
        } else if (mode_ == "and") {
            cv::bitwise_and(x, y, out);
        } else if (mode_ == "or") {
            cv::bitwise_or(x, y, out);
        } else if (mode_ == "xor") {
            cv::bitwise_xor(x, y, out);
        } else if (mode_ == "scaleAdd") {
            cv::scaleAdd(y, alpha_, x, out);
        } else {   // blendLinear：按空间权重线性混合，这里用 α 生成渐变权重
            cv::Mat w1(x.size(), CV_32F), w2(x.size(), CV_32F);
            for (int r = 0; r < x.rows; ++r) {
                const float t = static_cast<float>(r) / std::max(1, x.rows - 1);
                w1.row(r).setTo(static_cast<float>(alpha_) * (1.f - t));
                w2.row(r).setTo(static_cast<float>(alpha_) * t);
            }
            cv::blendLinear(x, y, w1, w2, out);
        }
        stats["mode"] = mode_;
        stats["diffMean"] = cv::mean(cv::abs(out))[0];
    }

private:
    std::string mode_ = "addW";
    double alpha_ = 0.5, beta_ = 0.0;
    bool reverse_ = false;
};

// ---------- 拼接 ----------
class ConcatOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"concat", "图像拼接", "双图",
                        {mkEnum("dir", "方向", {"h", "v"}, "h", true),
                         mkInt("gap", "间距 px", 0, 64, 0, "int", "slider", true),
                         mkEnum("fill", "填充色", {"black", "white", "gray"}, "black")}};
        return i;
    }
    int inputCount() const override { return 2; }

    void setParams(const json& p) override {
        dir_ = pStr(p, "dir", "h");
        gap_ = pInt(p, "gap", 0, 0, 64);
        fill_ = pStr(p, "fill", "black");
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        apply2(in, in, out, stats);
    }

    void apply2(const cv::Mat& a, const cv::Mat& b, cv::Mat& out, json& stats) override {
        cv::Mat y = alignTo(b, a);
        const cv::Scalar bg = fill_ == "white" ? cv::Scalar::all(255)
                            : fill_ == "gray"  ? cv::Scalar::all(128)
                                               : cv::Scalar::all(0);

        if (dir_ == "h") {
            if (gap_ == 0) {
                cv::hconcat(a, y, out);
            } else {
                out = cv::Mat::zeros(a.rows, a.cols + gap_ + y.cols, a.type());
                out.setTo(bg);
                a.copyTo(out(cv::Rect(0, 0, a.cols, a.rows)));
                y.copyTo(out(cv::Rect(a.cols + gap_, 0, y.cols, y.rows)));
            }
        } else {
            if (gap_ == 0) {
                cv::vconcat(a, y, out);
            } else {
                out = cv::Mat::zeros(a.rows + gap_ + y.rows, a.cols, a.type());
                out.setTo(bg);
                a.copyTo(out(cv::Rect(0, 0, a.cols, a.rows)));
                y.copyTo(out(cv::Rect(0, a.rows + gap_, y.cols, y.rows)));
            }
        }
        stats["outWidth"] = out.cols;
        stats["outHeight"] = out.rows;
    }

private:
    std::string dir_ = "h", fill_ = "black";
    int gap_ = 0;
};

// ---------- 无缝克隆 ----------
// 第一路作背景（destination），第二路作前景（source），
// 前景被贴到背景的指定百分比位置，边界自动做泊松融合。
class SeamlessCloneOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"seamless_clone", "无缝克隆", "双图",
                        {mkInt("x", "中心 X %", 0, 100, 50, "int", "slider", true),
                         mkInt("y", "中心 Y %", 0, 100, 50, "int", "slider", true),
                         mkInt("scale", "前景缩放 %", 10, 200, 100),
                         mkEnum("mode", "融合方式", {"normal", "mixed", "monochrome"}, "normal")}};
        return i;
    }
    int inputCount() const override { return 2; }

    void setParams(const json& p) override {
        x_ = pInt(p, "x", 50, 0, 100);
        y_ = pInt(p, "y", 50, 0, 100);
        scale_ = pInt(p, "scale", 100, 10, 200);
        mode_ = pStr(p, "mode", "normal");
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        out = in;
        stats["error"] = "需要两路输入";
    }

    void apply2(const cv::Mat& bg, const cv::Mat& fg, cv::Mat& out, json& stats) override {
        cv::Mat dst = asBGR(bg);
        cv::Mat src = asBGR(fg);

        if (scale_ != 100) {
            const double s = scale_ / 100.0;
            cv::resize(src, src, cv::Size(), s, s, cv::INTER_LINEAR);
        }
        // 前景不能比背景大，否则 seamlessClone 会断言
        if (src.cols > dst.cols || src.rows > dst.rows) {
            const double s = std::min(static_cast<double>(dst.cols) / src.cols,
                                      static_cast<double>(dst.rows) / src.rows) * 0.98;
            cv::resize(src, src, cv::Size(), s, s, cv::INTER_LINEAR);
        }

        const cv::Point center(dst.cols * x_ / 100, dst.rows * y_ / 100);
        if (center.x - src.cols / 2 < 0 || center.y - src.rows / 2 < 0 ||
            center.x + src.cols / 2 >= dst.cols || center.y + src.rows / 2 >= dst.rows) {
            out = dst;
            stats["error"] = "前景超出背景边界，请降低缩放或调整中心";
            return;
        }

        cv::Mat mask(src.size(), CV_8UC1, cv::Scalar(255));
        const int flag = mode_ == "mixed"      ? cv::NORMAL_CLONE + 1
                       : mode_ == "monochrome" ? cv::MONOCHROME_TRANSFER
                                               : cv::NORMAL_CLONE;
        cv::seamlessClone(src, dst, mask, center, out, flag);
        stats["centerX"] = center.x;
        stats["centerY"] = center.y;
        stats["fgWidth"] = src.cols;
        stats["fgHeight"] = src.rows;
    }

private:
    int x_ = 50, y_ = 50, scale_ = 100;
    std::string mode_ = "normal";
};

// ---------- 跨帧乘积累积 ----------
class AccumulateProductOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"accumulate_product", "乘积累积", "双图",
                        {mkBool("reset", "重置累积", false)}};
        return i;
    }
    int inputCount() const override { return 2; }

    void setParams(const json& p) override { reset_ = pBool(p, "reset", false); }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        apply2(in, in, out, stats);
    }

    void apply2(const cv::Mat& a, const cv::Mat& b, cv::Mat& out, json& stats) override {
        cv::Mat y = alignTo(b, a);
        if (reset_ || acc_.empty() || acc_.size() != a.size() ||
            acc_.channels() != a.channels()) {
            acc_ = cv::Mat::zeros(a.size(), CV_32FC(a.channels()));
            frames_ = 0;
        }
        cv::accumulateProduct(a, y, acc_);
        ++frames_;
        acc_.convertTo(out, CV_8U, 1.0 / std::max(1, frames_));
        stats["frames"] = frames_;
    }

private:
    cv::Mat acc_;
    int frames_ = 0;
    bool reset_ = false;
};

inline void registerBinaryOps(Registry& r) {
    r.add("blend",              [] { return std::make_unique<BlendOp>(); });
    r.add("concat",             [] { return std::make_unique<ConcatOp>(); });
    r.add("seamless_clone",     [] { return std::make_unique<SeamlessCloneOp>(); });
    r.add("accumulate_product", [] { return std::make_unique<AccumulateProductOp>(); });
}

}   // namespace binary
}   // namespace ops
