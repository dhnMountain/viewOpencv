#pragma once
#include "param.h"

#include <opencv2/geometry/2d.hpp>   // OpenCV 5: getRotationMatrix2D 在 geometry 模块
#include <opencv2/imgproc.hpp>

namespace ops {

// ==================== 几何 ====================

// ---------- 旋转 ----------
class RotateOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"rotate", "旋转", "几何",
                        {mkFloat("angle", "角度", -180.0, 180.0, 0.0, 1.0, true),
                         mkFloat("scale", "缩放", 0.1, 3.0, 1.0, 0.05, true),
                         mkEnum("border", "边缘", {"constant", "replicate", "reflect"}, "constant")}};
        return i;
    }
    void setParams(const json& p) override {
        angle_ = pNum(p, "angle", 0.0, -180.0, 180.0);
        scale_ = pNum(p, "scale", 1.0, 0.1, 3.0);
        border_ = pStr(p, "border", "constant");
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        int mode = cv::BORDER_CONSTANT;
        if (border_ == "replicate") mode = cv::BORDER_REPLICATE;
        else if (border_ == "reflect") mode = cv::BORDER_REFLECT;

        cv::Point2f c(in.cols / 2.0f, in.rows / 2.0f);
        cv::Mat m = cv::getRotationMatrix2D(c, angle_, scale_);
        cv::warpAffine(in, out, m, in.size(), cv::INTER_LINEAR, mode, cv::Scalar::all(0));
        stats["angle"] = angle_;
    }
private:
    double angle_ = 0.0, scale_ = 1.0;
    std::string border_ = "constant";
};

// ---------- 翻转 ----------
class FlipOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"flip", "翻转", "几何",
                        {mkEnum("mode", "方向", {"horizontal", "vertical", "both"}, "horizontal", true)}};
        return i;
    }
    void setParams(const json& p) override { mode_ = pStr(p, "mode", "horizontal"); }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        int code = mode_ == "vertical" ? 0 : (mode_ == "both" ? -1 : 1);
        cv::flip(in, out, code);
        stats["mode"] = mode_;
    }
private:
    std::string mode_ = "horizontal";
};

// ---------- 裁剪 ----------
class CropOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"crop", "裁剪", "几何",
                        {mkInt("x", "左边界 %", 0, 99, 0, "int", "slider", true),
                         mkInt("y", "上边界 %", 0, 99, 0, "int", "slider", true),
                         mkInt("w", "宽度 %", 1, 100, 100),
                         mkInt("h", "高度 %", 1, 100, 100)}};
        return i;
    }
    void setParams(const json& p) override {
        x_ = pInt(p, "x", 0, 0, 99);
        y_ = pInt(p, "y", 0, 0, 99);
        w_ = pInt(p, "w", 100, 1, 100);
        h_ = pInt(p, "h", 100, 1, 100);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        int x0 = in.cols * x_ / 100;
        int y0 = in.rows * y_ / 100;
        int cw = std::max(1, in.cols * std::min(w_, 100 - x_) / 100);
        int ch = std::max(1, in.rows * std::min(h_, 100 - y_) / 100);
        cv::Rect roi(std::min(x0, in.cols - 1), std::min(y0, in.rows - 1),
                     std::min(cw, in.cols - std::min(x0, in.cols - 1)),
                     std::min(ch, in.rows - std::min(y0, in.rows - 1)));
        out = in(roi).clone();
        stats["outWidth"] = out.cols;
        stats["outHeight"] = out.rows;
    }
private:
    int x_ = 0, y_ = 0, w_ = 100, h_ = 100;
};

// ---------- 边框填充 ----------
class PadOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"pad", "边框填充", "几何",
                        {mkInt("top", "上", 0, 200, 0, "int", "slider", true),
                         mkInt("bottom", "下", 0, 200, 0),
                         mkInt("left", "左", 0, 200, 0),
                         mkInt("right", "右", 0, 200, 0),
                         mkEnum("mode", "填充方式", {"constant", "replicate", "reflect"}, "constant"),
                         mkInt("value", "填充值", 0, 255, 0)}};
        return i;
    }
    void setParams(const json& p) override {
        top_ = pInt(p, "top", 0, 0, 200);
        bottom_ = pInt(p, "bottom", 0, 0, 200);
        left_ = pInt(p, "left", 0, 0, 200);
        right_ = pInt(p, "right", 0, 0, 200);
        mode_ = pStr(p, "mode", "constant");
        value_ = pInt(p, "value", 0, 0, 255);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        int type = cv::BORDER_CONSTANT;
        if (mode_ == "replicate") type = cv::BORDER_REPLICATE;
        else if (mode_ == "reflect") type = cv::BORDER_REFLECT;

        cv::copyMakeBorder(in, out, top_, bottom_, left_, right_, type,
                           cv::Scalar::all(value_));
        stats["outWidth"] = out.cols;
        stats["outHeight"] = out.rows;
    }
private:
    int top_ = 0, bottom_ = 0, left_ = 0, right_ = 0, value_ = 0;
    std::string mode_ = "constant";
};

// ---------- 透视校正 ----------
class PerspectiveOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"perspective", "透视校正", "几何",
                        {mkInt("top", "上边内缩 %", 0, 45, 0, "int", "slider", true),
                         mkInt("bottom", "下边内缩 %", 0, 45, 0, "int", "slider", true),
                         mkInt("left", "左边内缩 %", 0, 45, 0),
                         mkInt("right", "右边内缩 %", 0, 45, 0)}};
        return i;
    }
    void setParams(const json& p) override {
        top_ = pInt(p, "top", 0, 0, 45);
        bottom_ = pInt(p, "bottom", 0, 0, 45);
        left_ = pInt(p, "left", 0, 0, 45);
        right_ = pInt(p, "right", 0, 0, 45);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        // 把内缩后的内接四边形拉伸回整幅画面，用于斜拍/梯形畸变矫正
        float w = static_cast<float>(in.cols - 1), h = static_cast<float>(in.rows - 1);
        float lt = w * left_ / 100.0f, rt = w * right_ / 100.0f;
        float tt = h * top_ / 100.0f, bt = h * bottom_ / 100.0f;

        cv::Point2f src[4] = {{lt, tt}, {w - rt, tt}, {w - rt, h - bt}, {lt, h - bt}};
        cv::Point2f dst[4] = {{0, 0}, {w, 0}, {w, h}, {0, h}};
        cv::Mat m = cv::getPerspectiveTransform(src, dst);
        cv::warpPerspective(in, out, m, in.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        stats["top"] = top_;
        stats["bottom"] = bottom_;
    }
private:
    int top_ = 0, bottom_ = 0, left_ = 0, right_ = 0;
};

// ---------- 极坐标展开 ----------
class PolarOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"polar", "极坐标展开", "几何",
                        {mkInt("radius", "半径 %", 10, 100, 50, "int", "slider", true),
                         mkEnum("mode", "映射", {"linear", "log"}, "linear", true)}};
        return i;
    }
    void setParams(const json& p) override {
        radius_ = pInt(p, "radius", 50, 10, 100);
        mode_ = pStr(p, "mode", "linear");
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Point2f center(in.cols / 2.0f, in.rows / 2.0f);
        double maxR = std::min(in.cols, in.rows) / 2.0 * radius_ / 100.0;
        int flags = (mode_ == "log" ? cv::WARP_POLAR_LOG : cv::WARP_POLAR_LINEAR) | cv::INTER_LINEAR;
        cv::warpPolar(in, out, in.size(), center, maxR, flags);
        stats["radius"] = radius_;
    }
private:
    int radius_ = 50;
    std::string mode_ = "linear";
};

// ---------- 金字塔采样 ----------
class PyramidOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"pyramid", "金字塔采样", "几何",
                        {mkEnum("mode", "方向", {"down", "up"}, "down", true),
                         mkInt("times", "次数", 1, 4, 1)}};
        return i;
    }
    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "down");
        times_ = pInt(p, "times", 1, 1, 4);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        out = in;
        for (int i = 0; i < times_; ++i) {
            cv::Mat tmp;
            if (mode_ == "up") cv::pyrUp(out, tmp);
            else cv::pyrDown(out, tmp);
            out = tmp;
        }
        stats["outWidth"] = out.cols;
        stats["outHeight"] = out.rows;
    }
private:
    std::string mode_ = "down";
    int times_ = 1;
};

// ---------- 转置 / 旋转 90 度 ----------
class TransposeOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"transpose", "转置/旋90", "几何",
                        {mkEnum("mode", "方式", {"transpose", "rot90", "rot270", "rot180"},
                                "rot90", true)}};
        return i;
    }
    void setParams(const json& p) override { mode_ = pStr(p, "mode", "rot90"); }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        if (mode_ == "transpose") cv::transpose(in, out);
        else if (mode_ == "rot270") cv::rotate(in, out, cv::ROTATE_90_COUNTERCLOCKWISE);
        else if (mode_ == "rot180") cv::rotate(in, out, cv::ROTATE_180);
        else cv::rotate(in, out, cv::ROTATE_90_CLOCKWISE);
        stats["outWidth"] = out.cols;
        stats["outHeight"] = out.rows;
    }
private:
    std::string mode_ = "rot90";
};

// ---------- 重映射 ----------
class RemapOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"remap", "重映射", "几何",
                        {mkEnum("mode", "模式", {"wave", "swirl", "fisheye", "mirror"}, "wave", true),
                         mkFloat("amount", "强度", 0.0, 50.0, 10.0, 1.0, true),
                         mkFloat("period", "周期", 10.0, 200.0, 60.0, 5.0),
                         mkBool("fixedPoint", "定点映射表", false)}};
        return i;
    }
    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "wave");
        amount_ = pNum(p, "amount", 10.0, 0.0, 50.0);
        period_ = pNum(p, "period", 60.0, 10.0, 200.0);
        fixed_ = pBool(p, "fixedPoint", false);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat mapx(in.size(), CV_32F), mapy(in.size(), CV_32F);
        const float w = static_cast<float>(in.cols), h = static_cast<float>(in.rows);
        const float cx = w * 0.5f, cy = h * 0.5f;
        const float amp = static_cast<float>(amount_);
        const float per = static_cast<float>(std::max(1.0, period_));

        for (int y = 0; y < in.rows; ++y) {
            float* mx = mapx.ptr<float>(y);
            float* my = mapy.ptr<float>(y);
            for (int x = 0; x < in.cols; ++x) {
                float sx = static_cast<float>(x), sy = static_cast<float>(y);
                if (mode_ == "wave") {
                    sy = y + amp * std::sin(x / per * 2.0f * static_cast<float>(CV_PI));
                } else if (mode_ == "swirl") {
                    float dx = x - cx, dy = y - cy;
                    float r = std::sqrt(dx * dx + dy * dy);
                    float ang = amp * 0.02f * std::max(0.0f, 1.0f - r / (std::min(w, h) * 0.5f));
                    sx = cx + dx * std::cos(ang) - dy * std::sin(ang);
                    sy = cy + dx * std::sin(ang) + dy * std::cos(ang);
                } else if (mode_ == "fisheye") {
                    float dx = (x - cx) / std::max(1.0f, cx);
                    float dy = (y - cy) / std::max(1.0f, cy);
                    float k = 1.0f + amp * 0.02f * (dx * dx + dy * dy);
                    sx = cx + dx * cx * k;
                    sy = cy + dy * cy * k;
                } else {
                    sx = w - 1.0f - x;
                }
                mx[x] = std::clamp(sx, 0.0f, w - 1.0f);
                my[x] = std::clamp(sy, 0.0f, h - 1.0f);
            }
        }
        if (fixed_) {
            // CV_16SC2 定点表 + 可选 CV_16UC1 插值表：内存减半，连续帧复用更快
            cv::Mat m1, m2;
            cv::convertMaps(mapx, mapy, m1, m2, CV_16SC2);
            cv::remap(in, out, m1, m2, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
            stats["mapType"] = "CV_16SC2";
        } else {
            cv::remap(in, out, mapx, mapy, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
            stats["mapType"] = "CV_32FC1";
        }
        stats["mode"] = mode_;
    }

private:
    std::string mode_ = "wave";
    double amount_ = 10.0, period_ = 60.0;
    bool fixed_ = false;
};

// ---------- 亚像素取块 ----------
class PatchOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"patch", "亚像素取块", "几何",
                        {mkInt("cx", "中心 X %", 0, 100, 50, "int", "slider", true),
                         mkInt("cy", "中心 Y %", 0, 100, 50, "int", "slider", true),
                         mkInt("w", "宽 px", 8, 2048, 200),
                         mkInt("h", "高 px", 8, 2048, 200)}};
        return i;
    }
    void setParams(const json& p) override {
        cx_ = pInt(p, "cx", 50, 0, 100);
        cy_ = pInt(p, "cy", 50, 0, 100);
        w_ = pInt(p, "w", 200, 8, 2048);
        h_ = pInt(p, "h", 200, 8, 2048);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        const cv::Point2f center(in.cols * cx_ / 100.0f, in.rows * cy_ / 100.0f);
        // 允许中心落在像素之间，输出仍是整数尺寸
        cv::getRectSubPix(in, cv::Size(w_, h_), center, out, in.type());
        stats["outWidth"] = out.cols;
        stats["outHeight"] = out.rows;
        stats["cx"] = center.x;
        stats["cy"] = center.y;
    }
private:
    int cx_ = 50, cy_ = 50, w_ = 200, h_ = 200;
};

inline void registerGeoOps(Registry& r) {
    r.add("rotate",      [] { return std::make_unique<RotateOp>(); });
    r.add("flip",        [] { return std::make_unique<FlipOp>(); });
    r.add("crop",        [] { return std::make_unique<CropOp>(); });
    r.add("pad",         [] { return std::make_unique<PadOp>(); });
    r.add("perspective", [] { return std::make_unique<PerspectiveOp>(); });
    r.add("polar",       [] { return std::make_unique<PolarOp>(); });
    r.add("pyramid",     [] { return std::make_unique<PyramidOp>(); });
    r.add("transpose",   [] { return std::make_unique<TransposeOp>(); });
    r.add("remap",       [] { return std::make_unique<RemapOp>(); });
    r.add("patch",       [] { return std::make_unique<PatchOp>(); });
}

} // namespace ops
