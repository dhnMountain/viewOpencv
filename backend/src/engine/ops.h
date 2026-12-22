#pragma once
#include "assets.h"
#include "node.h"
#include "ops_control.h"
#include "ops_measure.h"
#include "ops_recognition.h"
#include "ops_vision.h"
#include "param.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <sstream>

namespace ops {

// 参数构造与通道助手统一来自 param.h
// ---------- 灰度化 ----------
class GrayOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"gray", "灰度化", "色彩", {}};
        return i;
    }
    void setParams(const json&) override {}
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        if (in.channels() == 3) cv::cvtColor(in, out, cv::COLOR_BGR2GRAY);
        else out = in;
        stats["channels"] = out.channels();
    }
};

// ---------- 高斯模糊 ----------
class GaussianOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"gaussian", "高斯模糊", "滤波",
                        {mkInt("ksize", "核大小", 1, 63, 5, "int", "slider", true, true),
                         mkFloat("sigma", "标准差 σ", 0.0, 20.0, 1.2, 0.1, true)}};
        return i;
    }
    void setParams(const json& p) override {
        ksize_ = oddInt(pInt(p, "ksize", 5, 1, 63), 1, 63);
        sigma_ = pNum(p, "sigma", 1.2, 0.0, 20.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::GaussianBlur(in, out, cv::Size(ksize_, ksize_), sigma_);
        stats["ksize"] = ksize_;
    }
private:
    int ksize_ = 5;
    double sigma_ = 1.2;
};

// ---------- Canny ----------
class CannyOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"canny", "Canny 边缘", "边缘",
                        {mkInt("low", "低阈值", 0, 500, 100, "int", "slider", true),
                         mkInt("high", "高阈值", 0, 500, 200, "int", "slider", true),
                         mkEnum("aperture", "孔径", {"3", "5", "7"}, "3")}};
        return i;
    }
    void setParams(const json& p) override {
        low_ = pInt(p, "low", 100, 0, 500);
        high_ = pInt(p, "high", 200, 0, 500);
        if (high_ < low_) std::swap(low_, high_);
        // schema 用字符串枚举 {"3","5","7"}；兼容字符串与数字两种形式，
        // 之前用 pInt 读字符串会静默回落 3，孔径参数完全失效
        if (p.is_object() && p.contains("aperture")) {
            const json& a = p["aperture"];
            if (a.is_string()) aperture_ = std::atoi(a.get<std::string>().c_str());
            else if (a.is_number()) aperture_ = a.get<int>();
        }
        if (aperture_ < 3 || aperture_ > 7) aperture_ = 3;
        if (aperture_ % 2 == 0) aperture_ = 3;
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray;
        if (in.channels() == 3) cv::cvtColor(in, gray, cv::COLOR_BGR2GRAY);
        else gray = in;
        cv::Canny(gray, out, low_, high_, aperture_);
        stats["edgePixels"] = cv::countNonZero(out);
    }
private:
    int low_ = 100, high_ = 200, aperture_ = 3;
};

// ---------- 二值化 ----------
class ThresholdOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"threshold", "二值化", "阈值",
                        {mkEnum("mode", "模式", {"binary", "otsu", "adaptive"}, "binary", true),
                         mkInt("value", "阈值", 0, 255, 128, "int", "slider", true),
                         mkInt("maxval", "最大值", 1, 255, 255),
                         mkBool("invert", "反相输出", false),
                         mkInt("blockSize", "自适应窗口", 3, 99, 31, "int", "slider", false, true),
                         mkInt("adaptC", "自适应偏移 C", -20, 20, 5)}};
        return i;
    }
    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "binary");
        value_ = pInt(p, "value", 128, 0, 255);
        maxval_ = pInt(p, "maxval", 255, 1, 255);
        invert_ = pBool(p, "invert", false);
        blockSize_ = oddInt(pInt(p, "blockSize", 31, 3, 99), 3, 99);
        adaptC_ = pInt(p, "adaptC", 5, -20, 20);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray;
        if (in.channels() == 3) cv::cvtColor(in, gray, cv::COLOR_BGR2GRAY);
        else gray = in;
        const int type = invert_ ? cv::THRESH_BINARY_INV : cv::THRESH_BINARY;
        if (mode_ == "otsu") {
            cv::threshold(gray, out, 0, maxval_, type | cv::THRESH_OTSU);
        } else if (mode_ == "adaptive") {
            cv::adaptiveThreshold(gray, out, maxval_, cv::ADAPTIVE_THRESH_GAUSSIAN_C,
                                  type, blockSize_, adaptC_);
        } else {
            cv::threshold(gray, out, value_, maxval_, type);
        }
        stats["whitePixels"] = cv::countNonZero(out);
    }
private:
    std::string mode_ = "binary";
    int value_ = 128, maxval_ = 255, blockSize_ = 31, adaptC_ = 5;
    bool invert_ = false;
};

// ---------- 缩放 ----------
class ResizeOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"resize", "缩放", "几何",
                        {mkEnum("mode", "模式", {"percent", "width", "height"}, "percent", true),
                         mkInt("percent", "百分比", 10, 400, 100, "int", "slider", true),
                         mkInt("width", "目标宽度", 64, 4096, 640),
                         mkInt("height", "目标高度", 64, 4096, 480),
                         mkEnum("interp", "插值", {"linear", "nearest", "cubic", "area", "lanczos"}, "linear")}};
        return i;
    }
    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "percent");
        percent_ = pInt(p, "percent", 100, 10, 400);
        width_ = pInt(p, "width", 640, 64, 4096);
        height_ = pInt(p, "height", 480, 64, 4096);
        interp_ = pStr(p, "interp", "linear");
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        int method = interp_ == "nearest" ? cv::INTER_NEAREST
                   : interp_ == "cubic"   ? cv::INTER_CUBIC
                   : interp_ == "area"    ? cv::INTER_AREA
                   : interp_ == "lanczos" ? cv::INTER_LANCZOS4
                                          : cv::INTER_LINEAR;
        if (mode_ == "width") {
            double s = static_cast<double>(width_) / std::max(1, in.cols);
            cv::resize(in, out, cv::Size(), s, s, method);
        } else if (mode_ == "height") {
            double s = static_cast<double>(height_) / std::max(1, in.rows);
            cv::resize(in, out, cv::Size(), s, s, method);
        } else {
            double s = percent_ / 100.0;
            cv::resize(in, out, cv::Size(), s, s, method);
        }
        stats["outWidth"] = out.cols;
        stats["outHeight"] = out.rows;
    }
private:
    std::string mode_ = "percent", interp_ = "linear";
    int percent_ = 100, width_ = 640, height_ = 480;
};

// ---------- 反色 ----------
class InvertOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"invert", "反色", "色彩", {}};
        return i;
    }
    void setParams(const json&) override {}
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::bitwise_not(in, out);
        stats["channels"] = out.channels();
    }
};

// ---------- 模板匹配（灰度匹配 · 对齐 VisionMaster：旋转 + 金字塔 + 亚像素） ----------
class TemplateMatchOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"template_match", "模板匹配", "匹配",
                        {assetParam(),
                         maskParam(),
                         mkEnum("method", "匹配方法", {"ccoeff", "ccorr", "sqdiff"}, "ccoeff", true),
                         mkFloat("threshold", "最小匹配分数", 0.0, 1.0, 0.7, 0.01, true),
                         mkInt("maxCount", "最多命中", 1, 1000, 5),
                         mkFloat("scaleMin", "最小尺度", 0.25, 2.0, 1.0, 0.05, true),
                         mkFloat("scaleMax", "最大尺度", 0.25, 2.0, 1.0, 0.05, true),
                         mkInt("scaleSteps", "尺度采样数", 1, 32, 1),
                         mkFloat("angleMin", "起始角度", -180, 180, 0, 1, true),
                         mkFloat("angleMax", "终止角度", -180, 180, 0, 1, true),
                         mkFloat("angleStep", "角度步长", 0.1, 45, 5, 0.1),
                         mkInt("pyramid", "金字塔层数", 1, 4, 1),
                         mkFloat("maxOverlap", "最大重叠率 %", 0, 100, 30, 1),
                         mkEnum("searchMode", "搜索区域", {"all", "roi"}, "all"),
                         mkFloat("roiX", "ROI X %", 0, 100, 0, 0.5),
                         mkFloat("roiY", "ROI Y %", 0, 100, 0, 0.5),
                         mkFloat("roiW", "ROI 宽 %", 0, 100, 100, 0.5),
                         mkFloat("roiH", "ROI 高 %", 0, 100, 100, 0.5),
                         mkEnum("sort", "排序", {"score", "x", "y", "angle"}, "score"),
                         mkBool("subpixel", "亚像素精修", false),
                         mkInt("timeoutMs", "超时 ms", 0, 10000, 0),
                         mkBool("draw", "画框", true),
                         mkBool("drawCenter", "绘制中心与坐标", false),
                         mkBool("drawAngle", "绘制角度", false),
                         mkBool("drawIndex", "绘制序号", false)}};
        return i;
    }

    void setParams(const json& p) override {
        assetId_ = pStr(p, "asset", "");
        maskId_ = pStr(p, "mask", "");
        method_ = pStr(p, "method", "ccoeff");
        threshold_ = pNum(p, "threshold", 0.7, 0.0, 1.0);
        maxCount_ = pInt(p, "maxCount", 5, 1, 1000);
        scaleMin_ = pNum(p, "scaleMin", 1.0, 0.25, 2.0);
        scaleMax_ = pNum(p, "scaleMax", 1.0, 0.25, 2.0);
        if (scaleMin_ > scaleMax_) std::swap(scaleMin_, scaleMax_);
        scaleSteps_ = pInt(p, "scaleSteps", 1, 1, 32);
        angleMin_ = pNum(p, "angleMin", 0.0, -180.0, 180.0);
        angleMax_ = pNum(p, "angleMax", 0.0, -180.0, 180.0);
        angleStep_ = pNum(p, "angleStep", 5.0, 0.1, 45.0);
        pyramid_ = pInt(p, "pyramid", 1, 1, 4);
        maxOverlap_ = pNum(p, "maxOverlap", 30.0, 0.0, 100.0);
        searchMode_ = pStr(p, "searchMode", "all");
        roiX_ = pNum(p, "roiX", 0.0, 0.0, 100.0);
        roiY_ = pNum(p, "roiY", 0.0, 0.0, 100.0);
        roiW_ = pNum(p, "roiW", 100.0, 0.0, 100.0);
        roiH_ = pNum(p, "roiH", 100.0, 0.0, 100.0);
        sort_ = pStr(p, "sort", "score");
        subpixel_ = pBool(p, "subpixel", false);
        timeoutMs_ = pInt(p, "timeoutMs", 0, 0, 10000);
        draw_ = pBool(p, "draw", true);
        drawCenter_ = pBool(p, "drawCenter", false);
        drawAngle_ = pBool(p, "drawAngle", false);
        drawIndex_ = pBool(p, "drawIndex", false);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat tpl = AssetStore::instance().image(assetId_);
        if (tpl.empty()) {
            out = in;
            stats["error"] = "模板缺失: " + assetId_;
            return;
        }

        cv::Mat gray, tplGray;
        if (in.channels() == 3) cv::cvtColor(in, gray, cv::COLOR_BGR2GRAY);
        else gray = in;
        if (tpl.channels() == 3) cv::cvtColor(tpl, tplGray, cv::COLOR_BGR2GRAY);
        else tplGray = tpl;

        if (tplGray.cols > gray.cols || tplGray.rows > gray.rows) {
            out = in;
            stats["error"] = "模板大于输入图像";
            return;
        }

        // v2 路径：启用角度搜索、金字塔粗到精或模板掩膜；否则走旧实现（行为逐位不变）
        const double angleLo = std::min(angleMin_, angleMax_);
        const double angleHi = std::max(angleMin_, angleMax_);
        if (pyramid_ >= 2 || angleHi - angleLo >= 0.01 || !maskId_.empty()) {
            applyV2(in, gray, tplGray, out, stats);
            return;
        }

        int method = cv::TM_CCOEFF_NORMED;
        bool higherBetter = true;
        if (method_ == "ccorr") method = cv::TM_CCORR_NORMED;
        else if (method_ == "sqdiff") { method = cv::TM_SQDIFF_NORMED; higherBetter = false; }

        // ---- 多尺度搜索：每个尺度独立提取命中再合并，不同尺寸的多个目标都能出 ----
        // 默认 scaleMin=scaleMax=1.0 单尺度，行为与旧版一致
        cv::Mat canvas;
        if (in.channels() == 1) cv::cvtColor(in, canvas, cv::COLOR_GRAY2BGR);
        else canvas = in.clone();

        json findings = json::array();
        double best = 0.0;
        double topScore = 0.0;   // 不论是否过阈值，记录最高分，用于未命中提示
        double bestScale = 1.0;

        // 线宽与字号跟随图像宽度自适应，缩放到预览尺寸后仍然看得清
        const int lineTh = std::max(2, static_cast<int>(canvas.cols / 460.0));
        const double labelScale = std::max(0.55, canvas.cols / 900.0);
        const int labelTh = std::max(1, static_cast<int>(labelScale * 2));

        std::vector<double> scales;
        if (scaleSteps_ <= 1 || (scaleMin_ >= 0.999 && scaleMax_ <= 1.001)) {
            scales.push_back(1.0);
        } else {
            for (int i = 0; i < scaleSteps_; ++i)
                scales.push_back(scaleMin_ + (scaleMax_ - scaleMin_) * i / std::max(1, scaleSteps_ - 1));
        }

        bool anyScale = false;
        struct MatchCand { double score; cv::Rect r; double scale; };
        std::vector<MatchCand> cands;
        for (double s : scales) {
            cv::Mat t;
            if (std::abs(s - 1.0) < 1e-6) t = tplGray;
            else cv::resize(tplGray, t, cv::Size(), s, s,
                            s < 1.0 ? cv::INTER_AREA : cv::INTER_CUBIC);
            if (t.cols < 8 || t.rows < 8 || t.cols > gray.cols || t.rows > gray.rows)
                continue;
            anyScale = true;
            cv::Mat res;
            cv::matchTemplate(gray, t, res, method);

            // 该尺度上的多命中提取（取峰值 + 尺度内邻域抑制）
            for (int k = 0; k < maxCount_; ++k) {
                double minv = 0, maxv = 0;
                cv::Point minl, maxl;
                cv::minMaxLoc(res, &minv, &maxv, &minl, &maxl);
                double score = higherBetter ? maxv : 1.0 - minv;
                cv::Point loc = higherBetter ? maxl : minl;
                if (score > topScore) topScore = score;
                if (score < threshold_) break;
                cands.push_back({score, cv::Rect(loc.x, loc.y, t.cols, t.rows), s});

                // 抑制邻域，避免重复命中同一目标
                cv::Rect r = cands.back().r;
                int mx = std::max(0, r.x - r.width / 2);
                int my = std::max(0, r.y - r.height / 2);
                int mw = std::min(res.cols - mx, r.width * 2);
                int mh = std::min(res.rows - my, r.height * 2);
                if (mw > 0 && mh > 0) {
                    cv::rectangle(res, cv::Rect(mx, my, mw, mh),
                                  higherBetter ? -1.0 : 1.0, cv::FILLED);
                }
            }
        }
        if (!anyScale) {
            out = in;
            stats["error"] = "所有尺度下模板均大于输入图像";
            return;
        }

        // 全局 NMS：多尺度时同一目标会在相邻尺度重复命中，按分数降序做 IoU 抑制
        std::sort(cands.begin(), cands.end(),
                  [](const MatchCand& a, const MatchCand& b) { return a.score > b.score; });
        std::vector<MatchCand> keep;
        for (const auto& c : cands) {
            bool dup = false;
            for (const auto& k : keep) {
                const double inter = static_cast<double>((c.r & k.r).area());
                const double uni = static_cast<double>(c.r.area() + k.r.area()) - inter;
                if (uni > 0 && inter / uni > 0.3) { dup = true; break; }
            }
            if (!dup) keep.push_back(c);
            if (static_cast<int>(keep.size()) >= maxCount_) break;
        }
        for (const auto& c : keep) {
            findings.push_back({{"label", assetId_},
                                {"score", c.score},
                                {"scale", c.scale},
                                {"x", c.r.x}, {"y", c.r.y}, {"w", c.r.width}, {"h", c.r.height}});
            if (c.score > best) { best = c.score; bestScale = c.scale; }
            if (draw_) {
                cv::rectangle(canvas, c.r, cv::Scalar(0, 220, 120), lineTh);
                std::ostringstream oss;
                oss.setf(std::ios::fixed);
                oss.precision(2);
                oss << c.score;
                const int baseY = std::max(static_cast<int>(14 + labelScale * 18), c.r.y - 8);
                cv::putText(canvas, oss.str(), cv::Point(c.r.x, baseY),
                            cv::FONT_HERSHEY_SIMPLEX, labelScale, cv::Scalar(0, 220, 120),
                            labelTh, cv::LINE_AA);
            }
        }
        if (scales.size() > 1) stats["scale"] = bestScale;

        // 未命中：整帧红色边框 + 分数提示，一眼能看出"这次没找到"
        if (draw_ && findings.empty()) {
            const cv::Scalar red(64, 64, 235);
            cv::rectangle(canvas, cv::Rect(0, 0, canvas.cols - 1, canvas.rows - 1), red,
                          lineTh + 2);
            std::ostringstream oss;
            oss.setf(std::ios::fixed);
            oss.precision(2);
            oss << "NO MATCH  " << topScore << " < " << threshold_;
            // 文字垫一层暗底，避免落在亮背景上看不清
            int baseline = 0;
            const cv::Size ts = cv::getTextSize(oss.str(), cv::FONT_HERSHEY_SIMPLEX,
                                                labelScale, labelTh, &baseline);
            const cv::Rect band(10, 10, ts.width + 20, ts.height + 20);
            cv::Mat roi = canvas(cv::Rect(band.x, band.y,
                                          std::min(band.width, canvas.cols - band.x),
                                          std::min(band.height, canvas.rows - band.y)));
            roi.convertTo(roi, -1, 0.35, 0);           // 压暗一层
            cv::putText(canvas, oss.str(), cv::Point(band.x + 10, band.y + ts.height + 8),
                        cv::FONT_HERSHEY_SIMPLEX, labelScale, red, labelTh, cv::LINE_AA);
        }

        out = canvas;
        stats["count"] = static_cast<int>(findings.size());
        stats["best"] = best;
        stats["topScore"] = topScore;
        stats["hit"] = !findings.empty();
        if (!assetId_.empty()) {
            auto meta = AssetStore::instance().meta(assetId_);
            if (meta.is_object()) stats["template"] = meta.value("name", assetId_);
        }
    }

    // ---------------- v2：旋转 + 金字塔灰度匹配（对齐 VisionMaster） ----------------
    struct GMatch {
        double score, cx, cy, w, h, angle;
        int si;
    };

    bool higherBetter() const { return method_ != "sqdiff"; }
    int methodId() const {
        if (method_ == "ccorr") return cv::TM_CCORR_NORMED;
        if (method_ == "sqdiff") return cv::TM_SQDIFF_NORMED;
        return cv::TM_CCOEFF_NORMED;
    }

    // 模板绕中心旋转（画布扩到旋转外接框，边缘复制填充）
    // 注意：getRotationMatrix2D 的正角在图像坐标系（y 向下）中为逆时针，
    // 与项目约定的角度方向（obbCorners/drawAngle 用的 cos/sin 数学式，y 向下为顺时针）相反，
    // 因此这里取负号，使匹配输出的角度与 OBB/绘制约定一致。
    static cv::Mat rotateTpl(const cv::Mat& tpl, double angleDeg) {
        if (std::fabs(angleDeg) < 1e-6) return tpl;
        const double a = angleDeg * CV_PI / 180.0;
        const int w = tpl.cols, h = tpl.rows;
        const int bw = static_cast<int>(std::ceil(w * std::fabs(std::cos(a)) + h * std::fabs(std::sin(a))));
        const int bh = static_cast<int>(std::ceil(w * std::fabs(std::sin(a)) + h * std::fabs(std::cos(a))));
        cv::Mat M = cv::getRotationMatrix2D(cv::Point2f(w / 2.0f, h / 2.0f), -angleDeg, 1.0);
        M.at<double>(0, 2) += (bw - w) / 2.0;
        M.at<double>(1, 2) += (bh - h) / 2.0;
        cv::Mat out(bh, bw, tpl.type());
        cv::warpAffine(tpl, out, M, cv::Size(bw, bh), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        return out;
    }

    static void rotateMask(const cv::Mat& mask, double angleDeg, cv::Mat& out) {
        if (std::fabs(angleDeg) < 1e-6) {
            out = mask;
            return;
        }
        const double a = angleDeg * CV_PI / 180.0;
        const int w = mask.cols, h = mask.rows;
        const int bw = static_cast<int>(std::ceil(w * std::fabs(std::cos(a)) + h * std::fabs(std::sin(a))));
        const int bh = static_cast<int>(std::ceil(w * std::fabs(std::sin(a)) + h * std::fabs(std::cos(a))));
        cv::Mat M = cv::getRotationMatrix2D(cv::Point2f(w / 2.0f, h / 2.0f), -angleDeg, 1.0);
        M.at<double>(0, 2) += (bw - w) / 2.0;
        M.at<double>(1, 2) += (bh - h) / 2.0;
        out = cv::Mat(bh, bw, CV_8U, cv::Scalar(0));
        // 与 rotateTpl 一致用边缘复制填充，保证「全白掩膜」等价于无掩膜（掩膜仅屏蔽模板内部指定区）
        cv::warpAffine(mask, out, M, cv::Size(bw, bh), cv::INTER_NEAREST, cv::BORDER_REPLICATE);
        cv::threshold(out, out, 127, 255, cv::THRESH_BINARY);
    }

    // 评估匹配响应图：无掩膜走 OpenCV matchTemplate；有掩膜用加权 NCC/相关/平方差
    // 返回语义与 OpenCV 对应 method 一致（sqdiff 为越小越好原值）
    static cv::Mat evalMatch(const cv::Mat& img, const cv::Mat& tpl, const cv::Mat& mask,
                             int method) {
        cv::Mat res;
        if (mask.empty()) {
            cv::matchTemplate(img, tpl, res, method);
            return res;
        }
        cv::Mat I, I2, T, W;
        img.convertTo(I, CV_32F);
        cv::multiply(I, I, I2);
        tpl.convertTo(T, CV_32F);
        mask.convertTo(W, CV_32F, 1.0 / 255.0);
        double sumW = 0, sumWT = 0, sumWT2 = 0;
        for (int y = 0; y < T.rows; ++y) {
            const float* t = T.ptr<float>(y);
            const float* w = W.ptr<float>(y);
            for (int x = 0; x < T.cols; ++x) {
                if (w[x] <= 0.5f) continue;
                const double tv = t[x];
                sumW += 1.0;
                sumWT += tv;
                sumWT2 += tv * tv;
            }
        }
        const int rw = img.cols - tpl.cols + 1;
        const int rh = img.rows - tpl.rows + 1;
        res.create(rh, rw, CV_32F);
        if (sumW < 8.0 || rw <= 0 || rh <= 0) {
            res.setTo(method == cv::TM_SQDIFF_NORMED ? 1.0f : -1.0f);
            return res;
        }
        cv::Mat B;
        cv::matchTemplate(I2, W, B, cv::TM_CCORR);
        if (method == cv::TM_CCOEFF_NORMED) {
            const double meanT = sumWT / sumW;
            const double varT = sumWT2 - sumW * meanT * meanT;
            if (varT < 1e-6) {
                res.setTo(-1.0f);
                return res;
            }
            cv::Mat Tz(T.size(), CV_32F, cv::Scalar(0));
            for (int y = 0; y < T.rows; ++y) {
                const float* t = T.ptr<float>(y);
                const float* w = W.ptr<float>(y);
                float* o = Tz.ptr<float>(y);
                for (int x = 0; x < T.cols; ++x)
                    if (w[x] > 0.5f) o[x] = static_cast<float>(t[x] - meanT);
            }
            cv::Mat C, A;
            cv::matchTemplate(I, Tz, C, cv::TM_CCORR);
            cv::matchTemplate(I, W, A, cv::TM_CCORR);
            for (int y = 0; y < rh; ++y) {
                const float* a = A.ptr<float>(y);
                const float* b = B.ptr<float>(y);
                const float* c = C.ptr<float>(y);
                float* o = res.ptr<float>(y);
                for (int x = 0; x < rw; ++x) {
                    const double av = a[x], bv = b[x], cv = c[x];
                    const double varI = bv - av * av / sumW;
                    const double den = std::sqrt(std::max(varI, 0.0) * varT);
                    double v = (den > 1e-9) ? (cv / den) : -1.0;
                    o[x] = static_cast<float>(std::clamp(v, -1.0, 1.0));
                }
            }
            return res;
        }
        const double sumT2 = sumWT2;
        cv::Mat Tw(T.size(), CV_32F, cv::Scalar(0));
        for (int y = 0; y < T.rows; ++y) {
            const float* t = T.ptr<float>(y);
            const float* w = W.ptr<float>(y);
            float* o = Tw.ptr<float>(y);
            for (int x = 0; x < T.cols; ++x)
                if (w[x] > 0.5f) o[x] = t[x];
        }
        cv::Mat C;
        cv::matchTemplate(I, Tw, C, cv::TM_CCORR);
        const bool sq = (method == cv::TM_SQDIFF_NORMED);
        for (int y = 0; y < rh; ++y) {
            const float* b = B.ptr<float>(y);
            const float* c = C.ptr<float>(y);
            float* o = res.ptr<float>(y);
            for (int x = 0; x < rw; ++x) {
                const double bv = b[x], cv = c[x];
                const double den = std::sqrt(std::max(sumT2, 0.0) * std::max(bv, 0.0));
                double v;
                if (sq) {
                    v = (den > 1e-9) ? ((sumT2 + bv - 2.0 * cv) / den) : 1.0;
                    v = std::clamp(v, 0.0, 1.0);
                } else {
                    v = (den > 1e-9) ? (cv / den) : 0.0;
                    v = std::clamp(v, 0.0, 1.0);
                }
                o[x] = static_cast<float>(v);
            }
        }
        return res;
    }

    static void cornersOf(double cx, double cy, double w, double h, double deg,
                          cv::Point2f out[4]) {
        const double a = deg * CV_PI / 180.0;
        const double c = std::cos(a), s = std::sin(a);
        const double dxw = w / 2.0 * c, dyw = w / 2.0 * s;
        const double dxh = -h / 2.0 * s, dyh = h / 2.0 * c;
        out[0] = cv::Point2f(static_cast<float>(cx + dxw + dxh), static_cast<float>(cy + dyw + dyh));
        out[1] = cv::Point2f(static_cast<float>(cx + dxw - dxh), static_cast<float>(cy + dyw - dyh));
        out[2] = cv::Point2f(static_cast<float>(cx - dxw - dxh), static_cast<float>(cy - dyw - dyh));
        out[3] = cv::Point2f(static_cast<float>(cx - dxw + dxh), static_cast<float>(cy - dyw + dyh));
    }

    static double rotIoU(double cx1, double cy1, double w1, double h1, double a1,
                         double cx2, double cy2, double w2, double h2, double a2) {
        cv::Point2f pa[4], pb[4];
        cornersOf(cx1, cy1, w1, h1, a1, pa);
        cornersOf(cx2, cy2, w2, h2, a2, pb);
        std::vector<cv::Point2f> va(pa, pa + 4), vb(pb, pb + 4);
        std::vector<cv::Point2f> inter;
        cv::intersectConvexConvex(va, vb, inter);
        const double interArea = inter.empty() ? 0.0 : std::fabs(cv::contourArea(inter));
        const double areaA = w1 * h1, areaB = w2 * h2;
        const double uni = areaA + areaB - interArea;
        if (interArea <= 0.0 || uni <= 1e-6) return 0.0;
        return interArea / uni;
    }

    static double parabola(double l, double c, double r) {
        const double den = l - 2 * c + r;
        if (std::fabs(den) < 1e-12) return 0.0;
        return std::clamp(0.5 * (l - r) / den, -0.5, 0.5);
    }

    // 非均匀三点抛物线顶点（绝对坐标；x0<x1<x2），不钳制偏移
    static bool parabolaVertexRaw(double x0, double f0, double x1, double f1,
                                  double x2, double f2, double& xv) {
        const double dl = x1 - x0, dr = x2 - x1;
        if (dl <= 1e-9 || dr <= 1e-9) return false;
        const double u = f0 - f1, v = f2 - f1;
        const double den = 2.0 * (v * dl + u * dr);
        if (std::fabs(den) < 1e-12) return false;
        xv = x1 + (u * dr * dr - v * dl * dl) / den;
        return true;
    }

    static void hudText(cv::Mat& img, const std::string& text, cv::Point org, cv::Scalar col,
                        double scale) {
        cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(8, 10, 14), 3,
                    cv::LINE_AA);
        cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, col, 1, cv::LINE_AA);
    }

    static std::vector<double> sampleAngles(double a0, double a1, double step) {
        if (a0 > a1) std::swap(a0, a1);
        std::vector<double> v;
        if (a1 - a0 < 0.01) {
            v.push_back((a0 + a1) / 2.0);
            return v;
        }
        step = std::max(0.1, step);
        for (double a = a0; a < a1 - 1e-9; a += step) v.push_back(a);
        v.push_back(a1);
        return v;
    }

    void applyV2(const cv::Mat& inColor, const cv::Mat& grayIn, const cv::Mat& tplGray,
                 cv::Mat& out, json& stats) {
        const auto t0 = std::chrono::steady_clock::now();
        bool timeoutHit = false;
        auto timedOut = [&]() {
            if (timeoutMs_ <= 0) return false;
            const auto el = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            if (el >= timeoutMs_) {
                timeoutHit = true;
                return true;
            }
            return false;
        };

        // 模板掩膜（可选）：与模板同尺寸，非零=参与匹配，0=屏蔽
        cv::Mat maskBin;
        if (!maskId_.empty()) {
            cv::Mat maskRaw = AssetStore::instance().image(maskId_);
            if (maskRaw.empty()) {
                out = inColor;
                stats["error"] = "模板掩膜缺失: " + maskId_;
                return;
            }
            cv::Mat maskGray;
            if (maskRaw.channels() == 4) cv::cvtColor(maskRaw, maskGray, cv::COLOR_BGRA2GRAY);
            else if (maskRaw.channels() == 3) cv::cvtColor(maskRaw, maskGray, cv::COLOR_BGR2GRAY);
            else maskGray = maskRaw;
            if (maskGray.size() != tplGray.size()) {
                out = inColor;
                stats["error"] = "模板掩膜尺寸需与模板一致";
                return;
            }
            cv::threshold(maskGray, maskBin, 0, 255, cv::THRESH_BINARY);
            if (cv::countNonZero(maskBin) < 16) {
                out = inColor;
                stats["error"] = "模板掩膜有效区域过小";
                return;
            }
        }

        // 搜索 ROI（百分比）
        cv::Mat gray = grayIn;
        cv::Point roiOff(0, 0);
        if (searchMode_ == "roi") {
            const int rx = std::clamp(static_cast<int>(std::lround(roiX_ / 100.0 * grayIn.cols)), 0, grayIn.cols - 1);
            const int ry = std::clamp(static_cast<int>(std::lround(roiY_ / 100.0 * grayIn.rows)), 0, grayIn.rows - 1);
            const int rw = std::clamp(static_cast<int>(std::lround(roiW_ / 100.0 * grayIn.cols)), 8, grayIn.cols - rx);
            const int rh = std::clamp(static_cast<int>(std::lround(roiH_ / 100.0 * grayIn.rows)), 8, grayIn.rows - ry);
            gray = grayIn(cv::Rect(rx, ry, rw, rh)).clone();
            roiOff = cv::Point(rx, ry);
        }

        // 粗搜降采样系数（保证模板顶层 ≥ 8px）
        int f = 1;
        for (int i = 1; i < pyramid_; ++i) f *= 2;
        while (f > 1 && (tplGray.cols / f < 8 || tplGray.rows / f < 8)) f /= 2;

        std::vector<double> angles = sampleAngles(angleMin_, angleMax_, angleStep_);
        std::vector<double> scales;
        if (scaleSteps_ <= 1 || (scaleMin_ >= 0.999 && scaleMax_ <= 1.001)) scales.push_back(1.0);
        else
            for (int i = 0; i < scaleSteps_; ++i)
                scales.push_back(scaleMin_ + (scaleMax_ - scaleMin_) * i / std::max(1, scaleSteps_ - 1));

        // 原始（未旋转）模板按尺度缓存：输出几何（w0×h0）必须与匹配用的旋转画布分离
        std::vector<cv::Size> baseSz(scales.size(), tplGray.size());
        std::map<int, cv::Mat> baseCache;
        auto baseFor = [&](int si) -> cv::Mat {
            auto it = baseCache.find(si);
            if (it != baseCache.end()) return it->second;
            const double s = scales[si];
            cv::Mat b;
            if (std::fabs(s - 1.0) <= 1e-6) b = tplGray;
            else cv::resize(tplGray, b, cv::Size(), s, s, s < 1.0 ? cv::INTER_AREA : cv::INTER_CUBIC);
            baseCache[si] = b;
            baseSz[si] = b.size();
            return b;
        };
        // 缩放 + 旋转模板缓存（旋转画布仅用于相关计算，外接尺寸不是目标框）
        std::map<std::pair<int, double>, cv::Mat> tplCache;
        auto tplFor = [&](int si, double angle) -> cv::Mat {
            auto k = std::make_pair(si, angle);
            auto it = tplCache.find(k);
            if (it != tplCache.end()) return it->second;
            cv::Mat base = baseFor(si);
            cv::Mat r = rotateTpl(base, angle);
            tplCache[k] = r;
            return r;
        };
        // 掩膜随模板同步缩放/旋转（扩边区域权重 0）
        std::map<int, cv::Mat> baseMaskCache;
        auto baseMaskFor = [&](int si) -> cv::Mat {
            if (maskBin.empty()) return cv::Mat();
            auto it = baseMaskCache.find(si);
            if (it != baseMaskCache.end()) return it->second;
            const double s = scales[si];
            cv::Mat m;
            if (std::fabs(s - 1.0) <= 1e-6) m = maskBin;
            else {
                cv::Mat baseT = baseFor(si);
                cv::resize(maskBin, m, baseT.size(), 0, 0, cv::INTER_NEAREST);
                cv::threshold(m, m, 127, 255, cv::THRESH_BINARY);
            }
            baseMaskCache[si] = m;
            return m;
        };
        std::map<std::pair<int, double>, cv::Mat> maskCache;
        auto maskFor = [&](int si, double angle) -> cv::Mat {
            if (maskBin.empty()) return cv::Mat();
            auto k = std::make_pair(si, angle);
            auto it = maskCache.find(k);
            if (it != maskCache.end()) return it->second;
            cv::Mat r;
            rotateMask(baseMaskFor(si), angle, r);
            maskCache[k] = r;
            return r;
        };
        auto maskAt = [&](int si, double angle, int g, const cv::Size& targetSize) -> cv::Mat {
            if (maskBin.empty()) return cv::Mat();
            cv::Mat mf = maskFor(si, angle);
            if (g <= 1) return mf;
            cv::Mat m;
            cv::resize(mf, m, targetSize, 0, 0, cv::INTER_NEAREST);
            cv::threshold(m, m, 127, 255, cv::THRESH_BINARY);
            return m;
        };

        // 灰度金字塔缓存
        std::map<int, cv::Mat> pyr;
        auto levelImg = [&](int g) -> cv::Mat {
            auto it = pyr.find(g);
            if (it == pyr.end()) {
                cv::Mat m;
                if (g <= 1) m = gray;
                else cv::resize(gray, m, cv::Size(), 1.0 / g, 1.0 / g, cv::INTER_AREA);
                pyr[g] = m;
            }
            return pyr[g];
        };

        const int mId = methodId();
        const bool hb = higherBetter();

        // ---- 粗搜：顶层、角度步长 ×3 且封顶 15°（防大步长欠采样）、剪枝 ≥ 阈值×0.85 ----
        struct Cand {
            double score, cx, cy, angle;
            int si;
        };
        std::vector<Cand> cands;
        const double coarseStep = std::clamp(angleStep_ * 3.0, 1.0, 15.0);
        // 精修半窗：覆盖粗层半步长（保证任意步长下真实角度落在精修窗内）
        const int refineK = (f > 1)
            ? std::max(2, static_cast<int>(std::ceil(coarseStep / (2.0 * angleStep_))))
            : 2;
        const double coarseThresh = threshold_ * 0.85;
        if (f > 1) {
            const std::vector<double> coarse = sampleAngles(angleMin_, angleMax_, coarseStep);
            const cv::Mat& imgC = levelImg(f);
            for (size_t si = 0; si < scales.size() && !timedOut(); ++si) {
                for (double a : coarse) {
                    if (timedOut()) break;
                    cv::Mat t = tplFor(static_cast<int>(si), a);
                    cv::Mat tc;
                    if (f > 1) cv::resize(t, tc, cv::Size(), 1.0 / f, 1.0 / f, cv::INTER_AREA);
                    else tc = t;
                    if (tc.cols < 8 || tc.rows < 8 || tc.cols > imgC.cols || tc.rows > imgC.rows)
                        continue;
                    cv::Mat mc = maskAt(static_cast<int>(si), a, f, tc.size());
                    cv::Mat res = evalMatch(imgC, tc, mc, mId);
                    for (int k = 0; k < maxCount_; ++k) {
                        double mv = 0;
                        cv::Point ml;
                        if (hb) cv::minMaxLoc(res, nullptr, &mv, nullptr, &ml);
                        else {
                            double mnv = 0;
                            cv::minMaxLoc(res, &mnv, nullptr, &ml, nullptr);
                            mv = 1.0 - mnv;
                        }
                        if (mv < coarseThresh) break;
                        cands.push_back({mv, (ml.x + tc.cols / 2.0) * f,
                                         (ml.y + tc.rows / 2.0) * f, a, static_cast<int>(si)});
                        int mx = std::max(0, ml.x - tc.cols / 2);
                        int my = std::max(0, ml.y - tc.rows / 2);
                        int mw = std::min(res.cols - mx, tc.cols * 2);
                        int mh = std::min(res.rows - my, tc.rows * 2);
                        if (mw > 0 && mh > 0)
                            cv::rectangle(res, cv::Rect(mx, my, mw, mh), hb ? -1.0 : 1.0,
                                          cv::FILLED);
                    }
                }
            }
        } else {
            // 无金字塔：每角度全图粗搜（等同精搜的前置）
            for (size_t si = 0; si < scales.size() && !timedOut(); ++si) {
                for (double a : angles) {
                    if (timedOut()) break;
                    cv::Mat t = tplFor(static_cast<int>(si), a);
                    if (t.cols < 8 || t.rows < 8 || t.cols > gray.cols || t.rows > gray.rows)
                        continue;
                    cv::Mat res = evalMatch(gray, t, maskFor(static_cast<int>(si), a), mId);
                    for (int k = 0; k < maxCount_; ++k) {
                        double mv = 0;
                        cv::Point ml;
                        if (hb) cv::minMaxLoc(res, nullptr, &mv, nullptr, &ml);
                        else {
                            double mnv = 0;
                            cv::minMaxLoc(res, &mnv, nullptr, &ml, nullptr);
                            mv = 1.0 - mnv;
                        }
                        if (mv < threshold_) break;
                        cands.push_back({mv, ml.x + t.cols / 2.0, ml.y + t.rows / 2.0, a,
                                         static_cast<int>(si)});
                        int mx = std::max(0, ml.x - t.cols / 2);
                        int my = std::max(0, ml.y - t.rows / 2);
                        int mw = std::min(res.cols - mx, t.cols * 2);
                        int mh = std::min(res.rows - my, t.rows * 2);
                        if (mw > 0 && mh > 0)
                            cv::rectangle(res, cv::Rect(mx, my, mw, mh), hb ? -1.0 : 1.0,
                                          cv::FILLED);
                    }
                }
            }
        }

        // 候选按分数排序 + 粗去重 + topN
        std::sort(cands.begin(), cands.end(),
                  [](const Cand& a, const Cand& b) { return a.score > b.score; });
        {
            std::vector<Cand> uniq;
            for (const auto& c : cands) {
                bool dup = false;
                for (const auto& u : uniq) {
                    const double d = std::hypot(c.cx - u.cx, c.cy - u.cy);
                    if (d < std::max(tplGray.cols, tplGray.rows) * 0.5 &&
                        std::fabs(c.angle - u.angle) < std::max(2.0, angleStep_ * 2.0)) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) uniq.push_back(c);
            }
            cands.swap(uniq);
        }
        const int topN = std::max(maxCount_, maxCount_ * 3);
        if (static_cast<int>(cands.size()) > topN) cands.resize(topN);

        // ---- 精修：逐层（顶层 → 1/1）局部 ROI，角度只在最优 ±2 步内细化 ----
        struct Gm {
            double score, cx, cy, w, h, angle;
            int si;
        };
        std::vector<Gm> results;
        for (const auto& cd : cands) {
            if (timedOut()) break;
            cv::Point2f c(static_cast<float>(cd.cx), static_cast<float>(cd.cy));
            double bestScore = cd.score, bestAngle = cd.angle;
            double bestW = 0, bestH = 0;
            cv::Mat lastRes;
            cv::Point lastLoc(0, 0);
            cv::Size lastTs(0, 0);
            std::vector<std::pair<double, double>> lastAngles;  // (angle, score)
            for (int g = f; g >= 1; g /= 2) {
                const cv::Mat& imgL = levelImg(g);
                cv::Mat tf = tplFor(cd.si, bestAngle);
                const int margin = static_cast<int>(std::max(tf.cols, tf.rows) * 0.25 / g) + 2;
                const int rw = std::min(tf.cols / g + margin * 2, imgL.cols);
                const int rh = std::min(tf.rows / g + margin * 2, imgL.rows);
                const int rx = std::clamp(static_cast<int>(std::lround(c.x / g)) - rw / 2, 0,
                                          std::max(0, imgL.cols - 8));
                const int ry = std::clamp(static_cast<int>(std::lround(c.y / g)) - rh / 2, 0,
                                          std::max(0, imgL.rows - 8));
                const int rw3 = std::min(rw, imgL.cols - rx);
                const int rh3 = std::min(rh, imgL.rows - ry);
                if (rw3 < 8 || rh3 < 8) break;
                const cv::Rect roiRect(rx, ry, rw3, rh3);
                const cv::Mat roi = imgL(roiRect);
                std::vector<double> as;
                for (int d = -refineK; d <= refineK; ++d) {
                    const double a = std::clamp(
                        bestAngle + d * angleStep_, std::min(angleMin_, angleMax_),
                        std::max(angleMin_, angleMax_));
                    bool ex = false;
                    for (double v : as)
                        if (std::fabs(v - a) < 1e-6) ex = true;
                    if (!ex) as.push_back(a);
                }
                double lBest = -1e9, lAngle = bestAngle;
                cv::Point lLoc(0, 0);
                cv::Size lTs(0, 0);
                cv::Mat lRes;
                lastAngles.clear();
                for (double a : as) {
                    if (timedOut()) break;
                    cv::Mat tf2 = tplFor(cd.si, a);
                    cv::Mat tg;
                    if (g > 1) cv::resize(tf2, tg, cv::Size(), 1.0 / g, 1.0 / g, cv::INTER_AREA);
                    else tg = tf2;
                    if (tg.cols < 8 || tg.rows < 8 || tg.cols > roi.cols || tg.rows > roi.rows)
                        continue;
                    cv::Mat mg = maskAt(cd.si, a, g, tg.size());
                    cv::Mat res = evalMatch(roi, tg, mg, mId);
                    double mv = 0;
                    cv::Point ml;
                    if (hb) cv::minMaxLoc(res, nullptr, &mv, nullptr, &ml);
                    else {
                        double mnv = 0;
                        cv::minMaxLoc(res, &mnv, nullptr, &ml, nullptr);
                        mv = 1.0 - mnv;
                    }
                    lastAngles.emplace_back(a, mv);
                    if (mv > lBest) {
                        lBest = mv;
                        lAngle = a;
                        lLoc = ml;
                        lTs = tg.size();
                        lRes = res;
                    }
                }
                if (lBest > -1e8) {
                    bestScore = lBest;
                    bestAngle = lAngle;
                    c = cv::Point2f((roiRect.x + lLoc.x + lTs.width / 2.0f) * g + roiOff.x,
                                    (roiRect.y + lLoc.y + lTs.height / 2.0f) * g + roiOff.y);
                    // 真实 footprint 尺寸 = 未旋转的缩放模板尺寸（不能用扩边后的旋转画布）
                    bestW = baseSz[cd.si].width;
                    bestH = baseSz[cd.si].height;
                    if (g == 1) {
                        lastRes = lRes;
                        lastLoc = lLoc;
                        lastTs = lTs;
                    }
                }
                if (g == 1) break;
            }
            if (bestW <= 0) continue;

            // 亚像素（x/y 用最终得分面，angle 用三个角度的得分）
            double dx = 0, dy = 0, dAng = 0;
            bool boundaryFit = false;
            if (subpixel_) {
                if (!lastRes.empty() && lastLoc.x > 0 && lastLoc.y > 0 &&
                    lastLoc.x < lastRes.cols - 1 && lastLoc.y < lastRes.rows - 1) {
                    const float* row = lastRes.ptr<float>(lastLoc.y);
                    dx = parabola(row[lastLoc.x - 1], row[lastLoc.x], row[lastLoc.x + 1]);
                    const float* rm1 = lastRes.ptr<float>(lastLoc.y - 1);
                    const float* rp1 = lastRes.ptr<float>(lastLoc.y + 1);
                    dy = parabola(rm1[lastLoc.x], lastRes.at<float>(lastLoc.y, lastLoc.x),
                                  rp1[lastLoc.x]);
                }
                if (lastAngles.size() >= 3) {
                    size_t bi = lastAngles.size();
                    for (size_t i = 0; i < lastAngles.size(); ++i) {
                        if (std::fabs(lastAngles[i].first - bestAngle) < 1e-6) {
                            bi = i;
                            break;
                        }
                    }
                    double xv = bestAngle;
                    bool ok = false;
                    if (bi == 0) {
                        // 最佳点在区间左端：用首三点拟合，顶点最多向内移动半步（防平台/单调段跳一整步）
                        double x = 0;
                        if (parabolaVertexRaw(lastAngles[0].first, lastAngles[0].second,
                                              lastAngles[1].first, lastAngles[1].second,
                                              lastAngles[2].first, lastAngles[2].second, x)) {
                            const double lim = 0.5 * (lastAngles[1].first - lastAngles[0].first);
                            xv = std::clamp(x, lastAngles[0].first, lastAngles[0].first + lim);
                            ok = true;
                            boundaryFit = true;
                        }
                    } else if (bi + 1 == lastAngles.size()) {
                        // 最佳点在区间右端：用末三点拟合，顶点最多向内移动半步
                        const size_t n = lastAngles.size();
                        double x = 0;
                        if (parabolaVertexRaw(lastAngles[n - 3].first, lastAngles[n - 3].second,
                                              lastAngles[n - 2].first, lastAngles[n - 2].second,
                                              lastAngles[n - 1].first, lastAngles[n - 1].second, x)) {
                            const double lim = 0.5 * (lastAngles[n - 1].first - lastAngles[n - 2].first);
                            xv = std::clamp(x, lastAngles[n - 1].first - lim, lastAngles[n - 1].first);
                            ok = true;
                            boundaryFit = true;
                        }
                    } else if (bi < lastAngles.size()) {
                        double x = 0;
                        if (parabolaVertexRaw(lastAngles[bi - 1].first, lastAngles[bi - 1].second,
                                              lastAngles[bi].first, lastAngles[bi].second,
                                              lastAngles[bi + 1].first, lastAngles[bi + 1].second, x)) {
                            const double lim = 0.5 * std::min(lastAngles[bi].first - lastAngles[bi - 1].first,
                                                              lastAngles[bi + 1].first - lastAngles[bi].first);
                            xv = std::clamp(x, bestAngle - lim, bestAngle + lim);
                            ok = true;
                        }
                    }
                    if (ok) {
                        xv = std::clamp(xv, std::min(angleMin_, angleMax_),
                                        std::max(angleMin_, angleMax_));
                        dAng = xv - bestAngle;
                    }
                }
            }
            double finalAngle = bestAngle + dAng;
            double finalScore = bestScore;
            double finalCx = c.x + dx;
            double finalCy = c.y + dy;
            // 亚像素角度偏移后，用插值角度在最终小 ROI 复算分数与峰值位置（只升不降）
            bool recalcAttempted = false, recalcImproved = false;
            if (subpixel_ && std::fabs(dAng) > 0.05 && bestW > 0) {
                cv::Mat tfR = tplFor(cd.si, finalAngle);
                const int margin = static_cast<int>(std::max(tfR.cols, tfR.rows) * 0.25) + 2;
                int rw = std::min(tfR.cols + margin * 2, gray.cols);
                int rh = std::min(tfR.rows + margin * 2, gray.rows);
                const int rx = std::clamp(static_cast<int>(std::lround(c.x - roiOff.x)) - rw / 2,
                                          0, std::max(0, gray.cols - rw));
                const int ry = std::clamp(static_cast<int>(std::lround(c.y - roiOff.y)) - rh / 2,
                                          0, std::max(0, gray.rows - rh));
                rw = std::min(rw, gray.cols - rx);
                rh = std::min(rh, gray.rows - ry);
                if (rw >= tfR.cols && rh >= tfR.rows) {
                    recalcAttempted = true;
                    cv::Mat resR = evalMatch(gray(cv::Rect(rx, ry, rw, rh)), tfR,
                                             maskFor(cd.si, finalAngle), mId);
                    double mv = 0;
                    cv::Point ml;
                    if (hb) cv::minMaxLoc(resR, nullptr, &mv, nullptr, &ml);
                    else {
                        double mnv = 0;
                        cv::minMaxLoc(resR, &mnv, nullptr, &ml, nullptr);
                        mv = 1.0 - mnv;
                    }
                    if (mv > finalScore) {
                        recalcImproved = true;
                        double rdx = 0, rdy = 0;
                        if (ml.x > 0 && ml.y > 0 && ml.x < resR.cols - 1 &&
                            ml.y < resR.rows - 1) {
                            const float* row = resR.ptr<float>(ml.y);
                            rdx = parabola(row[ml.x - 1], row[ml.x], row[ml.x + 1]);
                            const float* rm1 = resR.ptr<float>(ml.y - 1);
                            const float* rp1 = resR.ptr<float>(ml.y + 1);
                            rdy = parabola(rm1[ml.x], resR.at<float>(ml.y, ml.x), rp1[ml.x]);
                        }
                        finalScore = mv;
                        finalCx = (rx + ml.x + tfR.cols / 2.0f) + roiOff.x + rdx;
                        finalCy = (ry + ml.y + tfR.rows / 2.0f) + roiOff.y + rdy;
                    }
                }
            }
            // 边界角外推拟合的复算分数没有更高 → 插值不可信，回退到网格最优角（位置仍保留 x/y 亚像素）
            if (boundaryFit && recalcAttempted && !recalcImproved) finalAngle = bestAngle;
            results.push_back({finalScore, finalCx, finalCy, bestW, bestH, finalAngle, cd.si});
        }

        // 阈值过滤 → 旋转框重叠率去重 → 排序 → 截断
        results.erase(std::remove_if(results.begin(), results.end(),
                                     [this](const Gm& r) { return r.score < threshold_; }),
                      results.end());
        std::sort(results.begin(), results.end(),
                  [](const Gm& a, const Gm& b) { return a.score > b.score; });
        {
            std::vector<Gm> keep;
            for (const auto& r : results) {
                bool dup = false;
                for (const auto& k : keep) {
                    if (rotIoU(r.cx, r.cy, r.w, r.h, r.angle,
                           k.cx, k.cy, k.w, k.h, k.angle) * 100.0 > maxOverlap_) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) keep.push_back(r);
                if (static_cast<int>(keep.size()) >= maxCount_) break;
            }
            results.swap(keep);
        }
        if (sort_ == "x")
            std::sort(results.begin(), results.end(),
                      [](const Gm& a, const Gm& b) { return a.cx < b.cx; });
        else if (sort_ == "y")
            std::sort(results.begin(), results.end(),
                      [](const Gm& a, const Gm& b) { return a.cy < b.cy; });
        else if (sort_ == "angle")
            std::sort(results.begin(), results.end(), [](const Gm& a, const Gm& b) {
                if (std::fabs(a.angle - b.angle) > 1e-9) return a.angle < b.angle;
                return a.score > b.score;
            });

        // ---- 绘制与统计 ----
        cv::Mat canvas;
        if (inColor.channels() == 1) cv::cvtColor(inColor, canvas, cv::COLOR_GRAY2BGR);
        else canvas = inColor.clone();
        const int lineTh = std::max(2, static_cast<int>(canvas.cols / 460.0));
        const double labelScale = std::max(0.55, canvas.cols / 900.0);
        const int labelTh = std::max(1, static_cast<int>(labelScale * 2));
        const cv::Scalar green(0, 220, 120);

        json findings = json::array();
        double best = 0.0, topScore = 0.0;
        int idx = 0;
        double bestScale = 1.0;
        for (const auto& r : results) {
            best = std::max(best, r.score);
            topScore = std::max(topScore, r.score);
            cv::Point2f cs[4];
            cornersOf(r.cx, r.cy, r.w, r.h, r.angle, cs);
            float mnx = 1e9f, mny = 1e9f, mxx = -1e9f, mxy = -1e9f;
            for (int k = 0; k < 4; ++k) {
                mnx = std::min(mnx, cs[k].x);
                mny = std::min(mny, cs[k].y);
                mxx = std::max(mxx, cs[k].x);
                mxy = std::max(mxy, cs[k].y);
            }
            json pts = json::array();
            for (int k = 0; k < 4; ++k)
                pts.push_back(json::array({cs[k].x, cs[k].y}));
            findings.push_back({{"label", assetId_},
                                {"score", r.score},
                                {"scale", scales[r.si]},
                                {"x", static_cast<int>(mnx)}, {"y", static_cast<int>(mny)},
                                {"w", static_cast<int>(mxx - mnx)}, {"h", static_cast<int>(mxy - mny)},
                                {"cx", r.cx}, {"cy", r.cy}, {"angle", r.angle},
                                {"tplW", r.w}, {"tplH", r.h},
                                {"points", pts}});
            if (draw_) {
                std::vector<cv::Point> poly;
                for (int k = 0; k < 4; ++k)
                    poly.emplace_back(static_cast<int>(std::lround(cs[k].x)),
                                      static_cast<int>(std::lround(cs[k].y)));
                cv::polylines(canvas, poly, true, green, lineTh, cv::LINE_AA);
                const cv::Point c(static_cast<int>(std::lround(r.cx)),
                                  static_cast<int>(std::lround(r.cy)));
                const cv::Scalar infoCol(0, 255, 255);
                if (drawCenter_) {
                    cv::drawMarker(canvas, c, infoCol, cv::MARKER_CROSS, 16, 1, cv::LINE_AA);
                    std::ostringstream coss;
                    coss << "(" << c.x << "," << c.y << ") "
                         << static_cast<int>(std::lround(r.w)) << "x"
                         << static_cast<int>(std::lround(r.h));
                    hudText(canvas, coss.str(), cv::Point(c.x + 7, c.y + 16), infoCol, 0.42);
                }
                if (drawAngle_) {
                    const double a = r.angle * CV_PI / 180.0;
                    const cv::Point tip(static_cast<int>(std::lround(r.cx + std::cos(a) * (r.w / 2 + 14))),
                                        static_cast<int>(std::lround(r.cy + std::sin(a) * (r.w / 2 + 14))));
                    cv::line(canvas, c, tip, infoCol, 2, cv::LINE_AA);
                    cv::circle(canvas, tip, 4, infoCol, cv::FILLED, cv::LINE_AA);
                    const cv::Point2f q(static_cast<float>(r.cx + 26.0), static_cast<float>(r.cy));
                    const cv::Point2f t(static_cast<float>(r.cx + 26.0 * std::cos(a)),
                                        static_cast<float>(r.cy + 26.0 * std::sin(a)));
                    // 角度弧：0° → angle
                    double diff = r.angle;
                    cv::ellipse(canvas, c, cv::Size(26, 26), 0, 0, diff, infoCol, 1, cv::LINE_AA);
                    std::ostringstream aoss;
                    aoss << std::fixed << std::setprecision(1) << "ang " << r.angle << " deg";
                    hudText(canvas, aoss.str(),
                            cv::Point(std::clamp(c.x + 7, 0, std::max(0, canvas.cols - 100)),
                                      std::clamp(c.y - 8, 12, canvas.rows - 6)),
                            infoCol, 0.44);
                }
                if (drawIndex_) {
                    hudText(canvas, "#" + std::to_string(idx + 1),
                            cv::Point(std::clamp(c.x + 8, 0, std::max(0, canvas.cols - 40)),
                                      std::clamp(c.y - 24, 12, canvas.rows - 6)),
                            infoCol, 0.5);
                }
                std::ostringstream oss;
                oss.setf(std::ios::fixed);
                oss.precision(2);
                oss << r.score;
                const int baseY = std::max(static_cast<int>(14 + labelScale * 18),
                                           static_cast<int>(mny) - 8);
                cv::putText(canvas, oss.str(),
                            cv::Point(std::clamp(static_cast<int>(mnx), 0,
                                                 std::max(0, canvas.cols - 60)),
                                      baseY),
                            cv::FONT_HERSHEY_SIMPLEX, labelScale, green, labelTh, cv::LINE_AA);
            }
            ++idx;
        }
        if (scales.size() > 1 && !results.empty()) stats["scale"] = scales[results.front().si];

        if (draw_ && findings.empty()) {
            const cv::Scalar red(64, 64, 235);
            cv::rectangle(canvas, cv::Rect(0, 0, canvas.cols - 1, canvas.rows - 1), red,
                          lineTh + 2);
            std::ostringstream oss;
            oss.setf(std::ios::fixed);
            oss.precision(2);
            oss << "NO MATCH  " << topScore << " < " << threshold_;
            int baseline = 0;
            const cv::Size ts = cv::getTextSize(oss.str(), cv::FONT_HERSHEY_SIMPLEX,
                                                labelScale, labelTh, &baseline);
            const cv::Rect band(10, 10, ts.width + 20, ts.height + 20);
            cv::Mat roi = canvas(cv::Rect(band.x, band.y,
                                          std::min(band.width, canvas.cols - band.x),
                                          std::min(band.height, canvas.rows - band.y)));
            roi.convertTo(roi, -1, 0.35, 0);
            cv::putText(canvas, oss.str(), cv::Point(band.x + 10, band.y + ts.height + 8),
                        cv::FONT_HERSHEY_SIMPLEX, labelScale, red, labelTh, cv::LINE_AA);
        }

        out = canvas;
        stats["count"] = static_cast<int>(findings.size());
        stats["best"] = best;
        stats["topScore"] = topScore;
        stats["hit"] = !findings.empty();
        stats["items"] = findings;
        if (timeoutHit) stats["timeout"] = true;
        if (!maskId_.empty()) stats["masked"] = true;
        if (!assetId_.empty()) {
            auto meta = AssetStore::instance().meta(assetId_);
            if (meta.is_object()) stats["template"] = meta.value("name", assetId_);
        }
    }

private:
    static ParamDef assetParam() {
        ParamDef d;
        d.key = "asset";
        d.label = "模板";
        d.type = "asset";
        d.control = "asset";
        d.primary = true;
        d.assetKind = "template";
        d.def = "";
        return d;
    }

    static ParamDef maskParam() {
        ParamDef d;
        d.key = "mask";
        d.label = "模板掩膜（屏蔽区）";
        d.type = "asset";
        d.control = "asset";
        d.primary = false;
        d.assetKind = "mask";
        d.def = "";
        return d;
    }

    std::string assetId_, maskId_, method_ = "ccoeff";
    double threshold_ = 0.7;
    int maxCount_ = 5;
    double scaleMin_ = 1.0, scaleMax_ = 1.0;
    int scaleSteps_ = 1;
    bool draw_ = true;
    double angleMin_ = 0.0, angleMax_ = 0.0, angleStep_ = 1.0;
    int pyramid_ = 1;
    double maxOverlap_ = 30.0;
    std::string searchMode_ = "all";
    double roiX_ = 0.0, roiY_ = 0.0, roiW_ = 100.0, roiH_ = 100.0;
    std::string sort_ = "score";
    bool subpixel_ = false;
    int timeoutMs_ = 0;
    bool drawCenter_ = false, drawAngle_ = false, drawIndex_ = false;
};

} // namespace ops

// ---------- 分类算子实现（每个文件内部自行开 namespace ops） ----------
#include "ops_color.h"
#include "ops_filter.h"
#include "ops_edge.h"
#include "ops_morph.h"
#include "ops_segment.h"
#include "ops_shape.h"
#include "ops_match.h"
#include "ops_locate.h"
#include "ops_plane_calib.h"
#include "ops_pose.h"
#include "ops_robot.h"
#include "ops_calib.h"
#include "ops_geo.h"
#include "ops_detect.h"
#include "ops_video.h"
#include "ops_analysis.h"
#include "ops_draw.h"
#include "ops_photo.h"
#include "ops_preset.h"
#include "ops_binary.h"
#include "ops_sequence.h"
#include "ops_ai.h"

namespace ops {

// 灰度匹配别名：复用模板匹配（NCC）内核，对应 VisionMaster 的灰度匹配模块。
class GrayMatchOp : public TemplateMatchOp {
public:
    const OpInfo& info() const override {
        static OpInfo i = [] {
            TemplateMatchOp base;
            OpInfo x = base.info();
            x.op = "gray_match";
            x.title = "灰度匹配";
            x.category = "匹配";
            return x;
        }();
        return i;
    }
};

// 注册顺序决定前端算子库的分组顺序
inline void registerAll() {
    auto& r = Registry::instance();

    // 色彩
    r.add("gray",      [] { return std::make_unique<GrayOp>(); });
    r.add("invert",    [] { return std::make_unique<InvertOp>(); });
    registerColorOps(r);

    // 增强
    registerEnhanceOps(r);

    // 滤波
    r.add("gaussian",  [] { return std::make_unique<GaussianOp>(); });
    registerFilterOps(r);

    // 边缘
    r.add("canny",     [] { return std::make_unique<CannyOp>(); });
    registerEdgeOps(r);

    // 形态学
    registerMorphOps(r);

    // 阈值
    r.add("threshold", [] { return std::make_unique<ThresholdOp>(); });
    registerSegmentOps(r);

    // 分割
    registerSplitOps(r);

    // 形状分析
    registerShapeOps(r);

    // 几何
    r.add("resize",    [] { return std::make_unique<ResizeOp>(); });
    registerGeoOps(r);

    // 检测
    registerDetectOps(r);

    // 视频 / 运动
    registerVideoOps(r);

    // 分析
    registerAnalysisOps(r);

    // 绘制
    registerDrawOps(r);

    // 修复
    registerRestoreOps(r);

    // 匹配
    r.add("template_match", [] { return std::make_unique<TemplateMatchOp>(); });
    r.add("gray_match",     [] { return std::make_unique<GrayMatchOp>(); });
    r.add("contour_match",  [] { return std::make_unique<ContourMatchOp>(); });
    r.add("feature_match",  [] { return std::make_unique<FeatureMatchOp>(); });
    r.add("multi_contour_match", [] { return std::make_unique<MultiContourMatchOp>(); });
    r.add("fast_match",     [] { return std::make_unique<FastMatchOp>(); });
    r.add("high_precision_match", [] { return std::make_unique<HighPrecisionMatchOp>(); });
    registerLocateOps(r);
    registerPlaneCalibOps(r);
    registerPoseOps(r);
    registerCalibOps(r);

    // 测量 / 检测工具（VM 对齐：灰度面积、颜色面积、灰度比对、颜色有无）
    registerVisionOps(r);

    // 测量扩展（对齐 VM 间距检测：多边缘对、间距、节距）
    registerMeasureOps(r);

    // 识别扩展（线序检测：颜色分割 + 排序 + 序列判定）
    registerRecognitionOps(r);

    // AI 深度学习检测（YOLOv11n ONNX，OpenCV DNN 推理）
    registerAiOps(r);

    // 逻辑 / 条件判定（对齐 VM 的条件检测；读取上游结果总线）
    registerControlOps(r);

    // 模拟机器人通信输出（当前只把报文写到节点，不做真实网络发送）
    registerRobotOps(r);

    // 复合（多算子封装成单节点）
    registerPresetOps(r);

    // 双图（需要两路输入，配合 DAG 执行器）
    binary::registerBinaryOps(r);

    // 序列（需要攒够 N 帧，配合文件夹序列源）
    sequence::registerSequenceOps(r);
}

} // namespace ops
