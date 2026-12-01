#pragma once
#include "assets.h"
#include "node.h"

#include <opencv2/imgproc.hpp>
#include <sstream>

namespace ops {

// 参数构造助手
inline ParamDef mkInt(const char* key, const char* label, int min, int max, int def,
                     const char* type = "int", const char* control = "slider",
                     bool primary = false, bool odd = false) {
    ParamDef d;
    d.key = key; d.label = label; d.type = type; d.control = control;
    d.min = min; d.max = max; d.step = 1; d.def = def;
    d.primary = primary; d.odd = odd;
    return d;
}

inline ParamDef mkFloat(const char* key, const char* label, double min, double max, double def,
                       double step = 0.1, bool primary = false) {
    ParamDef d;
    d.key = key; d.label = label; d.type = "float"; d.control = "slider";
    d.min = min; d.max = max; d.step = step; d.def = def; d.primary = primary;
    return d;
}

inline ParamDef mkEnum(const char* key, const char* label, std::vector<std::string> opts,
                      const char* def, bool primary = false) {
    ParamDef d;
    d.key = key; d.label = label; d.type = "enum"; d.control = "select";
    d.options = json::array();
    for (auto& o : opts) d.options.push_back(o);
    d.def = def; d.primary = primary;
    return d;
}

inline ParamDef mkBool(const char* key, const char* label, bool def) {
    ParamDef d;
    d.key = key; d.label = label; d.type = "bool"; d.control = "switch";
    d.def = def;
    return d;
}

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
        aperture_ = pInt(p, "aperture", 3, 3, 7);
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
                         mkInt("maxval", "最大值", 1, 255, 255)}};
        return i;
    }
    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "binary");
        value_ = pInt(p, "value", 128, 0, 255);
        maxval_ = pInt(p, "maxval", 255, 1, 255);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray;
        if (in.channels() == 3) cv::cvtColor(in, gray, cv::COLOR_BGR2GRAY);
        else gray = in;
        if (mode_ == "otsu") {
            cv::threshold(gray, out, 0, maxval_, cv::THRESH_BINARY | cv::THRESH_OTSU);
        } else if (mode_ == "adaptive") {
            cv::adaptiveThreshold(gray, out, maxval_, cv::ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv::THRESH_BINARY, 31, 5);
        } else {
            cv::threshold(gray, out, value_, maxval_, cv::THRESH_BINARY);
        }
        stats["whitePixels"] = cv::countNonZero(out);
    }
private:
    std::string mode_ = "binary";
    int value_ = 128, maxval_ = 255;
};

// ---------- 缩放 ----------
class ResizeOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"resize", "缩放", "几何",
                        {mkEnum("mode", "模式", {"percent", "width"}, "percent", true),
                         mkInt("percent", "百分比", 10, 400, 100, "int", "slider", true),
                         mkInt("width", "目标宽度", 64, 4096, 640),
                         mkEnum("interp", "插值", {"linear", "nearest", "cubic"}, "linear")}};
        return i;
    }
    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "percent");
        percent_ = pInt(p, "percent", 100, 10, 400);
        width_ = pInt(p, "width", 640, 64, 4096);
        interp_ = pStr(p, "interp", "linear");
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        int method = interp_ == "nearest" ? cv::INTER_NEAREST
                   : interp_ == "cubic"   ? cv::INTER_CUBIC
                                          : cv::INTER_LINEAR;
        if (mode_ == "width") {
            double s = static_cast<double>(width_) / std::max(1, in.cols);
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
    int percent_ = 100, width_ = 640;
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

// ---------- 模板匹配 ----------
class TemplateMatchOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"template_match", "模板匹配", "匹配",
                        {assetParam(),
                         mkEnum("method", "匹配方法", {"ccoeff", "ccorr", "sqdiff"}, "ccoeff", true),
                         mkFloat("threshold", "相似度阈值", 0.0, 1.0, 0.7, 0.01, true),
                         mkInt("maxCount", "最多命中", 1, 50, 5),
                         mkBool("draw", "画框", true)}};
        return i;
    }

    void setParams(const json& p) override {
        assetId_ = pStr(p, "asset", "");
        method_ = pStr(p, "method", "ccoeff");
        threshold_ = pNum(p, "threshold", 0.7, 0.0, 1.0);
        maxCount_ = pInt(p, "maxCount", 5, 1, 50);
        draw_ = pBool(p, "draw", true);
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

        int method = cv::TM_CCOEFF_NORMED;
        bool higherBetter = true;
        if (method_ == "ccorr") method = cv::TM_CCORR_NORMED;
        else if (method_ == "sqdiff") { method = cv::TM_SQDIFF_NORMED; higherBetter = false; }

        cv::Mat res;
        cv::matchTemplate(gray, tplGray, res, method);

        cv::Mat canvas;
        if (in.channels() == 1) cv::cvtColor(in, canvas, cv::COLOR_GRAY2BGR);
        else canvas = in.clone();

        json findings = json::array();
        double best = 0.0;

        for (int k = 0; k < maxCount_; ++k) {
            if (res.empty()) break;
            double minv = 0, maxv = 0;
            cv::Point minl, maxl;
            cv::minMaxLoc(res, &minv, &maxv, &minl, &maxl);
            double score = higherBetter ? maxv : 1.0 - minv;
            cv::Point loc = higherBetter ? maxl : minl;
            if (score < threshold_) break;

            cv::Rect r(loc.x, loc.y, tplGray.cols, tplGray.rows);
            findings.push_back({{"label", assetId_},
                                {"score", score},
                                {"x", r.x}, {"y", r.y}, {"w", r.width}, {"h", r.height}});
            if (score > best) best = score;

            if (draw_) {
                cv::rectangle(canvas, r, cv::Scalar(0, 220, 120), 2);
                std::ostringstream oss;
                oss.setf(std::ios::fixed);
                oss.precision(2);
                oss << score;
                cv::putText(canvas, oss.str(), cv::Point(r.x, std::max(12, r.y - 6)),
                            cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 220, 120), 1,
                            cv::LINE_AA);
            }

            // 抑制邻域，避免重复命中同一目标
            int mx = std::max(0, r.x - r.width / 2);
            int my = std::max(0, r.y - r.height / 2);
            int mw = std::min(res.cols - mx, r.width * 2);
            int mh = std::min(res.rows - my, r.height * 2);
            if (mw > 0 && mh > 0) {
                cv::rectangle(res, cv::Rect(mx, my, mw, mh),
                              higherBetter ? -1.0 : 1.0, cv::FILLED);
            }
        }

        out = canvas;
        stats["count"] = static_cast<int>(findings.size());
        stats["best"] = best;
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
        d.def = "";
        return d;
    }

    std::string assetId_, method_ = "ccoeff";
    double threshold_ = 0.7;
    int maxCount_ = 5;
    bool draw_ = true;
};

inline void registerAll() {
    auto& r = Registry::instance();
    r.add("gray",      [] { return std::make_unique<GrayOp>(); });
    r.add("gaussian",  [] { return std::make_unique<GaussianOp>(); });
    r.add("canny",     [] { return std::make_unique<CannyOp>(); });
    r.add("threshold", [] { return std::make_unique<ThresholdOp>(); });
    r.add("resize",    [] { return std::make_unique<ResizeOp>(); });
    r.add("invert",    [] { return std::make_unique<InvertOp>(); });
    r.add("template_match", [] { return std::make_unique<TemplateMatchOp>(); });
}

} // namespace ops
