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

// ---------- 模板匹配 ----------
class TemplateMatchOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"template_match", "模板匹配", "匹配",
                        {assetParam(),
                         mkEnum("method", "匹配方法", {"ccoeff", "ccorr", "sqdiff"}, "ccoeff", true),
                         mkFloat("threshold", "相似度阈值", 0.0, 1.0, 0.7, 0.01, true),
                         mkInt("maxCount", "最多命中", 1, 50, 5),
                         mkFloat("scaleMin", "最小尺度", 0.25, 2.0, 1.0, 0.05, true),
                         mkFloat("scaleMax", "最大尺度", 0.25, 2.0, 1.0, 0.05, true),
                         mkInt("scaleSteps", "尺度采样数", 1, 32, 1),
                         mkBool("draw", "画框", true)}};
        return i;
    }

    void setParams(const json& p) override {
        assetId_ = pStr(p, "asset", "");
        method_ = pStr(p, "method", "ccoeff");
        threshold_ = pNum(p, "threshold", 0.7, 0.0, 1.0);
        maxCount_ = pInt(p, "maxCount", 5, 1, 50);
        scaleMin_ = pNum(p, "scaleMin", 1.0, 0.25, 2.0);
        scaleMax_ = pNum(p, "scaleMax", 1.0, 0.25, 2.0);
        if (scaleMin_ > scaleMax_) std::swap(scaleMin_, scaleMax_);
        scaleSteps_ = pInt(p, "scaleSteps", 1, 1, 32);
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
    double scaleMin_ = 1.0, scaleMax_ = 1.0;
    int scaleSteps_ = 1;
    bool draw_ = true;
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
