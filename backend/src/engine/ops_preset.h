#pragma once
#include "param.h"

#include <opencv2/geometry/2d.hpp>   // OpenCV 5: contourArea / minAreaRect / minEnclosingCircle
#include <opencv2/imgproc.hpp>

namespace ops {

// ==================== 复合算子 ====================
// 把 3~5 个基础算子串成一条固定链路，只暴露关键参数。
// 内部直接实例化单步算子并调用它们的 apply，保证结果与手工连线完全一致；
// 需要细调时把它们拆成多个节点即可。

// ---------- 边缘提取（灰度 → 高斯 → Canny → 可选闭运算） ----------
class EdgePipelineOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"edge_pipeline", "边缘提取", "复合",
                        {mkInt("blur", "预模糊核", 0, 15, 3, "int", "slider", true, true),
                         mkInt("low", "低阈值", 0, 500, 60, "int", "slider", true),
                         mkInt("high", "高阈值", 0, 500, 160),
                         mkInt("close", "连接核", 0, 31, 0, "int", "slider", false, true),
                         mkInt("iterations", "闭运算次数", 1, 5, 1)}};
        return i;
    }
    void setParams(const json& p) override {
        blur_ = oddInt(pInt(p, "blur", 3, 0, 15), 0, 15);
        low_ = pInt(p, "low", 60, 0, 500);
        high_ = pInt(p, "high", 160, 0, 500);
        close_ = oddInt(pInt(p, "close", 0, 0, 31), 0, 31);
        iter_ = pInt(p, "iterations", 1, 1, 5);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat cur = asGray(in), tmp;
        json sub;
        if (blur_ > 0) {
            GaussianOp g;
            g.setParams({{"ksize", blur_}, {"sigma", 0.0}});
            g.apply(cur, tmp, sub);
            cur = tmp;
        }
        CannyOp c;
        c.setParams({{"low", low_}, {"high", high_}, {"aperture", "3"}});
        c.apply(cur, tmp, sub);
        cur = tmp;
        if (close_ > 0) {
            MorphOp m;
            m.setParams({{"mode", "close"}, {"ksize", close_}, {"shape", "ellipse"},
                         {"iterations", iter_}});
            m.apply(cur, tmp, sub);
            cur = tmp;
        }
        out = cur;
        stats["edgePixels"] = cv::countNonZero(out);
    }
private:
    int blur_ = 3, low_ = 60, high_ = 160, close_ = 0, iter_ = 1;
};

// ---------- 二值化清理（阈值 → 开运算去噪 → 闭运算补洞） ----------
class BinarizeCleanOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"binarize_clean", "二值化清理", "复合",
                        {mkEnum("method", "阈值方式", {"otsu", "adaptive", "fixed"}, "otsu", true),
                         mkInt("openSize", "去噪核", 0, 31, 3, "int", "slider", true, true),
                         mkInt("closeSize", "补洞核", 0, 31, 5, "int", "slider", false, true),
                         mkInt("value", "固定阈值", 0, 255, 128),
                         mkInt("blockSize", "自适应窗口", 3, 99, 31),
                         mkBool("invert", "反相", false)}};
        return i;
    }
    void setParams(const json& p) override {
        method_ = pStr(p, "method", "otsu");
        open_ = oddInt(pInt(p, "openSize", 3, 0, 31), 0, 31);
        close_ = oddInt(pInt(p, "closeSize", 5, 0, 31), 0, 31);
        value_ = pInt(p, "value", 128, 0, 255);
        block_ = pInt(p, "blockSize", 31, 3, 99);
        invert_ = pBool(p, "invert", false);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        ThresholdOp t;
        t.setParams({{"mode", method_ == "adaptive" ? "adaptive" : method_ == "otsu" ? "otsu" : "binary"},
                     {"value", value_}, {"maxval", 255}, {"invert", invert_},
                     {"blockSize", block_}, {"adaptC", 5}});
        cv::Mat cur, tmp;
        json sub;
        t.apply(asGray(in), cur, sub);
        if (open_ > 0) {
            MorphOp m;
            m.setParams({{"mode", "open"}, {"ksize", open_}, {"shape", "ellipse"}, {"iterations", 1}});
            m.apply(cur, tmp, sub);
            cur = tmp;
        }
        if (close_ > 0) {
            MorphOp m;
            m.setParams({{"mode", "close"}, {"ksize", close_}, {"shape", "ellipse"}, {"iterations", 1}});
            m.apply(cur, tmp, sub);
            cur = tmp;
        }
        out = cur;
        const int white = cv::countNonZero(out);
        stats["whitePixels"] = white;
        stats["ratio"] = in.total() ? static_cast<double>(white) / in.total() : 0.0;
    }
private:
    std::string method_ = "otsu";
    int open_ = 3, close_ = 5, value_ = 128, block_ = 31;
    bool invert_ = false;
};

// ---------- 颗粒计数（阈值 → 去噪 → 连通域 → 面积筛选 → 编号） ----------
class BlobCountOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"blob_count", "颗粒计数", "复合",
                        {mkInt("minArea", "最小面积", 1, 100000, 50, "int", "slider", true),
                         mkInt("maxArea", "最大面积", 1, 2000000, 500000, "int", "slider", true),
                         mkInt("openSize", "去噪核", 0, 31, 3, "int", "slider", false, true),
                         mkEnum("method", "阈值方式", {"otsu", "adaptive", "fixed"}, "otsu"),
                         mkBool("invert", "反相", false),
                         mkInt("maxCount", "最多标注", 1, 500, 50),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        minArea_ = pInt(p, "minArea", 50, 1, 100000);
        maxArea_ = pInt(p, "maxArea", 500000, 1, 2000000);
        open_ = oddInt(pInt(p, "openSize", 3, 0, 31), 0, 31);
        method_ = pStr(p, "method", "otsu");
        invert_ = pBool(p, "invert", false);
        maxCount_ = pInt(p, "maxCount", 50, 1, 500);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        ThresholdOp t;
        t.setParams({{"mode", method_ == "adaptive" ? "adaptive" : method_ == "otsu" ? "otsu" : "binary"},
                     {"value", 128}, {"maxval", 255}, {"invert", invert_},
                     {"blockSize", 31}, {"adaptC", 5}});
        cv::Mat bin, tmp;
        json sub;
        t.apply(asGray(in), bin, sub);
        if (open_ > 0) {
            MorphOp m;
            m.setParams({{"mode", "open"}, {"ksize", open_}, {"shape", "ellipse"}, {"iterations", 1}});
            m.apply(bin, tmp, sub);
            bin = tmp;
        }

        cv::Mat labels, statsMat, centroids;
        const int n = cv::connectedComponentsWithStats(bin, labels, statsMat, centroids, 8, CV_32S);

        cv::Mat canvas = asBGR(in);
        int kept = 0;
        double totalArea = 0;
        for (int i = 1; i < n; ++i) {
            const int area = statsMat.at<int>(i, cv::CC_STAT_AREA);
            if (area < minArea_ || area > maxArea_) continue;
            totalArea += area;
            if (kept < maxCount_ && draw_) {
                const cv::Rect box(statsMat.at<int>(i, cv::CC_STAT_LEFT), statsMat.at<int>(i, cv::CC_STAT_TOP),
                                   statsMat.at<int>(i, cv::CC_STAT_WIDTH), statsMat.at<int>(i, cv::CC_STAT_HEIGHT));
                cv::rectangle(canvas, box, accentColor(), 2, cv::LINE_AA);
                drawTag(canvas, cv::Point(box.x, box.y - 4), std::to_string(kept + 1));
            }
            ++kept;
        }
        out = canvas;
        stats["count"] = kept;
        stats["components"] = n - 1;
        stats["totalArea"] = totalArea;
        stats["meanArea"] = kept ? totalArea / kept : 0.0;
    }
private:
    int minArea_ = 50, maxArea_ = 500000, open_ = 3, maxCount_ = 50;
    std::string method_ = "otsu";
    bool invert_ = false, draw_ = true;
};

// ---------- 自动增强（CLAHE → 自动伽马 → 锐化） ----------
class EnhanceAutoOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"enhance_auto", "自动增强", "复合",
                        {mkFloat("clip", "CLAHE 限幅", 1.0, 10.0, 2.5, 0.5, true),
                         mkFloat("amount", "锐化强度", 0.0, 3.0, 0.6, 0.05, true),
                         mkFloat("gamma", "伽马（0=自动）", 0.0, 3.0, 0.0, 0.05),
                         mkInt("tile", "网格数", 2, 16, 8)}};
        return i;
    }
    void setParams(const json& p) override {
        clip_ = pNum(p, "clip", 2.5, 1.0, 10.0);
        amount_ = pNum(p, "amount", 0.6, 0.0, 3.0);
        gamma_ = pNum(p, "gamma", 0.0, 0.0, 3.0);
        tile_ = pInt(p, "tile", 8, 2, 16);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        json sub;
        cv::Mat cur, tmp;
        EqualizeOp eq;
        eq.setParams({{"mode", "clahe"}, {"clip", clip_}, {"tile", tile_}});
        eq.apply(in, cur, sub);

        double g = gamma_;
        if (g <= 0.0) {
            // 目标：把平均亮度拉到 128 附近
            const cv::Scalar mean = cv::mean(asGray(cur));
            const double m = std::min(0.99, std::max(0.01, mean[0] / 255.0));
            g = std::log(0.5) / std::log(m);
            g = std::min(3.0, std::max(0.2, g));
        }
        GammaOp gm;
        gm.setParams({{"gamma", g}});
        gm.apply(cur, tmp, sub);
        cur = tmp;

        if (amount_ > 0) {
            SharpenOp sp;
            sp.setParams({{"amount", amount_}, {"ksize", 3}});
            sp.apply(cur, tmp, sub);
            cur = tmp;
        }
        out = cur;
        stats["gammaUsed"] = g;
        stats["autoGamma"] = gamma_ <= 0.0;
    }
private:
    double clip_ = 2.5, amount_ = 0.6, gamma_ = 0.0;
    int tile_ = 8;
};

// ---------- 形状定位（阈值 → 轮廓 → 外接矩形/圆 → 筛选） ----------
class ShapeLocateOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"shape_locate", "形状定位", "复合",
                        {mkEnum("kind", "输出形状", {"rect", "circle"}, "rect", true),
                         mkInt("minArea", "最小面积", 0, 200000, 300, "int", "slider", true),
                         mkInt("maxArea", "最大面积", 0, 2000000, 500000),
                         mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu"),
                         mkInt("maxCount", "最多输出", 1, 200, 20),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        kind_ = pStr(p, "kind", "rect");
        minArea_ = pInt(p, "minArea", 300, 0, 200000);
        maxArea_ = pInt(p, "maxArea", 500000, 0, 2000000);
        prep_ = pStr(p, "prep", "otsu");
        maxCount_ = pInt(p, "maxCount", 20, 1, 200);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), bin;
        if (prep_ == "canny") cv::Canny(gray, bin, 50, 150);
        else cv::threshold(gray, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        cv::Mat canvas = asBGR(in);
        json items = json::array();
        int n = 0;
        for (const auto& c : contours) {
            const double area = cv::contourArea(c);
            if (area < minArea_ || area > maxArea_) continue;
            if (n >= maxCount_) break;
            if (kind_ == "circle") {
                cv::Point2f center;
                float radius = 0;
                cv::minEnclosingCircle(c, center, radius);
                if (draw_) cv::circle(canvas, center, static_cast<int>(radius), accentColor(), 2, cv::LINE_AA);
                items.push_back({{"cx", center.x}, {"cy", center.y}, {"r", radius}, {"area", area}});
            } else {
                const cv::RotatedRect rr = cv::minAreaRect(c);
                if (draw_) {
                    cv::Point2f pts[4];
                    rr.points(pts);
                    for (int k = 0; k < 4; ++k)
                        cv::line(canvas, pts[k], pts[(k + 1) % 4], accentColor(), 2, cv::LINE_AA);
                }
                items.push_back({{"cx", rr.center.x}, {"cy", rr.center.y},
                                 {"w", rr.size.width}, {"h", rr.size.height},
                                 {"angle", rr.angle}, {"area", area}});
            }
            ++n;
        }
        out = canvas;
        stats["count"] = n;
        stats["kind"] = kind_;
        if (n) stats["items"] = items;
    }
private:
    std::string kind_ = "rect", prep_ = "otsu";
    int minArea_ = 300, maxArea_ = 500000, maxCount_ = 20;
    bool draw_ = true;
};

// ---------- 码识别（二维码 + ArUco 一次扫） ----------
class CodeScanOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"code_scan", "码识别", "复合",
                        {mkBool("qr", "识别二维码", true),
                         mkBool("aruco", "识别 ArUco", true),
                         mkEnum("dict", "ArUco 字典", {"4x4_50", "5x5_100", "6x6_250", "7x7_1000"}, "4x4_50", true)}};
        return i;
    }
    void setParams(const json& p) override {
        qr_ = pBool(p, "qr", true);
        aruco_ = pBool(p, "aruco", true);
        dict_ = pStr(p, "dict", "4x4_50");
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat cur = asBGR(in), tmp;
        int qrCount = 0, arucoCount = 0;
        if (qr_) {
            json sub;
            QrCodeOp q;
            q.setParams({{"draw", true}});
            q.apply(cur, tmp, sub);
            cur = tmp;
            qrCount = sub.value("found", false) ? 1 : 0;
            if (sub.contains("text")) stats["text"] = sub["text"];
        }
        if (aruco_) {
            json sub;
            ArucoOp a;
            a.setParams({{"dict", dict_}, {"draw", true}});
            a.apply(cur, tmp, sub);
            cur = tmp;
            arucoCount = sub.value("count", 0);
        }
        out = cur;
        stats["qr"] = qrCount;
        stats["aruco"] = arucoCount;
        stats["count"] = qrCount + arucoCount;
    }
private:
    bool qr_ = true, aruco_ = true;
    std::string dict_ = "4x4_50";
};

inline void registerPresetOps(Registry& r) {
    r.add("edge_pipeline",  [] { return std::make_unique<EdgePipelineOp>(); });
    r.add("binarize_clean", [] { return std::make_unique<BinarizeCleanOp>(); });
    r.add("blob_count",     [] { return std::make_unique<BlobCountOp>(); });
    r.add("enhance_auto",   [] { return std::make_unique<EnhanceAutoOp>(); });
    r.add("shape_locate",   [] { return std::make_unique<ShapeLocateOp>(); });
    r.add("code_scan",      [] { return std::make_unique<CodeScanOp>(); });
}

} // namespace ops
