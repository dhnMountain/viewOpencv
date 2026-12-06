#pragma once
#include "ops_match.h"
#include "ops_recognition.h"
#include "ops_vision.h"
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

// 颜色斑点预设范围。black/white 用宽 H + S/V 约束，背景需与目标有差异。
struct BlobColorPreset {
    int hMin = 0, hMax = 180, sMin = 0, sMax = 255, vMin = 0, vMax = 255;
    const char* label = "自定义";
};

inline bool blobColorPresetRange(const std::string& name, BlobColorPreset& p) {
    if (name == "red") {
        p = {170, 10, 120, 255, 80, 255, "红"};
    } else if (name == "orange") {
        p = {10, 22, 100, 255, 80, 255, "橙"};
    } else if (name == "yellow") {
        p = {20, 35, 100, 255, 100, 255, "黄"};
    } else if (name == "green") {
        p = {35, 85, 80, 255, 50, 255, "绿"};
    } else if (name == "cyan") {
        p = {85, 100, 80, 255, 50, 255, "青"};
    } else if (name == "blue") {
        p = {100, 130, 80, 255, 50, 255, "蓝"};
    } else if (name == "purple") {
        p = {130, 160, 80, 255, 50, 255, "紫"};
    } else if (name == "black") {
        p = {0, 180, 0, 255, 0, 50, "黑"};
    } else if (name == "white") {
        p = {0, 180, 0, 40, 220, 255, "白"};
    } else {
        return false;
    }
    return true;
}

inline cv::Scalar blobOutlineColor(const std::string& code) {
    if (code == "red") return cv::Scalar(60, 60, 255);
    if (code == "orange") return cv::Scalar(0, 140, 255);
    if (code == "yellow") return cv::Scalar(0, 220, 255);
    if (code == "green") return cv::Scalar(0, 220, 120);
    if (code == "cyan") return cv::Scalar(220, 220, 0);
    if (code == "blue") return cv::Scalar(255, 140, 40);
    if (code == "purple") return cv::Scalar(220, 60, 160);
    if (code == "black") return cv::Scalar(0, 220, 255);
    if (code == "white") return cv::Scalar(255, 80, 180);
    return accentColor();
}

// ---------- 斑点计数（灰度/单色/多色 → 面积/周长/圆形度筛选） ----------
class BlobCountOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"blob_count", "斑点计数", "复合",
                        {mkInt("roiX", "ROI X %", 0, 99, 0),
                         mkInt("roiY", "ROI Y %", 0, 99, 0),
                         mkInt("roiW", "ROI 宽 %", 1, 100, 100),
                         mkInt("roiH", "ROI 高 %", 1, 100, 100),
                         mkEnum("colorMode", "颜色模式", {"gray", "single", "multi"}, "gray", true),
                         mkEnum("colorPreset", "颜色预设",
                                {"custom", "red", "orange", "yellow", "green",
                                 "cyan", "blue", "purple", "black", "white"}, "custom", true),
                         mkInt("hMin", "色相下限 H", 0, 180, 170),
                         mkInt("hMax", "色相上限 H（<下限=跨0°）", 0, 180, 10),
                         mkInt("sMin", "饱和度下限 S", 0, 255, 120),
                         mkInt("sMax", "饱和度上限 S", 0, 255, 255),
                         mkInt("vMin", "明度下限 V", 0, 255, 80),
                         mkInt("vMax", "明度上限 V", 0, 255, 255),
                         mkStr("colorFilter", "多色过滤（all 或 red,black,white）", "all"),
                         mkFloat("bgTolerance", "背景容差（multi）", 1.0, 255.0, 25.0, 1.0),
                         mkFloat("minConfidence", "颜色置信度下限", 0.0, 1.0, 0.4, 0.01),
                         mkInt("minArea", "最小面积", 1, 100000, 50, "int", "slider", true),
                         mkInt("maxArea", "最大面积（0=不限）", 0, 2000000, 500000, "int", "slider", true),
                         mkInt("openSize", "去噪核", 0, 31, 3, "int", "slider", false, true),
                         mkEnum("method", "灰度阈值方式", {"otsu", "adaptive", "fixed", "dual"}, "otsu"),
                         mkInt("low", "阈值 / 灰度下限", 0, 255, 128),
                         mkInt("high", "灰度上限（dual）", 0, 255, 255),
                         mkBool("invert", "反相（gray/single）", false),
                         mkInt("minPerimeter", "最小周长（0=不限）", 0, 100000, 0),
                         mkInt("maxPerimeter", "最大周长（0=不限）", 0, 100000, 0),
                         mkFloat("minCircularity", "最小圆形度", 0.0, 1.0, 0.0, 0.01),
                         mkFloat("maxCircularity", "最大圆形度", 0.0, 1.0, 1.0, 0.01),
                         mkInt("maxCount", "最多标注", 1, 500, 50),
                         judgeEnableParam(),
                         judgeFieldParam({"count", "totalArea", "meanArea", "colorCount"}, "count"),
                         mkEnum("judgeColor", "判定颜色（colorCount 用）",
                                {"red", "orange", "yellow", "green", "cyan",
                                 "blue", "purple", "black", "white"}, "red"),
                         judgeOpParam("eq"),
                         judgeLowParam(),
                         judgeHighParam(),
                         mkBool("draw", "绘制", true),
                         hiddenRoisParam()}};
        return i;
    }
    void setParams(const json& p) override {
        roisRaw_ = pStr(p, "rois", "");
        roiX_ = pInt(p, "roiX", 0, 0, 99);
        roiY_ = pInt(p, "roiY", 0, 0, 99);
        roiW_ = pInt(p, "roiW", 100, 1, 100);
        roiH_ = pInt(p, "roiH", 100, 1, 100);
        colorMode_ = pStr(p, "colorMode", "gray");
        colorPreset_ = pStr(p, "colorPreset", "custom");
        hMin_ = pInt(p, "hMin", 170, 0, 180);
        hMax_ = pInt(p, "hMax", 10, 0, 180);
        sMin_ = pInt(p, "sMin", 120, 0, 255);
        sMax_ = pInt(p, "sMax", 255, 0, 255);
        vMin_ = pInt(p, "vMin", 80, 0, 255);
        vMax_ = pInt(p, "vMax", 255, 0, 255);
        colorFilter_ = pStr(p, "colorFilter", "all");
        bgTolerance_ = pNum(p, "bgTolerance", 25.0, 1.0, 255.0);
        minConfidence_ = pNum(p, "minConfidence", 0.4, 0.0, 1.0);
        minArea_ = pInt(p, "minArea", 50, 1, 100000);
        maxArea_ = pInt(p, "maxArea", 500000, 0, 2000000);
        open_ = oddInt(pInt(p, "openSize", 3, 0, 31), 0, 31);
        method_ = pStr(p, "method", "otsu");
        low_ = pInt(p, "low", 128, 0, 255);
        high_ = pInt(p, "high", 255, 0, 255);
        invert_ = pBool(p, "invert", false);
        minPerimeter_ = pInt(p, "minPerimeter", 0, 0, 100000);
        maxPerimeter_ = pInt(p, "maxPerimeter", 0, 0, 100000);
        minCircularity_ = pNum(p, "minCircularity", 0.0, 0.0, 1.0);
        maxCircularity_ = pNum(p, "maxCircularity", 1.0, 0.0, 1.0);
        maxCount_ = pInt(p, "maxCount", 50, 1, 500);
        judgeEnable_ = pBool(p, "judgeEnable", false);
        judgeField_ = pStr(p, "judgeField", "count");
        judgeColor_ = pStr(p, "judgeColor", "red");
        judgeOp_ = pStr(p, "judgeOp", "eq");
        judgeLow_ = pNum(p, "judgeLow", 0.0, -1e9, 1e9);
        judgeHigh_ = pNum(p, "judgeHigh", 0.0, -1e9, 1e9);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        const RoiSet set = resolveRoiSet(in, roisRaw_, roiX_, roiY_, roiW_, roiH_);
        const std::vector<cv::Rect>& boxes = set.boxes;
        cv::Mat grayFull = asGray(in);
        cv::Mat bgrFull = asBGR(in);
        cv::Mat canvas = draw_ ? bgrFull.clone() : cv::Mat();
        json items = json::array();
        json roiResults = json::array();
        json colorCounts = json::object();
        int totalKept = 0, totalComponents = 0, unknownSkipped = 0;
        double totalArea = 0.0;

        const std::vector<std::string> filter = splitSequence(colorFilter_);
        const bool filterAll = filter.empty() ||
            std::find(filter.begin(), filter.end(), "all") != filter.end();
        auto colorAllowed = [&](const std::string& code) {
            if (code.empty()) return true;
            if (filterAll) return code != "unknown";
            return std::find(filter.begin(), filter.end(), code) != filter.end();
        };

        BlobColorPreset preset;
        const bool presetOk = colorPreset_ != "custom" &&
                              blobColorPresetRange(colorPreset_, preset);
        const int singleHMin = presetOk ? preset.hMin : hMin_;
        const int singleHMax = presetOk ? preset.hMax : hMax_;
        const int singleSMin = presetOk ? preset.sMin : sMin_;
        const int singleSMax = presetOk ? preset.sMax : sMax_;
        const int singleVMin = presetOk ? preset.vMin : vMin_;
        const int singleVMax = presetOk ? preset.vMax : vMax_;
        const std::string singleCode = presetOk ? colorPreset_ : "custom";
        const std::string singleLabel = presetOk ? preset.label : "自定义";
        const bool useColor = colorMode_ == "single" || colorMode_ == "multi";

        for (size_t ri = 0; ri < boxes.size(); ++ri) {
            const cv::Rect& rb = boxes[ri];
            cv::Mat roiBgr = bgrFull(rb);
            cv::Mat hsvRoi;
            if (useColor) cv::cvtColor(roiBgr, hsvRoi, cv::COLOR_BGR2HSV);
            cv::Mat mask;

            if (colorMode_ == "single") {
                mask = hsvRangeMask(roiBgr, singleHMin, singleHMax,
                                    singleSMin, singleSMax, singleVMin, singleVMax);
                if (invert_) cv::bitwise_not(mask, mask);
            } else if (colorMode_ == "multi") {
                // 背景取 ROI 边框均值，Lab 距离分割；可同时统计多种颜色。
                cv::Mat labRoi;
                cv::cvtColor(roiBgr, labRoi, cv::COLOR_BGR2Lab);
                cv::Mat valid = exclusionMask(roiBgr.size(), rb, set.masks);
                cv::Vec3f bg(0, 0, 0);
                int bgCount = 0;
                const int border = std::min(3, std::min(rb.width, rb.height));
                for (int y = 0; y < labRoi.rows; ++y) {
                    for (int x = 0; x < labRoi.cols; ++x) {
                        const bool onBorder = x < border || y < border ||
                                              x >= labRoi.cols - border ||
                                              y >= labRoi.rows - border;
                        if (!onBorder || valid.at<uchar>(y, x) == 0) continue;
                        const cv::Vec3b p = labRoi.at<cv::Vec3b>(y, x);
                        bg[0] += p[0]; bg[1] += p[1]; bg[2] += p[2];
                        ++bgCount;
                    }
                }
                if (bgCount > 0) bg *= (1.0f / static_cast<float>(bgCount));
                else {
                    const cv::Scalar m = cv::mean(labRoi, valid);
                    bg = cv::Vec3f(static_cast<float>(m[0]), static_cast<float>(m[1]),
                                   static_cast<float>(m[2]));
                }
                cv::Mat diff, diffF;
                cv::absdiff(labRoi, cv::Scalar(bg[0], bg[1], bg[2]), diff);
                diff.convertTo(diffF, CV_32F);
                std::vector<cv::Mat> ch;
                cv::split(diffF, ch);
                cv::Mat mag01, mag;
                cv::magnitude(ch[0], ch[1], mag01);
                cv::magnitude(mag01, ch[2], mag);
                cv::threshold(mag, mask, bgTolerance_, 255, cv::THRESH_BINARY);
                mask.convertTo(mask, CV_8U);
                cv::bitwise_and(mask, valid, mask);
            } else {
                cv::Mat gray = grayFull(rb).clone();
                if (method_ == "dual") {
                    cv::inRange(gray, cv::Scalar(std::min(low_, high_)),
                                cv::Scalar(std::max(low_, high_)), mask);
                } else if (method_ == "adaptive") {
                    cv::adaptiveThreshold(gray, mask, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv::THRESH_BINARY, 31, 5);
                } else if (method_ == "fixed") {
                    cv::threshold(gray, mask, low_, 255, cv::THRESH_BINARY);
                } else {
                    cv::threshold(gray, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
                }
                if (invert_) cv::bitwise_not(mask, mask);
            }

            if (open_ > 1) {
                cv::morphologyEx(mask, mask, cv::MORPH_OPEN,
                                 cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(open_, open_)));
            }
            excludeFromMask(mask, rb, set.masks);

            std::vector<std::vector<cv::Point>> contours;
            cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            int kept = 0;
            double roiArea = 0.0;
            json roiColorCounts = json::object();
            for (size_t ci = 0; ci < contours.size(); ++ci) {
                const auto& c = contours[ci];
                const double area = cv::contourArea(c);
                const double perim = cv::arcLength(c, true);
                if (area < minArea_ || (maxArea_ > 0 && area > maxArea_)) continue;
                if (minPerimeter_ > 0 && perim < minPerimeter_) continue;
                if (maxPerimeter_ > 0 && perim > maxPerimeter_) continue;
                const double circ = perim > 1e-6 ? 4.0 * CV_PI * area / (perim * perim) : 0.0;
                if (circ < minCircularity_ || circ > maxCircularity_) continue;

                std::string colorCode, colorLabel;
                if (colorMode_ == "single") {
                    colorCode = singleCode;
                    colorLabel = singleLabel;
                } else if (colorMode_ == "multi") {
                    cv::Mat compMask = cv::Mat::zeros(roiBgr.size(), CV_8U);
                    cv::drawContours(compMask, contours, static_cast<int>(ci), 255, cv::FILLED);
                    const cv::Scalar m = cv::mean(hsvRoi, compMask);
                    ColorGuess g = classifyHsvColor(m[0], m[1], m[2]);
                    if (g.confidence < minConfidence_) {
                        g.code = "unknown";
                        g.label = "未知";
                    }
                    colorCode = g.code;
                    colorLabel = g.label;
                }
                if (!colorAllowed(colorCode)) {
                    if (colorCode == "unknown") ++unknownSkipped;
                    continue;
                }

                const cv::Rect box = cv::boundingRect(c);
                const cv::Moments mo = cv::moments(c);
                const double cx = mo.m00 > 1e-9 ? mo.m10 / mo.m00 : box.x + box.width * 0.5;
                const double cy = mo.m00 > 1e-9 ? mo.m01 / mo.m00 : box.y + box.height * 0.5;
                ++kept;
                roiArea += area;
                if (!colorCode.empty()) {
                    const int cc = roiColorCounts.value(colorCode, 0);
                    roiColorCounts[colorCode] = cc + 1;
                    const int tc = colorCounts.value(colorCode, 0);
                    colorCounts[colorCode] = tc + 1;
                }
                if (items.size() < 500) {
                    json item = {{"roi", static_cast<int>(ri)},
                                 {"area", area}, {"perimeter", perim},
                                 {"circularity", circ},
                                 {"cx", cx + rb.x}, {"cy", cy + rb.y},
                                 {"x", box.x + rb.x}, {"y", box.y + rb.y},
                                 {"w", box.width}, {"h", box.height}};
                    if (!colorCode.empty()) {
                        item["colorCode"] = colorCode;
                        item["color"] = colorLabel;
                    }
                    items.push_back(std::move(item));
                }
                if (draw_ && kept <= maxCount_) {
                    std::vector<cv::Point> shifted;
                    shifted.reserve(c.size());
                    for (const auto& p : c) shifted.emplace_back(p.x + rb.x, p.y + rb.y);
                    const cv::Scalar color = colorCode.empty()
                        ? accentColor() : blobOutlineColor(colorCode);
                    cv::polylines(canvas, shifted, true, color, 2, cv::LINE_AA);
                    std::string tag = std::to_string(kept);
                    if (!colorCode.empty()) tag += " " + colorShortCode(colorCode);
                    drawTag(canvas, cv::Point(box.x + rb.x,
                                              std::max(14, box.y + rb.y - 4)), tag, color);
                }
            }
            totalKept += kept;
            totalComponents += static_cast<int>(contours.size());
            totalArea += roiArea;
            json rr = {{"index", static_cast<int>(ri)},
                       {"roiPx", {{"x", rb.x}, {"y", rb.y},
                                  {"w", rb.width}, {"h", rb.height}}},
                       {"count", kept},
                       {"components", static_cast<int>(contours.size())},
                       {"totalArea", roiArea},
                       {"meanArea", kept ? roiArea / kept : 0.0}};
            if (useColor) rr["colorCounts"] = roiColorCounts;
            roiResults.push_back(std::move(rr));
            if (draw_) {
                drawRoiRect(canvas, rb, "BLOB n=" + std::to_string(kept));
            }
        }
        if (draw_) drawMaskRects(canvas, set.masks);
        stats["count"] = totalKept;
        stats["components"] = totalComponents;
        stats["totalArea"] = totalArea;
        stats["meanArea"] = totalKept ? totalArea / totalKept : 0.0;
        stats["colorMode"] = colorMode_;
        stats["colorPreset"] = colorPreset_;
        stats["colorFilter"] = colorFilter_;
        stats["bgTolerance"] = bgTolerance_;
        stats["unknownCount"] = unknownSkipped;
        if (useColor) stats["colorCounts"] = colorCounts;
        double judgeVal = totalKept;
        if (judgeField_ == "totalArea") judgeVal = totalArea;
        else if (judgeField_ == "meanArea")
            judgeVal = totalKept ? totalArea / totalKept : 0.0;
        else if (judgeField_ == "colorCount")
            judgeVal = colorCounts.value(judgeColor_, 0);
        const bool ok = judgeValue(stats, judgeVal, judgeEnable_, judgeField_,
                                   judgeOp_, judgeLow_, judgeHigh_);
        stats["judgeColor"] = judgeColor_;
        stats["hit"] = judgeEnable_ ? ok : (totalKept > 0);
        stats["roiCount"] = static_cast<int>(boxes.size());
        stats["maskCount"] = static_cast<int>(set.masks.size());
        stats["rois"] = std::move(roiResults);
        stats["roiPx"] = stats["rois"][0]["roiPx"];
        if (!items.empty()) stats["items"] = items;
        if (draw_ && judgeEnable_) {
            drawTag(canvas, cv::Point(8, 16), ok ? "BLOB OK" : "BLOB NG",
                    ok ? cv::Scalar(60, 200, 80) : cv::Scalar(40, 40, 230));
        }
        out = draw_ ? canvas : in;
    }
private:
    std::string roisRaw_;
    int roiX_ = 0, roiY_ = 0, roiW_ = 100, roiH_ = 100;
    int minArea_ = 50, maxArea_ = 500000, open_ = 3, maxCount_ = 50;
    int low_ = 128, high_ = 255, minPerimeter_ = 0, maxPerimeter_ = 0;
    double minCircularity_ = 0.0, maxCircularity_ = 1.0;
    double judgeLow_ = 0.0, judgeHigh_ = 0.0;
    std::string method_ = "otsu", judgeField_ = "count", judgeOp_ = "eq";
    std::string colorMode_ = "gray", colorPreset_ = "custom";
    std::string colorFilter_ = "all", judgeColor_ = "red";
    int hMin_ = 170, hMax_ = 10, sMin_ = 120, sMax_ = 255, vMin_ = 80, vMax_ = 255;
    double bgTolerance_ = 25.0, minConfidence_ = 0.4;
    bool invert_ = false, judgeEnable_ = false, draw_ = true;
};

// ---------- 特征有无（轮廓匹配 → 命中个数 → present/missing） ----------
class FeaturePresenceOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"feature_presence", "特征有无", "复合",
                        {visionAssetParam("asset", "参考模板", true),
                         mkInt("roiX", "ROI X %", 0, 99, 0),
                         mkInt("roiY", "ROI Y %", 0, 99, 0),
                         mkInt("roiW", "ROI 宽 %", 1, 100, 100),
                         mkInt("roiH", "ROI 高 %", 1, 100, 100),
                         mkFloat("minScore", "最小匹配分数", 0.1, 1.0, 0.6, 0.01, true),
                         mkInt("expectedCount", "期望个数", 1, 1000, 1, "int", "slider", true),
                         mkFloat("angleMin", "起始角度", -180.0, 180.0, -180.0, 1.0),
                         mkFloat("angleMax", "结束角度", -180.0, 180.0, 180.0, 1.0),
                         mkFloat("angleStep", "角度步长", 0.2, 20.0, 4.0, 0.1),
                         mkFloat("scaleMin", "最小尺度", 0.1, 10.0, 1.0, 0.01),
                         mkFloat("scaleMax", "最大尺度", 0.1, 10.0, 1.0, 0.01),
                         mkInt("scaleSteps", "尺度档数", 1, 64, 1),
                         mkBool("draw", "绘制", true),
                         mkBool("drawPoints", "绘制特征点", true),
                         mkInt("pointRadius", "特征点半径 px", 1, 6, 2)}};
        return i;
    }
    void setParams(const json& p) override {
        assetId_ = pStr(p, "asset", "");
        roiX_ = pInt(p, "roiX", 0, 0, 99);
        roiY_ = pInt(p, "roiY", 0, 0, 99);
        roiW_ = pInt(p, "roiW", 100, 1, 100);
        roiH_ = pInt(p, "roiH", 100, 1, 100);
        minScore_ = pNum(p, "minScore", 0.6, 0.1, 1.0);
        expectedCount_ = pInt(p, "expectedCount", 1, 1, 1000);
        angleMin_ = pNum(p, "angleMin", -180.0, -180.0, 180.0);
        angleMax_ = pNum(p, "angleMax", 180.0, -180.0, 180.0);
        angleStep_ = pNum(p, "angleStep", 4.0, 0.2, 20.0);
        scaleMin_ = pNum(p, "scaleMin", 1.0, 0.1, 10.0);
        scaleMax_ = pNum(p, "scaleMax", 1.0, 0.1, 10.0);
        scaleSteps_ = pInt(p, "scaleSteps", 1, 1, 64);
        draw_ = pBool(p, "draw", true);
        drawPoints_ = pBool(p, "drawPoints", true);
        pointRadius_ = pInt(p, "pointRadius", 2, 1, 6);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        ContourMatchOp inner;
        inner.setParams({
            {"asset", assetId_},
            {"angleMin", angleMin_}, {"angleMax", angleMax_}, {"angleStep", angleStep_},
            {"scaleMode", "uniform"}, {"scaleMin", scaleMin_}, {"scaleMax", scaleMax_},
            {"scaleSteps", scaleSteps_},
            {"matchMode", "precise"}, {"minScore", minScore_},
            {"maxCount", std::max(10, expectedCount_ * 4)}, {"overlap", 80},
            {"sort", "score"}, {"contrast", 30}, {"thresholdMode", "manual"},
            {"minChain", 0}, {"chainMode", "min"}, {"polarity", "ignore"},
            {"searchMode", "roi"}, {"speed", 8}, {"feature", 1},
            {"modelX", 50}, {"modelY", 50},
            {"roiX", roiX_}, {"roiY", roiY_}, {"roiW", roiW_}, {"roiH", roiH_},
            {"draw", draw_}, {"drawCenter", false}, {"drawAngle", false},
            {"drawIndex", false}, {"drawPoints", drawPoints_}, {"pointsWidth", 1}
        });
        cv::Mat innerOut;
        json sub;
        inner.apply(in, innerOut, sub);
        const int count = sub.value("count", 0);
        const double best = sub.value("best", 0.0);
        const bool present = count >= expectedCount_;
        const int missing = std::max(0, expectedCount_ - count);
        stats["present"] = present;
        stats["hit"] = present;
        stats["ok"] = present;
        stats["judgeEnabled"] = true;
        stats["judgeValue"] = count;
        stats["judgeField"] = "count";
        stats["judgeOp"] = "ge";
        stats["judgeLow"] = expectedCount_;
        stats["judgeReason"] = "count " + std::to_string(count) + " / 期望 ≥ " +
                               std::to_string(expectedCount_);
        stats["count"] = count;
        stats["expectedCount"] = expectedCount_;
        stats["missingCount"] = missing;
        stats["presentRatio"] = expectedCount_ > 0
            ? static_cast<double>(count) / expectedCount_ : 0.0;
        stats["bestScore"] = best;
        if (sub.contains("items")) stats["items"] = sub["items"];
        if (sub.contains("error")) stats["error"] = sub["error"];

        out = innerOut;
        if (draw_ && !innerOut.empty()) {
            cv::Mat canvas = asBGR(innerOut);
            if (drawPoints_ && sub.contains("items") && sub["items"].is_array()) {
                for (const auto& item : sub["items"]) {
                    if (!item.contains("points") || !item["points"].is_array()) continue;
                    const json& pts = item["points"];
                    const int step = std::max(1, static_cast<int>(pts.size()) / 400);
                    for (int i = 0; i < static_cast<int>(pts.size()); i += step) {
                        const json& p = pts[static_cast<size_t>(i)];
                        if (!p.is_array() || p.size() < 2) continue;
                        cv::circle(canvas,
                                   cv::Point(cvRound(p[0].get<double>()),
                                             cvRound(p[1].get<double>())),
                                   pointRadius_, cv::Scalar(80, 220, 255), -1, cv::LINE_AA);
                    }
                }
            }
            const cv::Scalar color = present ? cv::Scalar(60, 200, 80) : cv::Scalar(40, 40, 230);
            const cv::Rect band(0, 0, std::min(canvas.cols, 260), 26);
            cv::rectangle(canvas, band, color, cv::FILLED);
            std::ostringstream txt;
            txt << (present ? "PRESENT" : "MISSING") << "  " << count
                << "/" << expectedCount_;
            cv::putText(canvas, txt.str(), cv::Point(8, 19), cv::FONT_HERSHEY_SIMPLEX,
                        0.6, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
            out = canvas;
        }
    }
private:
    std::string assetId_;
    int roiX_ = 0, roiY_ = 0, roiW_ = 100, roiH_ = 100, expectedCount_ = 1;
    double minScore_ = 0.6, angleMin_ = -180.0, angleMax_ = 180.0, angleStep_ = 4.0;
    double scaleMin_ = 1.0, scaleMax_ = 1.0;
    int scaleSteps_ = 1, pointRadius_ = 2;
    bool draw_ = true, drawPoints_ = true;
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
    r.add("feature_presence", [] { return std::make_unique<FeaturePresenceOp>(); });
    r.add("enhance_auto",   [] { return std::make_unique<EnhanceAutoOp>(); });
    r.add("shape_locate",   [] { return std::make_unique<ShapeLocateOp>(); });
    r.add("code_scan",      [] { return std::make_unique<CodeScanOp>(); });
}

} // namespace ops
