#pragma once
#include "assets.h"
#include "measure_common.h"
#include "param.h"

#include <opencv2/geometry/2d.hpp>   // OpenCV 5: boundingRect 等轮廓几何
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/objdetect/barcode.hpp>

#include <algorithm>
#include <cmath>
#include <cctype>
#include <map>
#include <regex>
#include <string>
#include <vector>

namespace ops {

// ==================== 测量/检测工具公共助手 ====================
// 目标：与 VisionMaster 的“ROI → 预处理 → 核心算法 → 原始结果”一致。
// 判定不在这里做；条件判定由 condition 节点读取本节点 stats。

struct RoiRect {
    cv::Rect box;
    int xPct = 0, yPct = 0, wPct = 100, hPct = 100;
};

inline RoiRect percentRoi(const cv::Mat& in, int xp, int yp, int wp, int hp) {
    RoiRect r;
    r.xPct = std::clamp(xp, 0, 99);
    r.yPct = std::clamp(yp, 0, 99);
    r.wPct = std::clamp(wp, 1, 100 - r.xPct);
    r.hPct = std::clamp(hp, 1, 100 - r.yPct);
    const int x = std::clamp(cvRound(in.cols * 0.01 * r.xPct), 0, in.cols - 1);
    const int y = std::clamp(cvRound(in.rows * 0.01 * r.yPct), 0, in.rows - 1);
    const int w = std::max(1, std::min(in.cols - x, cvRound(in.cols * 0.01 * r.wPct)));
    const int h = std::max(1, std::min(in.rows - y, cvRound(in.rows * 0.01 * r.hPct)));
    r.box = cv::Rect(x, y, w, h);
    return r;
}

// 多 ROI：rois 为归一化矩形数组；exclude=true 的条目是屏蔽区（从所有 ROI 中排除）。
// 为空时回退到 roiX/Y/W/H 百分比矩形。
struct RoiSet {
    std::vector<cv::Rect> boxes;
    std::vector<cv::Rect> masks;
};

inline RoiSet resolveRoiSet(const cv::Mat& in, const std::string& raw,
                            int xp, int yp, int wp, int hp) {
    RoiSet set;
    if (!raw.empty()) {
        try {
            const json arr = json::parse(raw);
            if (arr.is_array()) {
                for (const auto& o : arr) {
                    if (!o.is_object()) continue;
                    const float x = o.value("x", -1.0f), y = o.value("y", -1.0f);
                    const float w = o.value("w", 0.0f), h = o.value("h", 0.0f);
                    if (x < 0.0f || y < 0.0f || w <= 0.0f || h <= 0.0f) continue;
                    cv::Rect r(cvRound(x * in.cols), cvRound(y * in.rows),
                               cvRound(w * in.cols), cvRound(h * in.rows));
                    r &= cv::Rect(0, 0, in.cols, in.rows);
                    if (r.width < 2 || r.height < 2) continue;
                    if (o.value("exclude", false)) set.masks.push_back(r);
                    else set.boxes.push_back(r);
                }
            }
        } catch (...) {
        }
    }
    if (set.boxes.empty()) set.boxes.push_back(percentRoi(in, xp, yp, wp, hp).box);
    return set;
}

inline std::vector<cv::Rect> resolveRoiBoxes(const cv::Mat& in, const std::string& raw,
                                             int xp, int yp, int wp, int hp) {
    return resolveRoiSet(in, raw, xp, yp, wp, hp).boxes;
}

// 把屏蔽区（图像坐标）从 ROI 局部掩膜中挖掉。
inline void excludeFromMask(cv::Mat& mask, const cv::Rect& roiBox,
                            const std::vector<cv::Rect>& masks) {
    if (mask.empty() || masks.empty()) return;
    for (const cv::Rect& m : masks) {
        const cv::Rect inter = m & roiBox;
        if (inter.width <= 0 || inter.height <= 0) continue;
        cv::rectangle(mask,
                      cv::Rect(inter.x - roiBox.x, inter.y - roiBox.y,
                               inter.width, inter.height),
                      cv::Scalar(0), cv::FILLED);
    }
}

// 有效像素掩膜：ROI 内为 255，屏蔽区为 0。
inline cv::Mat exclusionMask(const cv::Size& size, const cv::Rect& roiBox,
                             const std::vector<cv::Rect>& masks) {
    cv::Mat valid(size, CV_8U, cv::Scalar(255));
    excludeFromMask(valid, roiBox, masks);
    return valid;
}

inline void drawMaskRects(cv::Mat& canvas, const std::vector<cv::Rect>& masks) {
    for (const cv::Rect& m : masks) {
        cv::rectangle(canvas, m, cv::Scalar(60, 60, 255), 2, cv::LINE_AA);
        drawTag(canvas, cv::Point(m.x, std::max(14, m.y - 4)), "MASK");
    }
}

inline ParamDef hiddenRoisParam() {
    ParamDef d = mkStr("rois", "ROI 图形", "", false);
    d.hidden = true;
    return d;
}

inline cv::Mat openMask(const cv::Mat& mask, int ksize) {
    if (ksize <= 1) return mask;
    cv::Mat out;
    const int k = oddInt(ksize, 3, 31);
    cv::morphologyEx(mask, out, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k)));
    return out;
}

inline cv::Mat grayRangeMask(const cv::Mat& gray, int lo, int hi) {
    // 对齐 VisionMaster 像素统计：下限 ≤ 上限时统计区间内；
    // 下限 > 上限时统计补集 [0, 上限] ∪ [下限, 255]。
    cv::Mat mask;
    if (lo <= hi) {
        cv::inRange(gray, cv::Scalar(lo), cv::Scalar(hi), mask);
    } else {
        cv::Mat m1, m2;
        cv::inRange(gray, cv::Scalar(0), cv::Scalar(hi), m1);
        cv::inRange(gray, cv::Scalar(lo), cv::Scalar(255), m2);
        cv::bitwise_or(m1, m2, mask);
    }
    return mask;
}

// HSV 颜色范围：H 0–180，S/V 0–255；hMin>hMax 时按跨 0° 的两段处理（红色）
inline cv::Mat hsvRangeMask(const cv::Mat& bgr, int hMin, int hMax,
                            int sMin, int sMax, int vMin, int vMax) {
    cv::Mat hsv, mask;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    const int sl = std::clamp(sMin, 0, 255), sh = std::clamp(sMax, 0, 255);
    const int vl = std::clamp(vMin, 0, 255), vh = std::clamp(vMax, 0, 255);
    if (hMin <= hMax) {
        cv::inRange(hsv, cv::Scalar(std::clamp(hMin, 0, 180), sl, vl),
                    cv::Scalar(std::clamp(hMax, 0, 180), sh, vh), mask);
    } else {
        cv::Mat m1, m2;
        cv::inRange(hsv, cv::Scalar(0, sl, vl),
                    cv::Scalar(std::clamp(hMax, 0, 180), sh, vh), m1);
        cv::inRange(hsv, cv::Scalar(std::clamp(hMin, 0, 180), sl, vl),
                    cv::Scalar(180, sh, vh), m2);
        cv::bitwise_or(m1, m2, mask);
    }
    return mask;
}

// ---------- 统一判定（对齐 VisionMaster 的上下限 / 期望值判定） ----------
// 各测量/识别工具内置判定：启用后输出 ok / judgeValue / judgeReason，
// 并把 hit 更新为判定结果，节点卡片直接显示 OK/NG。
inline ParamDef judgeEnableParam(bool def = false) {
    return mkBool("judgeEnable", "启用判定", def);
}
inline ParamDef judgeFieldParam(std::vector<std::string> opts, const char* def) {
    return mkEnum("judgeField", "判定字段", std::move(opts), def);
}
inline ParamDef judgeOpParam(const char* def = "between") {
    return mkEnum("judgeOp", "判定方式",
                  {"ge", "le", "gt", "lt", "between", "outside", "eq"}, def);
}
inline ParamDef judgeLowParam(double def = 0.0) {
    return mkFloat("judgeLow", "判定下限 / 期望值", -1e9, 1e9, def, 0.01);
}
inline ParamDef judgeHighParam(double def = 0.0) {
    return mkFloat("judgeHigh", "判定上限", -1e9, 1e9, def, 0.01);
}

inline std::string judgeNum(double v) {
    std::ostringstream oss;
    oss.precision(6);
    oss << v;
    return oss.str();
}

inline bool judgeValue(json& stats, double value, bool enabled,
                       const std::string& field, const std::string& op,
                       double low, double high) {
    stats["judgeEnabled"] = enabled;
    stats["judgeValue"] = value;
    stats["judgeField"] = field;
    stats["judgeOp"] = op;
    stats["judgeLow"] = low;
    stats["judgeHigh"] = high;
    if (!enabled) {
        stats["ok"] = true;
        stats["judgeReason"] = "判定未启用";
        return true;
    }
    const double lo = std::min(low, high);
    const double hi = std::max(low, high);
    bool ok = false;
    std::string reason;
    if (op == "ge") {
        ok = value >= low;
        reason = ">= " + judgeNum(low);
    } else if (op == "le") {
        ok = value <= low;
        reason = "<= " + judgeNum(low);
    } else if (op == "gt") {
        ok = value > low;
        reason = "> " + judgeNum(low);
    } else if (op == "lt") {
        ok = value < low;
        reason = "< " + judgeNum(low);
    } else if (op == "between") {
        ok = value >= lo && value <= hi;
        reason = judgeNum(lo) + " ~ " + judgeNum(hi);
    } else if (op == "outside") {
        ok = value < lo || value > hi;
        reason = "不在 " + judgeNum(lo) + " ~ " + judgeNum(hi);
    } else if (op == "eq") {
        ok = std::fabs(value - low) <= 1e-6;
        reason = "== " + judgeNum(low);
    } else {
        reason = "未知判定方式: " + op;
    }
    stats["ok"] = ok;
    stats["judgeReason"] = reason;
    return ok;
}

inline bool matchExpectedText(const std::string& text, const std::string& expected,
                              const std::string& mode) {
    if (expected.empty()) return true;
    if (mode == "equals") return text == expected;
    if (mode == "regex") {
        try {
            return std::regex_search(text, std::regex(expected));
        } catch (const std::regex_error&) {
            return false;
        }
    }
    return text.find(expected) != std::string::npos;
}

inline json componentItems(const cv::Mat& mask, const cv::Rect& roi,
                           int minArea, int maxArea, int& count, int& totalArea) {
    cv::Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
    json items = json::array();
    count = 0;
    totalArea = 0;
    for (int i = 1; i < n; ++i) {
        const int area = stats.at<int>(i, cv::CC_STAT_AREA);
        totalArea += area;
        if (area < minArea || (maxArea > 0 && area > maxArea)) continue;
        ++count;
        if (items.size() >= 200) continue;
        const cv::Rect box(stats.at<int>(i, cv::CC_STAT_LEFT) + roi.x,
                           stats.at<int>(i, cv::CC_STAT_TOP) + roi.y,
                           stats.at<int>(i, cv::CC_STAT_WIDTH),
                           stats.at<int>(i, cv::CC_STAT_HEIGHT));
        items.push_back({{"area", area},
                         {"cx", centroids.at<double>(i, 0) + roi.x},
                         {"cy", centroids.at<double>(i, 1) + roi.y},
                         {"x", box.x}, {"y", box.y},
                         {"w", box.width}, {"h", box.height}});
    }
    return items;
}

inline void drawRoiRect(cv::Mat& canvas, const cv::Rect& r, const std::string& label = "") {
    cv::rectangle(canvas, r, cv::Scalar(0, 180, 255), 2, cv::LINE_AA);
    if (!label.empty()) drawTag(canvas, cv::Point(r.x, std::max(14, r.y - 4)), label);
}

inline double meanSSIM(const cv::Mat& a8, const cv::Mat& b8, const cv::Mat& mask = cv::Mat()) {
    if (a8.empty() || b8.empty() || a8.size() != b8.size()) return 0.0;
    cv::Mat a, b;
    a8.convertTo(a, CV_32F);
    b8.convertTo(b, CV_32F);
    cv::Mat mu1, mu2;
    cv::GaussianBlur(a, mu1, cv::Size(11, 11), 1.5);
    cv::GaussianBlur(b, mu2, cv::Size(11, 11), 1.5);
    cv::Mat s1, s2, s12;
    cv::GaussianBlur(a.mul(a), s1, cv::Size(11, 11), 1.5);
    cv::GaussianBlur(b.mul(b), s2, cv::Size(11, 11), 1.5);
    cv::GaussianBlur(a.mul(b), s12, cv::Size(11, 11), 1.5);
    s1 -= mu1.mul(mu1);
    s2 -= mu2.mul(mu2);
    s12 -= mu1.mul(mu2);
    const double C1 = 6.5025, C2 = 58.5225;
    cv::Mat t1 = mu1.mul(mu2) * 2.0 + C1;
    cv::Mat t2 = s12 * 2.0 + C2;
    cv::Mat t3 = mu1.mul(mu1) + mu2.mul(mu2) + C1;
    cv::Mat t4 = s1 + s2 + C2;
    cv::Mat num = t1.mul(t2);
    cv::Mat den = t3.mul(t4);
    cv::Mat q;
    cv::divide(num, den, q);
    if (mask.empty()) return cv::mean(q)[0];
    return cv::mean(q, mask)[0];
}

inline ParamDef visionAssetParam(const char* key, const char* label, bool primary) {
    ParamDef d;
    d.key = key;
    d.label = label;
    d.type = "asset";
    d.control = "asset";
    d.primary = primary;
    d.assetKind = "template";
    d.def = "";
    return d;
}

// ==================== 灰度面积 ====================
class GrayAreaOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"gray_area", "灰度面积", "测量",
                        {mkInt("roiX", "ROI X %", 0, 99, 0),
                         mkInt("roiY", "ROI Y %", 0, 99, 0),
                         mkInt("roiW", "ROI 宽 %", 1, 100, 100),
                         mkInt("roiH", "ROI 高 %", 1, 100, 100),
                         hiddenRoisParam(),
                         mkInt("grayMin", "灰度下限", 0, 255, 0, "int", "slider", true),
                         mkInt("grayMax", "灰度上限", 0, 255, 100, "int", "slider", true),
                         mkInt("openSize", "去噪核", 0, 31, 0, "int", "slider", false, true),
                         mkInt("minArea", "最小连通面积", 1, 1000000, 1, "int", "slider"),
                         mkInt("maxArea", "最大连通面积（0=不限）", 0, 10000000, 0),
                         mkFloat("mmPerPixel", "像素尺寸 mm/px", 0.0, 1000.0, 0.0, 0.01),
                         judgeEnableParam(),
                         judgeFieldParam({"areaPx", "areaMM2", "areaRatio", "count"}, "areaMM2"),
                         judgeOpParam(),
                         judgeLowParam(),
                         judgeHighParam(),
                         mkBool("showArea", "显示区域覆盖", true),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        roiX_ = pInt(p, "roiX", 0, 0, 99);
        roiY_ = pInt(p, "roiY", 0, 0, 99);
        roiW_ = pInt(p, "roiW", 100, 1, 100);
        roiH_ = pInt(p, "roiH", 100, 1, 100);
        roisRaw_ = pStr(p, "rois", "");
        grayMin_ = pInt(p, "grayMin", 0, 0, 255);
        grayMax_ = pInt(p, "grayMax", 100, 0, 255);
        open_ = oddInt(pInt(p, "openSize", 0, 0, 31), 0, 31);
        minArea_ = pInt(p, "minArea", 1, 1, 1000000);
        maxArea_ = pInt(p, "maxArea", 0, 0, 10000000);
        mmPerPixel_ = pNum(p, "mmPerPixel", 0.0, 0.0, 1000.0);
        judgeEnable_ = pBool(p, "judgeEnable", false);
        judgeField_ = pStr(p, "judgeField", "areaMM2");
        judgeOp_ = pStr(p, "judgeOp", "between");
        judgeLow_ = pNum(p, "judgeLow", 0.0, -1e9, 1e9);
        judgeHigh_ = pNum(p, "judgeHigh", 0.0, -1e9, 1e9);
        showArea_ = pBool(p, "showArea", true);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        const RoiSet set = resolveRoiSet(in, roisRaw_, roiX_, roiY_, roiW_, roiH_);
        const std::vector<cv::Rect>& boxes = set.boxes;
        cv::Mat gray = asGray(in);
        cv::Mat canvas = draw_ ? asBGR(in) : cv::Mat();
        json allItems = json::array();
        json roiResults = json::array();
        int totalArea = 0, totalCount = 0;
        double totalRoiArea = 0.0;
        double matchSumX = 0.0, matchSumY = 0.0, matchWeight = 0.0;
        for (size_t i = 0; i < boxes.size(); ++i) {
            const cv::Rect& box = boxes[i];
            cv::Mat roiGray = gray(box).clone();
            cv::Mat mask = openMask(grayRangeMask(roiGray, grayMin_, grayMax_), open_);
            excludeFromMask(mask, box, set.masks);
            int count = 0, area = 0;
            json items = componentItems(mask, box, minArea_, maxArea_, count, area);
            const int validArea = set.masks.empty()
                ? std::max(1, box.area()) : std::max(1, cv::countNonZero(exclusionMask(box.size(), box, set.masks)));
            // 匹配点：本 ROI 内连通域的面积加权中心（无连通域时回退 ROI 中心）。
            double roiSumX = 0.0, roiSumY = 0.0, roiWeight = 0.0;
            for (const auto& it : items) {
                const double a = it.value("area", 0.0);
                roiSumX += it.value("cx", 0.0) * a;
                roiSumY += it.value("cy", 0.0) * a;
                roiWeight += a;
            }
            const double roiMatchX = roiWeight > 0.0
                ? roiSumX / roiWeight : box.x + box.width * 0.5;
            const double roiMatchY = roiWeight > 0.0
                ? roiSumY / roiWeight : box.y + box.height * 0.5;
            matchSumX += roiSumX;
            matchSumY += roiSumY;
            matchWeight += roiWeight;
            totalArea += area;
            totalCount += count;
            totalRoiArea += validArea;
            for (auto& it : items) allItems.push_back(it);
            roiResults.push_back({{"index", static_cast<int>(i)},
                                  {"roiPx", {{"x", box.x}, {"y", box.y},
                                             {"w", box.width}, {"h", box.height}}},
                                  {"areaPx", area},
                                  {"areaRatio", static_cast<double>(area) / validArea},
                                  {"count", count}, {"items", items},
                                  {"matchX", roiMatchX}, {"matchY", roiMatchY}});
            if (draw_) {
                if (showArea_) {
                    // 实心绿色覆盖：只替换计入面积的像素，不做透明混合。
                    canvas(box).setTo(cv::Scalar(0, 220, 120), mask);
                }
                drawRoiRect(canvas, box, "GRAY AREA " + std::to_string(i + 1));
                for (const auto& it : items) {
                    cv::rectangle(canvas, cv::Rect(it["x"].get<int>(), it["y"].get<int>(),
                                                   it["w"].get<int>(), it["h"].get<int>()),
                                  accentColor(), 1, cv::LINE_AA);
                }
            }
        }
        if (matchWeight > 0.0) {
            stats["matchX"] = matchSumX / matchWeight;
            stats["matchY"] = matchSumY / matchWeight;
            if (mmPerPixel_ > 0.0) {
                stats["matchXMM"] = stats["matchX"].get<double>() * mmPerPixel_;
                stats["matchYMM"] = stats["matchY"].get<double>() * mmPerPixel_;
            }
        }
        if (draw_) drawMaskRects(canvas, set.masks);
        stats["areaPx"] = totalArea;
        stats["areaRatio"] = totalArea / std::max(1.0, totalRoiArea);
        stats["count"] = totalCount;
        stats["components"] = static_cast<int>(allItems.size());
        stats["roiCount"] = static_cast<int>(boxes.size());
        stats["maskCount"] = static_cast<int>(set.masks.size());
        stats["rois"] = std::move(roiResults);
        stats["grayMin"] = grayMin_;
        stats["grayMax"] = grayMax_;
        if (mmPerPixel_ > 0.0) {
            stats["mmPerPixel"] = mmPerPixel_;
            stats["areaMM2"] = totalArea * mmPerPixel_ * mmPerPixel_;
        }
        double judgeVal = totalArea;
        if (judgeField_ == "areaRatio") {
            judgeVal = totalArea / std::max(1.0, totalRoiArea);
        } else if (judgeField_ == "areaMM2") {
            judgeVal = mmPerPixel_ > 0.0
                ? totalArea * mmPerPixel_ * mmPerPixel_ : totalArea;
        } else if (judgeField_ == "count") {
            judgeVal = totalCount;
        }
        const bool ok = judgeValue(stats, judgeVal, judgeEnable_, judgeField_,
                                   judgeOp_, judgeLow_, judgeHigh_);
        if (judgeEnable_) stats["hit"] = ok;
        if (!allItems.empty()) stats["items"] = std::move(allItems);
        if (draw_) {
            std::ostringstream txt;
            txt << "area=" << totalArea << "px  n=" << totalCount;
            if (judgeEnable_) txt << "  " << (ok ? "OK" : "NG");
            drawTag(canvas, cv::Point(boxes.front().x, boxes.front().y + boxes.front().height + 14), txt.str());
        }
        out = draw_ ? canvas : in;
    }
private:
    std::string roisRaw_;
    int roiX_ = 0, roiY_ = 0, roiW_ = 100, roiH_ = 100;
    int grayMin_ = 0, grayMax_ = 100, open_ = 0, minArea_ = 1, maxArea_ = 0;
    double mmPerPixel_ = 0.0;
    double judgeLow_ = 0.0, judgeHigh_ = 0.0;
    std::string judgeField_ = "areaMM2", judgeOp_ = "between";
    bool judgeEnable_ = false, showArea_ = true, draw_ = true;
};

// ==================== 颜色面积 ====================
class ColorAreaOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"color_area", "颜色面积", "测量",
                        {mkInt("roiX", "ROI X %", 0, 99, 0),
                         mkInt("roiY", "ROI Y %", 0, 99, 0),
                         mkInt("roiW", "ROI 宽 %", 1, 100, 100),
                         mkInt("roiH", "ROI 高 %", 1, 100, 100),
                         hiddenRoisParam(),
                         mkInt("hMin", "H 下限", 0, 180, 0, "int", "slider", true),
                         mkInt("hMax", "H 上限", 0, 180, 10, "int", "slider", true),
                         mkInt("sMin", "S 下限", 0, 255, 80),
                         mkInt("sMax", "S 上限", 0, 255, 255),
                         mkInt("vMin", "V 下限", 0, 255, 50),
                         mkInt("vMax", "V 上限", 0, 255, 255),
                         mkInt("openSize", "去噪核", 0, 31, 0, "int", "slider", false, true),
                         mkInt("minArea", "最小连通面积", 1, 1000000, 1, "int", "slider"),
                         mkInt("maxArea", "最大连通面积（0=不限）", 0, 10000000, 0),
                         mkFloat("mmPerPixel", "像素尺寸 mm/px", 0.0, 1000.0, 0.0, 0.01),
                         judgeEnableParam(),
                         judgeFieldParam({"areaPx", "areaMM2", "areaRatio", "count"}, "areaMM2"),
                         judgeOpParam(),
                         judgeLowParam(),
                         judgeHighParam(),
                         mkBool("showArea", "显示区域覆盖", true),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        roiX_ = pInt(p, "roiX", 0, 0, 99);
        roiY_ = pInt(p, "roiY", 0, 0, 99);
        roiW_ = pInt(p, "roiW", 100, 1, 100);
        roiH_ = pInt(p, "roiH", 100, 1, 100);
        roisRaw_ = pStr(p, "rois", "");
        hMin_ = pInt(p, "hMin", 0, 0, 180);
        hMax_ = pInt(p, "hMax", 10, 0, 180);
        sMin_ = pInt(p, "sMin", 80, 0, 255);
        sMax_ = pInt(p, "sMax", 255, 0, 255);
        vMin_ = pInt(p, "vMin", 50, 0, 255);
        vMax_ = pInt(p, "vMax", 255, 0, 255);
        open_ = oddInt(pInt(p, "openSize", 0, 0, 31), 0, 31);
        minArea_ = pInt(p, "minArea", 1, 1, 1000000);
        maxArea_ = pInt(p, "maxArea", 0, 0, 10000000);
        mmPerPixel_ = pNum(p, "mmPerPixel", 0.0, 0.0, 1000.0);
        judgeEnable_ = pBool(p, "judgeEnable", false);
        judgeField_ = pStr(p, "judgeField", "areaMM2");
        judgeOp_ = pStr(p, "judgeOp", "between");
        judgeLow_ = pNum(p, "judgeLow", 0.0, -1e9, 1e9);
        judgeHigh_ = pNum(p, "judgeHigh", 0.0, -1e9, 1e9);
        showArea_ = pBool(p, "showArea", true);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        const RoiSet set = resolveRoiSet(in, roisRaw_, roiX_, roiY_, roiW_, roiH_);
        const std::vector<cv::Rect>& boxes = set.boxes;
        cv::Mat bgrFull = asBGR(in);
        cv::Mat canvas = draw_ ? bgrFull.clone() : cv::Mat();
        json allItems = json::array();
        json roiResults = json::array();
        int totalArea = 0, totalCount = 0;
        double totalRoiArea = 0.0;
        double matchSumX = 0.0, matchSumY = 0.0, matchWeight = 0.0;
        for (size_t i = 0; i < boxes.size(); ++i) {
            const cv::Rect& box = boxes[i];
            cv::Mat mask = openMask(hsvRangeMask(bgrFull(box), hMin_, hMax_, sMin_, sMax_, vMin_, vMax_), open_);
            excludeFromMask(mask, box, set.masks);
            int count = 0, area = 0;
            json items = componentItems(mask, box, minArea_, maxArea_, count, area);
            const int validArea = set.masks.empty()
                ? std::max(1, box.area()) : std::max(1, cv::countNonZero(exclusionMask(box.size(), box, set.masks)));
            double roiSumX = 0.0, roiSumY = 0.0, roiWeight = 0.0;
            for (const auto& it : items) {
                const double a = it.value("area", 0.0);
                roiSumX += it.value("cx", 0.0) * a;
                roiSumY += it.value("cy", 0.0) * a;
                roiWeight += a;
            }
            const double roiMatchX = roiWeight > 0.0
                ? roiSumX / roiWeight : box.x + box.width * 0.5;
            const double roiMatchY = roiWeight > 0.0
                ? roiSumY / roiWeight : box.y + box.height * 0.5;
            matchSumX += roiSumX;
            matchSumY += roiSumY;
            matchWeight += roiWeight;
            totalArea += area;
            totalCount += count;
            totalRoiArea += validArea;
            for (auto& it : items) allItems.push_back(it);
            roiResults.push_back({{"index", static_cast<int>(i)},
                                  {"roiPx", {{"x", box.x}, {"y", box.y},
                                             {"w", box.width}, {"h", box.height}}},
                                  {"areaPx", area},
                                  {"areaRatio", static_cast<double>(area) / validArea},
                                  {"count", count}, {"items", items},
                                  {"matchX", roiMatchX}, {"matchY", roiMatchY}});
            if (draw_) {
                if (showArea_) {
                    // 实心绿色覆盖：只替换计入面积的像素，不做透明混合。
                    canvas(box).setTo(cv::Scalar(0, 220, 120), mask);
                }
                drawRoiRect(canvas, box, "COLOR AREA " + std::to_string(i + 1));
                for (const auto& it : items) {
                    cv::rectangle(canvas, cv::Rect(it["x"].get<int>(), it["y"].get<int>(),
                                                   it["w"].get<int>(), it["h"].get<int>()),
                                  accentColor(), 1, cv::LINE_AA);
                }
            }
        }
        if (draw_) drawMaskRects(canvas, set.masks);
        if (matchWeight > 0.0) {
            stats["matchX"] = matchSumX / matchWeight;
            stats["matchY"] = matchSumY / matchWeight;
            if (mmPerPixel_ > 0.0) {
                stats["matchXMM"] = stats["matchX"].get<double>() * mmPerPixel_;
                stats["matchYMM"] = stats["matchY"].get<double>() * mmPerPixel_;
            }
        }
        stats["areaPx"] = totalArea;
        stats["areaRatio"] = totalArea / std::max(1.0, totalRoiArea);
        stats["count"] = totalCount;
        stats["components"] = static_cast<int>(allItems.size());
        stats["roiCount"] = static_cast<int>(boxes.size());
        stats["maskCount"] = static_cast<int>(set.masks.size());
        stats["rois"] = std::move(roiResults);
        stats["hsv"] = {{"hMin", hMin_}, {"hMax", hMax_}, {"sMin", sMin_},
                        {"sMax", sMax_}, {"vMin", vMin_}, {"vMax", vMax_}};
        if (mmPerPixel_ > 0.0) {
            stats["mmPerPixel"] = mmPerPixel_;
            stats["areaMM2"] = totalArea * mmPerPixel_ * mmPerPixel_;
        }
        double judgeVal = totalArea;
        if (judgeField_ == "areaRatio") {
            judgeVal = totalArea / std::max(1.0, totalRoiArea);
        } else if (judgeField_ == "areaMM2") {
            judgeVal = mmPerPixel_ > 0.0
                ? totalArea * mmPerPixel_ * mmPerPixel_ : totalArea;
        } else if (judgeField_ == "count") {
            judgeVal = totalCount;
        }
        const bool ok = judgeValue(stats, judgeVal, judgeEnable_, judgeField_,
                                   judgeOp_, judgeLow_, judgeHigh_);
        if (judgeEnable_) stats["hit"] = ok;
        if (!allItems.empty()) stats["items"] = std::move(allItems);
        if (draw_) {
            std::ostringstream txt;
            txt << "area=" << totalArea << "px  ratio="
                << (totalArea / std::max(1.0, totalRoiArea) * 100.0) << "%";
            if (judgeEnable_) txt << "  " << (ok ? "OK" : "NG");
            drawTag(canvas, cv::Point(boxes.front().x, boxes.front().y + boxes.front().height + 14), txt.str());
        }
        out = draw_ ? canvas : in;
    }
private:
    std::string roisRaw_;
    int roiX_ = 0, roiY_ = 0, roiW_ = 100, roiH_ = 100;
    int hMin_ = 0, hMax_ = 10, sMin_ = 80, sMax_ = 255, vMin_ = 50, vMax_ = 255;
    int open_ = 0, minArea_ = 1, maxArea_ = 0;
    double mmPerPixel_ = 0.0, judgeLow_ = 0.0, judgeHigh_ = 0.0;
    std::string judgeField_ = "areaMM2", judgeOp_ = "between";
    bool judgeEnable_ = false, showArea_ = true, draw_ = true;
};

// ==================== 灰度比对 ====================
class GrayCompareOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"gray_compare", "灰度比对", "测量",
                        {visionAssetParam("reference", "参考图（标准件）", true),
                         mkInt("roiX", "ROI X %", 0, 99, 0),
                         mkInt("roiY", "ROI Y %", 0, 99, 0),
                         mkInt("roiW", "ROI 宽 %", 1, 100, 100),
                         mkInt("roiH", "ROI 高 %", 1, 100, 100),
                         hiddenRoisParam(),
                         mkEnum("diffMode", "差异模式", {"abs", "signed"}, "abs", true),
                         mkInt("diffThreshold", "像素差阈值（abs）", 0, 255, 10),
                         mkInt("diffLow", "过暗阈值（signed）", -255, 255, -10),
                         mkInt("diffHigh", "过亮阈值（signed）", -255, 255, 10),
                         mkInt("minDiffArea", "最小差异面积 px（0=不限）", 0, 100000, 0),
                         mkInt("diffOpenSize", "差异去噪核", 0, 31, 0, "int", "slider", false, true),
                         mkBool("showDiff", "显示差异点/区域", true),
                         mkBool("drawDiffPoints", "绘制差异点", true),
                         mkInt("maxDiffPoints", "最多差异点", 1, 10000, 1200),
                         judgeEnableParam(),
                         judgeFieldParam({"ssim", "diffRatio", "meanAbsDiff", "histCorr", "meanDiff"}, "ssim"),
                         judgeOpParam("ge"),
                         judgeLowParam(),
                         judgeHighParam(),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        refId_ = pStr(p, "reference", "");
        roiX_ = pInt(p, "roiX", 0, 0, 99);
        roiY_ = pInt(p, "roiY", 0, 0, 99);
        roiW_ = pInt(p, "roiW", 100, 1, 100);
        roiH_ = pInt(p, "roiH", 100, 1, 100);
        roisRaw_ = pStr(p, "rois", "");
        diffMode_ = pStr(p, "diffMode", "abs");
        diffThreshold_ = pInt(p, "diffThreshold", 10, 0, 255);
        diffLow_ = pInt(p, "diffLow", -10, -255, 255);
        diffHigh_ = pInt(p, "diffHigh", 10, -255, 255);
        minDiffArea_ = pInt(p, "minDiffArea", 0, 0, 100000);
        diffOpen_ = oddInt(pInt(p, "diffOpenSize", 0, 0, 31), 0, 31);
        showDiff_ = pBool(p, "showDiff", true);
        drawDiffPoints_ = pBool(p, "drawDiffPoints", true);
        maxDiffPoints_ = pInt(p, "maxDiffPoints", 1200, 1, 10000);
        judgeEnable_ = pBool(p, "judgeEnable", false);
        judgeField_ = pStr(p, "judgeField", "ssim");
        judgeOp_ = pStr(p, "judgeOp", "ge");
        judgeLow_ = pNum(p, "judgeLow", 0.0, -1e9, 1e9);
        judgeHigh_ = pNum(p, "judgeHigh", 0.0, -1e9, 1e9);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat ref = AssetStore::instance().image(refId_);
        if (ref.empty()) {
            out = in;
            stats["error"] = "参考图缺失: " + refId_;
            return;
        }
        cv::Mat refGray = asGray(ref);
        if (refGray.size() != in.size())
            cv::resize(refGray, refGray, in.size(), 0, 0, cv::INTER_AREA);
        cv::Mat gray = asGray(in);
        const RoiSet set = resolveRoiSet(in, roisRaw_, roiX_, roiY_, roiW_, roiH_);
        const std::vector<cv::Rect>& boxes = set.boxes;
        cv::Mat canvas = draw_ ? asBGR(in) : cv::Mat();
        json roiResults = json::array();
        double wsum = 0.0, meanSum = 0.0, stdSum = 0.0, refMeanSum = 0.0, refStdSum = 0.0;
        double diffSum = 0.0, absDiffSum = 0.0, corrSum = 0.0, ssimSum = 0.0, ratioSum = 0.0;
        int diffPixelsSum = 0, diffRegionsSum = 0;
        for (size_t i = 0; i < boxes.size(); ++i) {
            const cv::Rect& box = boxes[i];
            cv::Mat a = gray(box), b = refGray(box);
            const cv::Mat valid = set.masks.empty()
                ? cv::Mat() : exclusionMask(box.size(), box, set.masks);
            cv::Scalar meanA, stdA, meanB, stdB;
            cv::meanStdDev(a, meanA, stdA, valid);
            cv::meanStdDev(b, meanB, stdB, valid);
            cv::Mat diffAbs, diffSigned;
            cv::absdiff(a, b, diffAbs);
            cv::subtract(a, b, diffSigned, cv::noArray(), CV_16S);  // 当前 - 参考
            const double meanAbsDiff = valid.empty() ? cv::mean(diffAbs)[0]
                                                     : cv::mean(diffAbs, valid)[0];
            cv::Mat diffBin;
            if (diffMode_ == "signed") {
                cv::Mat tooDark, tooBright;
                cv::compare(diffSigned, diffLow_, tooDark, cv::CMP_LT);
                cv::compare(diffSigned, diffHigh_, tooBright, cv::CMP_GT);
                cv::bitwise_or(tooDark, tooBright, diffBin);
            } else {
                cv::threshold(diffAbs, diffBin, diffThreshold_, 255, cv::THRESH_BINARY);
            }
            if (valid.empty() == false) cv::bitwise_and(diffBin, valid, diffBin);
            if (diffOpen_ > 1) diffBin = openMask(diffBin, diffOpen_);

            // 连通域过滤：去掉小于 minDiffArea 的孤立差异点，并统计差异区域数。
            cv::Mat diffLabels, diffStats, diffCentroids;
            const int diffCompCount = cv::connectedComponentsWithStats(
                diffBin, diffLabels, diffStats, diffCentroids, 8);
            cv::Mat filtered = cv::Mat::zeros(diffBin.size(), CV_8U);
            int diffRegions = 0;
            for (int k = 1; k < diffCompCount; ++k) {
                const int area = diffStats.at<int>(k, cv::CC_STAT_AREA);
                if (minDiffArea_ > 0 && area < minDiffArea_) continue;
                ++diffRegions;
                cv::Mat comp = diffLabels == k;
                filtered.setTo(255, comp);
            }
            diffBin = std::move(filtered);
            const int validArea = valid.empty()
                ? std::max(1, box.area()) : std::max(1, cv::countNonZero(valid));
            const int diffPixels = cv::countNonZero(diffBin);
            const double diffRatio = static_cast<double>(diffPixels) / validArea;
            int histSize[] = {256};
            float range[] = {0, 256};
            const float* ranges[] = {range};
            cv::Mat hA, hB;
            cv::calcHist(&a, 1, nullptr, valid, hA, 1, histSize, ranges);
            cv::calcHist(&b, 1, nullptr, valid, hB, 1, histSize, ranges);
            cv::normalize(hA, hA, 0, 1, cv::NORM_MINMAX);
            cv::normalize(hB, hB, 0, 1, cv::NORM_MINMAX);
            const double corr = cv::compareHist(hA, hB, cv::HISTCMP_CORREL);
            const double ssim = meanSSIM(a, b, valid);
            const double w = validArea;
            wsum += w;
            meanSum += meanA[0] * w;
            stdSum += stdA[0] * w;
            refMeanSum += meanB[0] * w;
            refStdSum += stdB[0] * w;
            diffSum += (meanA[0] - meanB[0]) * w;
            absDiffSum += meanAbsDiff * w;
            corrSum += corr * w;
            ssimSum += ssim * w;
            ratioSum += diffRatio * w;
            diffPixelsSum += diffPixels;
            diffRegionsSum += diffRegions;
            roiResults.push_back({{"index", static_cast<int>(i)},
                                  {"roiPx", {{"x", box.x}, {"y", box.y},
                                             {"w", box.width}, {"h", box.height}}},
                                  {"mean", meanA[0]}, {"refMean", meanB[0]},
                                  {"meanDiff", meanA[0] - meanB[0]},
                                  {"histCorr", corr}, {"ssim", ssim},
                                  {"diffPixels", diffPixels}, {"diffRegions", diffRegions},
                                  {"diffRatio", diffRatio}});
            if (draw_) {
                if (showDiff_ && diffPixels > 0) {
                    cv::Mat brightMask, darkMask;
                    if (diffMode_ == "signed") {
                        cv::compare(diffSigned, diffHigh_, brightMask, cv::CMP_GT);
                        cv::compare(diffSigned, diffLow_, darkMask, cv::CMP_LT);
                        cv::bitwise_and(brightMask, diffBin, brightMask);
                        cv::bitwise_and(darkMask, diffBin, darkMask);
                    } else {
                        brightMask = diffBin;
                    }
                    cv::Mat roiCanvas = canvas(box);
                    cv::Mat overlay = roiCanvas.clone();
                    if (!brightMask.empty())
                        overlay.setTo(cv::Scalar(0, 0, 255), brightMask);
                    if (!darkMask.empty())
                        overlay.setTo(cv::Scalar(255, 0, 0), darkMask);
                    cv::addWeighted(roiCanvas, 0.65, overlay, 0.35, 0.0, roiCanvas);

                    std::vector<std::vector<cv::Point>> diffContours;
                    cv::findContours(diffBin.clone(), diffContours, cv::RETR_EXTERNAL,
                                     cv::CHAIN_APPROX_SIMPLE);
                    for (const auto& dc : diffContours) {
                        std::vector<cv::Point> shifted;
                        shifted.reserve(dc.size());
                        for (const auto& p : dc)
                            shifted.emplace_back(p.x + box.x, p.y + box.y);
                        cv::polylines(canvas, shifted, true, cv::Scalar(0, 200, 255), 1,
                                      cv::LINE_AA);
                    }
                    if (drawDiffPoints_) {
                        std::vector<cv::Point> pts;
                        cv::findNonZero(diffBin, pts);
                        const int step = std::max(1, static_cast<int>(pts.size()) /
                                                        std::max(1, maxDiffPoints_));
                        for (size_t k = 0; k < pts.size(); k += static_cast<size_t>(step)) {
                            const cv::Point& p = pts[k];
                            const bool dark = diffMode_ == "signed" &&
                                              diffSigned.at<short>(p) < diffLow_;
                            cv::circle(canvas, cv::Point(p.x + box.x, p.y + box.y), 1,
                                       dark ? cv::Scalar(255, 80, 80)
                                            : cv::Scalar(40, 40, 255),
                                       -1, cv::LINE_AA);
                        }
                    }
                }
                drawRoiRect(canvas, box, "GRAY COMPARE " + std::to_string(i + 1));
                std::ostringstream txt;
                txt << "SSIM " << ssim << "  dMean " << (meanA[0] - meanB[0])
                    << "  diff " << diffPixels << "px/" << diffRegions << "r";
                drawTag(canvas, cv::Point(box.x, box.y + box.height + 14), txt.str());
            }
        }
        if (draw_) drawMaskRects(canvas, set.masks);
        const double ws = std::max(1.0, wsum);
        stats["mean"] = meanSum / ws;
        stats["std"] = stdSum / ws;
        stats["refMean"] = refMeanSum / ws;
        stats["refStd"] = refStdSum / ws;
        stats["meanDiff"] = diffSum / ws;
        stats["meanAbsDiff"] = absDiffSum / ws;
        stats["histCorr"] = corrSum / ws;
        stats["ssim"] = ssimSum / ws;
        stats["diffRatio"] = ratioSum / ws;
        stats["diffPixels"] = diffPixelsSum;
        stats["diffRegions"] = diffRegionsSum;
        stats["diffMode"] = diffMode_;
        stats["diffThreshold"] = diffThreshold_;
        stats["diffLow"] = diffLow_;
        stats["diffHigh"] = diffHigh_;
        stats["minDiffArea"] = minDiffArea_;
        stats["diffOpenSize"] = diffOpen_;
        stats["roiCount"] = static_cast<int>(boxes.size());
        stats["maskCount"] = static_cast<int>(set.masks.size());
        stats["rois"] = std::move(roiResults);
        stats["reference"] = refId_;
        double judgeVal = stats["ssim"].get<double>();
        if (judgeField_ == "diffRatio") judgeVal = stats["diffRatio"].get<double>();
        else if (judgeField_ == "meanAbsDiff") judgeVal = stats["meanAbsDiff"].get<double>();
        else if (judgeField_ == "histCorr") judgeVal = stats["histCorr"].get<double>();
        else if (judgeField_ == "meanDiff") judgeVal = stats["meanDiff"].get<double>();
        const bool ok = judgeValue(stats, judgeVal, judgeEnable_, judgeField_,
                                   judgeOp_, judgeLow_, judgeHigh_);
        stats["hit"] = judgeEnable_ ? ok : true;
        out = draw_ ? canvas : in;
    }
private:
    std::string refId_, roisRaw_, judgeField_ = "ssim", judgeOp_ = "ge";
    std::string diffMode_ = "abs";
    int roiX_ = 0, roiY_ = 0, roiW_ = 100, roiH_ = 100, diffThreshold_ = 10;
    int diffLow_ = -10, diffHigh_ = 10, minDiffArea_ = 0, diffOpen_ = 0;
    int maxDiffPoints_ = 1200;
    double judgeLow_ = 0.0, judgeHigh_ = 0.0;
    bool judgeEnable_ = false, draw_ = true;
    bool showDiff_ = true, drawDiffPoints_ = true;
};

// ==================== 颜色有无 ====================
class ColorPresenceOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"color_presence", "颜色有无", "检测",
                        {mkInt("roiX", "ROI X %", 0, 99, 0),
                         mkInt("roiY", "ROI Y %", 0, 99, 0),
                         mkInt("roiW", "ROI 宽 %", 1, 100, 100),
                         mkInt("roiH", "ROI 高 %", 1, 100, 100),
                         hiddenRoisParam(),
                         mkInt("hMin", "H 下限", 0, 180, 35, "int", "slider", true),
                         mkInt("hMax", "H 上限", 0, 180, 85, "int", "slider", true),
                         mkInt("sMin", "S 下限", 0, 255, 80),
                         mkInt("sMax", "S 上限", 0, 255, 255),
                         mkInt("vMin", "V 下限", 0, 255, 50),
                         mkInt("vMax", "V 上限", 0, 255, 255),
                         mkFloat("ratioMin", "最小颜色占比 %", 0.0, 100.0, 3.0, 0.1, true),
                         mkInt("openSize", "去噪核", 0, 31, 0, "int", "slider", false, true),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        roiX_ = pInt(p, "roiX", 0, 0, 99);
        roiY_ = pInt(p, "roiY", 0, 0, 99);
        roiW_ = pInt(p, "roiW", 100, 1, 100);
        roiH_ = pInt(p, "roiH", 100, 1, 100);
        roisRaw_ = pStr(p, "rois", "");
        hMin_ = pInt(p, "hMin", 35, 0, 180);
        hMax_ = pInt(p, "hMax", 85, 0, 180);
        sMin_ = pInt(p, "sMin", 80, 0, 255);
        sMax_ = pInt(p, "sMax", 255, 0, 255);
        vMin_ = pInt(p, "vMin", 50, 0, 255);
        vMax_ = pInt(p, "vMax", 255, 0, 255);
        ratioMin_ = pNum(p, "ratioMin", 3.0, 0.0, 100.0);
        open_ = oddInt(pInt(p, "openSize", 0, 0, 31), 0, 31);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        const RoiSet set = resolveRoiSet(in, roisRaw_, roiX_, roiY_, roiW_, roiH_);
        const std::vector<cv::Rect>& boxes = set.boxes;
        cv::Mat bgrFull = asBGR(in);
        cv::Mat canvas = draw_ ? bgrFull.clone() : cv::Mat();
        json roiResults = json::array();
        int totalArea = 0;
        double totalRoiArea = 0.0;
        bool allPresent = true;
        for (size_t i = 0; i < boxes.size(); ++i) {
            const cv::Rect& box = boxes[i];
            cv::Mat mask = openMask(hsvRangeMask(bgrFull(box), hMin_, hMax_, sMin_, sMax_, vMin_, vMax_), open_);
            excludeFromMask(mask, box, set.masks);
            const int area = cv::countNonZero(mask);
            const double roiArea = set.masks.empty()
                ? std::max(1, box.area())
                : std::max(1, cv::countNonZero(exclusionMask(box.size(), box, set.masks)));
            const double ratio = area / roiArea * 100.0;
            const bool present = ratio >= ratioMin_;
            totalArea += area;
            totalRoiArea += roiArea;
            allPresent = allPresent && present;
            roiResults.push_back({{"index", static_cast<int>(i)},
                                  {"roiPx", {{"x", box.x}, {"y", box.y},
                                             {"w", box.width}, {"h", box.height}}},
                                  {"present", present}, {"ratio", ratio}, {"areaPx", area}});
            if (draw_) {
                drawRoiRect(canvas, box, present ? "COLOR PRESENT" : "COLOR MISSING");
                std::ostringstream txt;
                txt << "ratio=" << ratio << "%  " << (present ? "PRESENT" : "ABSENT");
                drawTag(canvas, cv::Point(box.x, box.y + box.height + 14), txt.str());
            }
        }
        if (draw_) drawMaskRects(canvas, set.masks);
        const double ratio = totalArea / std::max(1.0, totalRoiArea) * 100.0;
        stats["present"] = allPresent;
        stats["hit"] = allPresent;
        stats["ok"] = allPresent;
        stats["judgeEnabled"] = true;
        stats["judgeValue"] = ratio;
        stats["judgeField"] = "ratio";
        stats["judgeOp"] = "ge";
        stats["judgeLow"] = ratioMin_;
        stats["judgeReason"] = "ratio " + judgeNum(ratio) + "% / 下限 " +
                               judgeNum(ratioMin_) + "%";
        stats["ratio"] = ratio;
        stats["areaPx"] = totalArea;
        stats["ratioMin"] = ratioMin_;
        stats["roiCount"] = static_cast<int>(boxes.size());
        stats["maskCount"] = static_cast<int>(set.masks.size());
        stats["rois"] = std::move(roiResults);
        stats["hsv"] = {{"hMin", hMin_}, {"hMax", hMax_}, {"sMin", sMin_},
                        {"sMax", sMax_}, {"vMin", vMin_}, {"vMax", vMax_}};
        out = draw_ ? canvas : in;
    }
private:
    std::string roisRaw_;
    int roiX_ = 0, roiY_ = 0, roiW_ = 100, roiH_ = 100;
    int hMin_ = 35, hMax_ = 85, sMin_ = 80, sMax_ = 255, vMin_ = 50, vMax_ = 255;
    int open_ = 0;
    double ratioMin_ = 3.0;
    bool draw_ = true;
};

// ==================== 宽度测量（卡尺） ====================
class WidthMeasureOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"width_measure", "宽度测量", "测量",
                        {mkFloat("x1Pct", "起点 X %", 0.0, 100.0, 20.0, 1.0, true),
                         mkFloat("y1Pct", "起点 Y %", 0.0, 100.0, 50.0, 1.0, true),
                         mkFloat("x2Pct", "终点 X %", 0.0, 100.0, 80.0, 1.0, true),
                         mkFloat("y2Pct", "终点 Y %", 0.0, 100.0, 50.0, 1.0, true),
                         mkInt("caliperWidth", "卡尺宽度 px", 1, 101, 5),
                         mkInt("filterSize", "滤波尺寸 px", 1, 31, 3),
                         mkEnum("polarity", "边缘极性",
                                {"any", "darkToLight", "lightToDark"}, "any", true),
                         mkEnum("pairMode", "边缘对选择",
                                {"first", "last", "widest", "narrowest",
                                 "strongest", "weakest", "nearest"}, "first", true),
                         mkFloat("idealWidthPx", "理想宽度 px", 0.0, 10000.0, 0.0, 0.1),
                         mkFloat("widthTolPx", "宽度允许偏差 px", 0.0, 10000.0, 0.0, 0.1),
                         mkFloat("minEdgeScore", "最小边缘分数", 0.0, 255.0, 0.0, 1.0),
                         mkInt("edgeThreshold", "边缘阈值", 1, 255, 20, "int", "slider", true),
                         mkBool("subpixel", "亚像素", true),
                         mkFloat("mmPerPixel", "像素尺寸 mm/px", 0.0, 1000.0, 0.0, 0.01),
                         judgeEnableParam(),
                         judgeFieldParam({"widthMM", "widthPx"}, "widthMM"),
                         judgeOpParam("between"),
                         judgeLowParam(),
                         judgeHighParam(),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        x1_ = pNum(p, "x1Pct", 20.0, 0.0, 100.0);
        y1_ = pNum(p, "y1Pct", 50.0, 0.0, 100.0);
        x2_ = pNum(p, "x2Pct", 80.0, 0.0, 100.0);
        y2_ = pNum(p, "y2Pct", 50.0, 0.0, 100.0);
        caliperWidth_ = pInt(p, "caliperWidth", 5, 1, 101);
        filterSize_ = oddInt(pInt(p, "filterSize", 3, 1, 31), 1, 31);
        polarity_ = pStr(p, "polarity", "any");
        pairMode_ = pStr(p, "pairMode", "first");
        idealWidthPx_ = pNum(p, "idealWidthPx", 0.0, 0.0, 10000.0);
        widthTolPx_ = pNum(p, "widthTolPx", 0.0, 0.0, 10000.0);
        minEdgeScore_ = pNum(p, "minEdgeScore", 0.0, 0.0, 255.0);
        edgeThreshold_ = pInt(p, "edgeThreshold", 20, 1, 255);
        subpixel_ = pBool(p, "subpixel", true);
        mmPerPixel_ = pNum(p, "mmPerPixel", 0.0, 0.0, 1000.0);
        judgeEnable_ = pBool(p, "judgeEnable", false);
        judgeField_ = pStr(p, "judgeField", "widthMM");
        judgeOp_ = pStr(p, "judgeOp", "between");
        judgeLow_ = pNum(p, "judgeLow", 0.0, -1e9, 1e9);
        judgeHigh_ = pNum(p, "judgeHigh", 0.0, -1e9, 1e9);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in);
        const cv::Point2f p1(static_cast<float>(in.cols * x1_ * 0.01),
                             static_cast<float>(in.rows * y1_ * 0.01));
        const cv::Point2f p2(static_cast<float>(in.cols * x2_ * 0.01),
                             static_cast<float>(in.rows * y2_ * 0.01));
        const CaliperScan scan = scanCaliper(gray, p1, p2, caliperWidth_, filterSize_,
                                             edgeThreshold_, subpixel_);
        if (scan.len < 4.0f) {
            out = in;
            stats["error"] = "卡尺线太短";
            return;
        }

        json edgeArr = json::array();
        for (const auto& e : scan.edges)
            edgeArr.push_back({{"pos", e.pos}, {"strength", e.strength},
                               {"polarity", e.sign > 0 ? "darkToLight" : "lightToDark"},
                               {"x", e.pt.x}, {"y", e.pt.y}});
        stats["edges"] = std::move(edgeArr);
        stats["filterSize"] = filterSize_;
        stats["pairMode"] = pairMode_;

        const int want = polarity_ == "darkToLight" ? 1 : (polarity_ == "lightToDark" ? -1 : 0);
        const auto candidates = caliperCandidates(scan, want, idealWidthPx_,
                                                  widthTolPx_, minEdgeScore_);
        json candArr = json::array();
        for (const auto& c : candidates) {
            if (candArr.size() >= 64) break;
            candArr.push_back({{"i1", c.i1}, {"i2", c.i2},
                               {"pos1", c.pos1}, {"pos2", c.pos2},
                               {"widthPx", c.widthPx},
                               {"centerX", c.center.x}, {"centerY", c.center.y},
                               {"score", c.score}});
        }
        stats["candidateCount"] = static_cast<int>(candidates.size());
        stats["candidates"] = std::move(candArr);

        const auto pairs = selectCaliperPairs(candidates, pairMode_, idealWidthPx_, 1);
        if (pairs.empty()) {
            stats["error"] = "未找到边缘对";
            stats["judgeEnabled"] = judgeEnable_;
            stats["judgeField"] = judgeField_;
            stats["judgeOp"] = judgeOp_;
            stats["judgeLow"] = judgeLow_;
            stats["judgeHigh"] = judgeHigh_;
            stats["judgeValue"] = 0.0;
            stats["judgeReason"] = "未找到边缘对";
            stats["ok"] = false;
            stats["hit"] = false;
            if (draw_) {
                cv::Mat canvas = asBGR(in);
                drawCaliperBand(canvas, scan);
                drawCaliperEdges(canvas, scan);
                drawTag(canvas, cv::Point(static_cast<int>(p1.x),
                                          static_cast<int>(p1.y) - 8),
                        "NO EDGE PAIR");
                out = canvas;
            } else {
                out = in;
            }
            return;
        }

        const CaliperCandidate& pair = pairs.front();
        const float widthPx = pair.widthPx;
        const cv::Point2f center = pair.center;
        const double angle = std::atan2(p2.y - p1.y, p2.x - p1.x) * 180.0 / CV_PI;

        stats["widthPx"] = widthPx;
        if (mmPerPixel_ > 0.0) {
            stats["mmPerPixel"] = mmPerPixel_;
            stats["widthMM"] = widthPx * mmPerPixel_;
        }
        const double judgeWidth = (judgeField_ == "widthMM" && mmPerPixel_ > 0.0)
                                      ? widthPx * mmPerPixel_ : widthPx;
        const bool ok = judgeValue(stats, judgeWidth, judgeEnable_, judgeField_,
                                   judgeOp_, judgeLow_, judgeHigh_);
        stats["hit"] = judgeEnable_ ? ok : true;
        stats["edge1"] = pair.pos1;
        stats["edge2"] = pair.pos2;
        stats["edgeScore"] = pair.score;
        stats["centerX"] = center.x;
        stats["centerY"] = center.y;
        stats["angle"] = angle;
        stats["polarity"] = polarity_;
        stats["selectedPair"] = 0;
        stats["pairs"] = json::array({{{"i1", pair.i1}, {"i2", pair.i2},
                                       {"pos1", pair.pos1}, {"pos2", pair.pos2},
                                       {"widthPx", pair.widthPx},
                                       {"widthMM", mmPerPixel_ > 0.0
                                                        ? pair.widthPx * mmPerPixel_ : 0.0},
                                       {"centerX", pair.center.x},
                                       {"centerY", pair.center.y},
                                       {"score", pair.score}}});

        if (!draw_) {
            out = in;
            return;
        }
        cv::Mat canvas = asBGR(in);
        drawCaliperBand(canvas, scan);
        drawCaliperEdges(canvas, scan);
        drawCaliperPair(canvas, scan, pair, false);
        std::ostringstream txt;
        txt.setf(std::ios::fixed);
        txt.precision(2);
        txt << widthPx << " px";
        if (mmPerPixel_ > 0.0) txt << " / " << (widthPx * mmPerPixel_) << " mm";
        drawTag(canvas, cv::Point(static_cast<int>(center.x),
                                  static_cast<int>(center.y) - 14), txt.str());
        out = canvas;
    }
private:
    double x1_ = 20.0, y1_ = 50.0, x2_ = 80.0, y2_ = 50.0;
    int caliperWidth_ = 5, filterSize_ = 3, edgeThreshold_ = 20;
    std::string polarity_ = "any", pairMode_ = "first";
    std::string judgeField_ = "widthMM", judgeOp_ = "between";
    double idealWidthPx_ = 0.0, widthTolPx_ = 0.0, minEdgeScore_ = 0.0;
    double mmPerPixel_ = 0.0, judgeLow_ = 0.0, judgeHigh_ = 0.0;
    bool subpixel_ = true, judgeEnable_ = false, draw_ = true;
};

// ==================== 读码识别（QR + 1D 条码） ====================
class CodeReadOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"code_read", "读码识别", "识别",
                        {mkInt("roiX", "ROI X %", 0, 99, 0),
                         mkInt("roiY", "ROI Y %", 0, 99, 0),
                         mkInt("roiW", "ROI 宽 %", 1, 100, 100),
                         mkInt("roiH", "ROI 高 %", 1, 100, 100),
                         mkBool("qr", "二维码 QR", true),
                         mkBool("barcode", "一维条码", true),
                         judgeEnableParam(),
                         mkInt("expectedCount", "期望码数（0=不限）", 0, 1000, 0),
                         mkStr("expectedText", "期望文本（空=不限）", ""),
                         mkEnum("textMatch", "文本比较", {"equals", "contains", "regex"}, "contains"),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        roiX_ = pInt(p, "roiX", 0, 0, 99);
        roiY_ = pInt(p, "roiY", 0, 0, 99);
        roiW_ = pInt(p, "roiW", 100, 1, 100);
        roiH_ = pInt(p, "roiH", 100, 1, 100);
        qr_ = pBool(p, "qr", true);
        barcode_ = pBool(p, "barcode", true);
        judgeEnable_ = pBool(p, "judgeEnable", false);
        expectedCount_ = pInt(p, "expectedCount", 0, 0, 1000);
        expectedText_ = pStr(p, "expectedText", "");
        textMatch_ = pStr(p, "textMatch", "contains");
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        const RoiRect roi = percentRoi(in, roiX_, roiY_, roiW_, roiH_);
        cv::Mat view = asBGR(in)(roi.box).clone();
        json codes = json::array();
        int qrCount = 0, barcodeCount = 0;
        cv::Mat canvas = draw_ ? asBGR(in) : cv::Mat();

        auto addCode = [&](const std::string& text, const std::string& type,
                           const std::vector<cv::Point2f>& pts) {
            if (text.empty()) return;
            json j;
            j["text"] = text;
            j["type"] = type;
            if (pts.size() >= 4) {
                json jp = json::array();
                cv::Point2f minP(1e9f, 1e9f), maxP(-1e9f, -1e9f);
                for (int k = 0; k < 4; ++k) {
                    const cv::Point2f p(pts[k].x + roi.box.x, pts[k].y + roi.box.y);
                    jp.push_back({p.x, p.y});
                    minP.x = std::min(minP.x, p.x); minP.y = std::min(minP.y, p.y);
                    maxP.x = std::max(maxP.x, p.x); maxP.y = std::max(maxP.y, p.y);
                }
                j["points"] = jp;
                j["bbox"] = {{"x", minP.x}, {"y", minP.y},
                             {"w", maxP.x - minP.x}, {"h", maxP.y - minP.y}};
                if (draw_) {
                    std::vector<cv::Point> ip;
                    for (const auto& p : pts)
                        ip.emplace_back(cvRound(p.x + roi.box.x), cvRound(p.y + roi.box.y));
                    if (ip.size() >= 4)
                        cv::polylines(canvas, ip, true, accentColor(), 2, cv::LINE_AA);
                    drawTag(canvas, cv::Point(static_cast<int>(minP.x),
                                              std::max(14, static_cast<int>(minP.y) - 4)),
                            type + ": " + text);
                }
            }
            codes.push_back(std::move(j));
        };

        if (qr_) {
            cv::QRCodeDetector det;
            std::vector<std::string> infos;
            cv::Mat pts;
            if (det.detectAndDecodeMulti(view, infos, pts) && !infos.empty()) {
                int nPts = 0;
                const cv::Point2f* pf = nullptr;
                if (!pts.empty() && pts.type() == CV_32FC2) {
                    nPts = static_cast<int>(pts.total());
                    pf = pts.ptr<cv::Point2f>();
                } else if (!pts.empty() && pts.type() == CV_32F) {
                    nPts = static_cast<int>(pts.total() / 2);
                    pf = reinterpret_cast<const cv::Point2f*>(pts.ptr<float>());
                }
                for (int i = 0; i < static_cast<int>(infos.size()); ++i) {
                    if (infos[i].empty()) continue;
                    std::vector<cv::Point2f> box;
                    if (pf && nPts >= (i + 1) * 4)
                        for (int k = 0; k < 4; ++k) box.push_back(pf[i * 4 + k]);
                    addCode(infos[i], "QR", box);
                    ++qrCount;
                }
            }
        }
        if (barcode_) {
            cv::barcode::BarcodeDetector det;
            std::vector<std::string> infos, types;
            cv::Mat pts;
            try {
                if (det.detectAndDecodeWithType(view, infos, types, pts) && !infos.empty()) {
                    int nPts = 0;
                    const cv::Point2f* pf = nullptr;
                    if (!pts.empty() && pts.type() == CV_32FC2) {
                        nPts = static_cast<int>(pts.total());
                        pf = pts.ptr<cv::Point2f>();
                    } else if (!pts.empty() && pts.type() == CV_32F) {
                        nPts = static_cast<int>(pts.total() / 2);
                        pf = reinterpret_cast<const cv::Point2f*>(pts.ptr<float>());
                    }
                    for (int i = 0; i < static_cast<int>(infos.size()); ++i) {
                        if (i >= static_cast<int>(types.size())) break;
                        if (infos[i].empty()) continue;
                        std::vector<cv::Point2f> box;
                        if (pf && nPts >= (i + 1) * 4)
                            for (int k = 0; k < 4; ++k) box.push_back(pf[i * 4 + k]);
                        addCode(infos[i], types[i], box);
                        ++barcodeCount;
                    }
                }
            } catch (const cv::Exception&) {
                // 某些码型/图像 OpenCV 会抛异常；按未识别处理
            }
        }

        if (draw_) {
            drawRoiRect(canvas, roi.box, "CODE");
            if (codes.empty())
                drawTag(canvas, cv::Point(roi.box.x, roi.box.y + 18), "NO CODE");
        }
        bool textMatch = expectedText_.empty();
        std::string matchedText;
        for (const auto& c : codes) {
            const std::string t = c.value("text", "");
            if (matchExpectedText(t, expectedText_, textMatch_)) {
                textMatch = true;
                matchedText = t;
                if (!expectedText_.empty()) break;
            }
        }
        const bool countOk = expectedCount_ > 0
                                 ? static_cast<int>(codes.size()) >= expectedCount_
                                 : !codes.empty();
        const bool ok = judgeEnable_ ? (countOk && textMatch) : !codes.empty();
        std::string reason = "读取 " + std::to_string(codes.size()) + " 个";
        if (expectedCount_ > 0) reason += "，期望 ≥ " + std::to_string(expectedCount_);
        if (!expectedText_.empty()) {
            reason += std::string("，文本") + (textMatch ? "匹配" : "不匹配");
            if (!matchedText.empty()) reason += " " + matchedText;
        }
        stats["ok"] = ok;
        stats["judgeEnabled"] = judgeEnable_;
        stats["judgeValue"] = static_cast<int>(codes.size());
        stats["judgeField"] = "count";
        stats["judgeReason"] = reason;
        if (expectedCount_ > 0) stats["expectedCount"] = expectedCount_;
        if (!expectedText_.empty()) stats["expectedText"] = expectedText_;
        out = draw_ ? canvas : in;
        stats["count"] = static_cast<int>(codes.size());
        stats["hit"] = judgeEnable_ ? ok : !codes.empty();
        stats["qr"] = qrCount;
        stats["barcode"] = barcodeCount;
        stats["roiPx"] = {{"x", roi.box.x}, {"y", roi.box.y},
                          {"w", roi.box.width}, {"h", roi.box.height}};
        if (!codes.empty()) stats["codes"] = std::move(codes);
    }
private:
    int roiX_ = 0, roiY_ = 0, roiW_ = 100, roiH_ = 100;
    int expectedCount_ = 0;
    std::string expectedText_, textMatch_ = "contains";
    bool qr_ = true, barcode_ = true, judgeEnable_ = false, draw_ = true;
};

// ==================== 字符识别（固定 Hershey 字库模板 OCR） ====================
class OcrOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"ocr", "字符识别", "识别",
                        {mkInt("roiX", "ROI X %", 0, 99, 0),
                         mkInt("roiY", "ROI Y %", 0, 99, 0),
                         mkInt("roiW", "ROI 宽 %", 1, 100, 100),
                         mkInt("roiH", "ROI 高 %", 1, 100, 100),
                         mkEnum("polarity", "字符极性",
                                {"darkOnLight", "lightOnDark"}, "darkOnLight", true),
                         mkInt("threshold", "二值阈值（0=Otsu）", 0, 255, 0, "int", "slider"),
                         mkFloat("minConfidence", "最小置信度", 0.0, 1.0, 0.45, 0.01, true),
                         mkInt("minArea", "最小字符面积", 1, 100000, 10),
                         judgeEnableParam(),
                         mkStr("expectedText", "期望文本（空=不限）", ""),
                         mkEnum("textMatch", "文本比较", {"equals", "contains", "regex"}, "equals"),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        roiX_ = pInt(p, "roiX", 0, 0, 99);
        roiY_ = pInt(p, "roiY", 0, 0, 99);
        roiW_ = pInt(p, "roiW", 100, 1, 100);
        roiH_ = pInt(p, "roiH", 100, 1, 100);
        polarity_ = pStr(p, "polarity", "darkOnLight");
        threshold_ = pInt(p, "threshold", 0, 0, 255);
        minConfidence_ = pNum(p, "minConfidence", 0.45, 0.0, 1.0);
        minArea_ = pInt(p, "minArea", 10, 1, 100000);
        judgeEnable_ = pBool(p, "judgeEnable", false);
        expectedText_ = pStr(p, "expectedText", "");
        textMatch_ = pStr(p, "textMatch", "equals");
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        if (templates_.empty()) buildTemplates();
        const RoiRect roi = percentRoi(in, roiX_, roiY_, roiW_, roiH_);
        cv::Mat gray = asGray(in)(roi.box).clone();
        cv::Mat bin;
        const int type = polarity_ == "lightOnDark" ? cv::THRESH_BINARY : cv::THRESH_BINARY_INV;
        if (threshold_ > 0) cv::threshold(gray, bin, threshold_, 255, type);
        else cv::threshold(gray, bin, 0, 255, type | cv::THRESH_OTSU);

        cv::Mat labels, compStats, centroids;
        const int n = cv::connectedComponentsWithStats(bin, labels, compStats, centroids, 8, CV_32S);
        struct CharBox { char ch; double conf; cv::Rect box; };
        std::vector<CharBox> chars;
        const int minH = std::max(4, roi.box.height / 12);
        for (int i = 1; i < n; ++i) {
            const int area = compStats.at<int>(i, cv::CC_STAT_AREA);
            const cv::Rect box(compStats.at<int>(i, cv::CC_STAT_LEFT),
                               compStats.at<int>(i, cv::CC_STAT_TOP),
                               compStats.at<int>(i, cv::CC_STAT_WIDTH),
                               compStats.at<int>(i, cv::CC_STAT_HEIGHT));
            if (area < minArea_ || box.height < minH || box.width < 2) continue;
            cv::Mat glyph = bin(box).clone();
            glyph = normalizeGlyph(glyph);
            char best = '?';
            double bestScore = 0.0;
            for (const auto& kv : templates_) {
                const double s = jaccard(glyph, kv.second);
                if (s > bestScore) { bestScore = s; best = kv.first; }
            }
            if (bestScore < minConfidence_) best = '?';
            chars.push_back({best, bestScore, box});
        }
        std::sort(chars.begin(), chars.end(),
                  [](const CharBox& a, const CharBox& b) { return a.box.x < b.box.x; });

        std::string text;
        json items = json::array();
        double confSum = 0.0;
        for (const auto& c : chars) {
            text.push_back(c.ch);
            confSum += c.conf;
            items.push_back({{"char", std::string(1, c.ch)}, {"confidence", c.conf},
                             {"x", c.box.x + roi.box.x}, {"y", c.box.y + roi.box.y},
                             {"w", c.box.width}, {"h", c.box.height}});
        }
        stats["text"] = text;
        stats["count"] = static_cast<int>(chars.size());
        stats["confidence"] = chars.empty() ? 0.0 : confSum / chars.size();
        const bool textOk = !text.empty() &&
                            matchExpectedText(text, expectedText_, textMatch_);
        const bool confOk = stats["confidence"].get<double>() >= minConfidence_;
        const bool ok = judgeEnable_ ? (textOk && confOk) : !text.empty();
        stats["ok"] = ok;
        stats["judgeEnabled"] = judgeEnable_;
        stats["judgeValue"] = stats["confidence"];
        stats["judgeField"] = "confidence";
        stats["judgeReason"] = std::string("文本") + (textOk ? "匹配" : "不匹配") +
                               "，置信度 " + judgeNum(stats["confidence"].get<double>()) +
                               " / " + judgeNum(minConfidence_);
        if (!expectedText_.empty()) stats["expectedText"] = expectedText_;
        stats["hit"] = judgeEnable_ ? ok : !text.empty();
        stats["roiPx"] = {{"x", roi.box.x}, {"y", roi.box.y},
                          {"w", roi.box.width}, {"h", roi.box.height}};
        if (!items.empty()) stats["chars"] = std::move(items);

        if (!draw_) {
            out = in;
            return;
        }
        cv::Mat canvas = asBGR(in);
        drawRoiRect(canvas, roi.box, "OCR");
        for (const auto& c : chars) {
            cv::Rect r(c.box.x + roi.box.x, c.box.y + roi.box.y, c.box.width, c.box.height);
            cv::rectangle(canvas, r, accentColor(), 1, cv::LINE_AA);
        }
        drawTag(canvas, cv::Point(roi.box.x, roi.box.y + roi.box.height + 16),
                text.empty() ? "NO TEXT" : text);
        out = canvas;
    }
private:
    static cv::Mat normalizeGlyph(const cv::Mat& glyph) {
        cv::Mat out;
        cv::resize(glyph, out, cv::Size(32, 32), 0, 0, cv::INTER_AREA);
        cv::threshold(out, out, 127, 255, cv::THRESH_BINARY);
        return out;
    }
    static double jaccard(const cv::Mat& a, const cv::Mat& b) {
        cv::Mat inter, uni;
        cv::bitwise_and(a, b, inter);
        cv::bitwise_or(a, b, uni);
        const int u = cv::countNonZero(uni);
        return u > 0 ? static_cast<double>(cv::countNonZero(inter)) / u : 0.0;
    }
    void buildTemplates() {
        const std::string chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
        for (char c : chars) {
            cv::Mat img(64, 64, CV_8U, cv::Scalar(255));
            cv::putText(img, std::string(1, c), cv::Point(6, 54),
                        cv::FONT_HERSHEY_SIMPLEX, 1.8, cv::Scalar(0), 4, cv::LINE_AA);
            cv::Mat bin;
            cv::threshold(img, bin, 127, 255, cv::THRESH_BINARY_INV);
            const cv::Rect box = cv::boundingRect(bin);
            if (box.width < 2 || box.height < 2) continue;
            templates_[c] = normalizeGlyph(bin(box).clone());
        }
    }

    int roiX_ = 0, roiY_ = 0, roiW_ = 100, roiH_ = 100, threshold_ = 0, minArea_ = 10;
    std::string polarity_ = "darkOnLight", expectedText_, textMatch_ = "equals";
    double minConfidence_ = 0.45;
    bool judgeEnable_ = false, draw_ = true;
    std::map<char, cv::Mat> templates_;
};

inline void registerVisionOps(Registry& r) {
    r.add("gray_area",      [] { return std::make_unique<GrayAreaOp>(); });
    r.add("color_area",     [] { return std::make_unique<ColorAreaOp>(); });
    r.add("gray_compare",   [] { return std::make_unique<GrayCompareOp>(); });
    r.add("color_presence", [] { return std::make_unique<ColorPresenceOp>(); });
    r.add("width_measure",  [] { return std::make_unique<WidthMeasureOp>(); });
    r.add("code_read",      [] { return std::make_unique<CodeReadOp>(); });
    r.add("ocr",            [] { return std::make_unique<OcrOp>(); });
}

} // namespace ops
