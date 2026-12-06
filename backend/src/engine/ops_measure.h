#pragma once
// 测量工具扩展：间距/节距检测。
//
// 与 VisionMaster 的“间距检测”对应：
//   一根卡尺跨过整排目标 → 多个边缘对 → 宽度/间隙/节距 → 数量与尺寸判定。
//
// 宽度测量仍由 ops_vision.h 的 width_measure 负责；这里不重复实现单宽度。

#include "ops_vision.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

namespace ops {

class SpacingMeasureOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"spacing_measure", "间距/节距", "测量",
                        {mkFloat("x1Pct", "起点 X %", 0.0, 100.0, 5.0, 1.0, true),
                         mkFloat("y1Pct", "起点 Y %", 0.0, 100.0, 50.0, 1.0, true),
                         mkFloat("x2Pct", "终点 X %", 0.0, 100.0, 95.0, 1.0, true),
                         mkFloat("y2Pct", "终点 Y %", 0.0, 100.0, 50.0, 1.0, true),
                         mkInt("caliperWidth", "卡尺宽度 px", 1, 101, 5),
                         mkInt("filterSize", "滤波尺寸 px", 1, 31, 3),
                         mkEnum("polarity", "起始边缘极性",
                                {"any", "darkToLight", "lightToDark"}, "any", true),
                         mkEnum("pairMode", "边缘对选择",
                                {"all", "first", "last", "widest", "narrowest",
                                 "strongest", "weakest", "nearest", "farthest"},
                                "all", true),
                         mkFloat("idealWidthPx", "理想宽度 px", 0.0, 10000.0, 0.0, 0.1),
                         mkFloat("widthTolPx", "宽度允许偏差 px", 0.0, 10000.0, 0.0, 0.1),
                         mkFloat("minEdgeScore", "最小边缘分数", 0.0, 255.0, 0.0, 1.0),
                         mkInt("maxResults", "最大边缘对数量", 1, 256, 16),
                         mkInt("expectedCount", "期望数量（0=不检查）", 0, 256, 0),
                         mkInt("edgeThreshold", "边缘阈值", 1, 255, 20, "int", "slider", true),
                         mkBool("subpixel", "亚像素", true),
                         mkFloat("mmPerPixel", "像素尺寸 mm/px", 0.0, 1000.0, 0.0, 0.01),
                         judgeEnableParam(),
                         judgeFieldParam({"count", "pitchMeanMM", "pitchMinMM",
                                          "pitchMaxMM", "pitchRangeMM",
                                          "widthMeanMM", "widthMeanPx",
                                          "gapMeanMM"}, "pitchMeanMM"),
                         judgeOpParam("between"),
                         judgeLowParam(),
                         judgeHighParam(),
                         mkBool("draw", "绘制", true)}};
        return i;
    }

    void setParams(const json& p) override {
        x1_ = pNum(p, "x1Pct", 5.0, 0.0, 100.0);
        y1_ = pNum(p, "y1Pct", 50.0, 0.0, 100.0);
        x2_ = pNum(p, "x2Pct", 95.0, 0.0, 100.0);
        y2_ = pNum(p, "y2Pct", 50.0, 0.0, 100.0);
        caliperWidth_ = pInt(p, "caliperWidth", 5, 1, 101);
        filterSize_ = oddInt(pInt(p, "filterSize", 3, 1, 31), 1, 31);
        polarity_ = pStr(p, "polarity", "any");
        pairMode_ = pStr(p, "pairMode", "all");
        idealWidthPx_ = pNum(p, "idealWidthPx", 0.0, 0.0, 10000.0);
        widthTolPx_ = pNum(p, "widthTolPx", 0.0, 0.0, 10000.0);
        minEdgeScore_ = pNum(p, "minEdgeScore", 0.0, 0.0, 255.0);
        maxResults_ = pInt(p, "maxResults", 16, 1, 256);
        expectedCount_ = pInt(p, "expectedCount", 0, 0, 256);
        edgeThreshold_ = pInt(p, "edgeThreshold", 20, 1, 255);
        subpixel_ = pBool(p, "subpixel", true);
        mmPerPixel_ = pNum(p, "mmPerPixel", 0.0, 0.0, 1000.0);
        judgeEnable_ = pBool(p, "judgeEnable", false);
        judgeField_ = pStr(p, "judgeField", "pitchMeanMM");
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
            stats["count"] = 0;
            stats["ok"] = false;
            stats["hit"] = false;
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
        stats["polarity"] = polarity_;
        stats["angle"] = std::atan2(p2.y - p1.y, p2.x - p1.x) * 180.0 / CV_PI;

        const int want = polarity_ == "darkToLight" ? 1 : (polarity_ == "lightToDark" ? -1 : 0);
        const auto candidates = caliperCandidates(scan, want, idealWidthPx_,
                                                  widthTolPx_, minEdgeScore_);
        json candArr = json::array();
        for (const auto& c : candidates) {
            if (candArr.size() >= 128) break;
            candArr.push_back({{"i1", c.i1}, {"i2", c.i2},
                               {"pos1", c.pos1}, {"pos2", c.pos2},
                               {"widthPx", c.widthPx},
                               {"centerX", c.center.x}, {"centerY", c.center.y},
                               {"score", c.score}});
        }
        stats["candidateCount"] = static_cast<int>(candidates.size());
        stats["candidates"] = std::move(candArr);

        const auto pairs = selectCaliperPairs(candidates, pairMode_, idealWidthPx_, maxResults_);
        if (pairs.empty()) {
            stats["count"] = 0;
            stats["widthsPx"] = json::array();
            stats["gapsPx"] = json::array();
            stats["pitchesPx"] = json::array();
            stats["pairs"] = json::array();
            stats["items"] = json::array();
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

        const int count = static_cast<int>(pairs.size());
        std::vector<double> widthsPx, gapsPx, pitchesPx;
        widthsPx.reserve(static_cast<size_t>(count));
        gapsPx.reserve(static_cast<size_t>(std::max(0, count - 1)));
        pitchesPx.reserve(static_cast<size_t>(std::max(0, count - 1)));

        json pairArr = json::array();
        for (int i = 0; i < count; ++i) {
            const CaliperCandidate& c = pairs[static_cast<size_t>(i)];
            const double widthPx = c.widthPx;
            const double centerPos = c.centerPos;
            double gapPx = 0.0;
            double pitchPx = 0.0;
            bool hasPrev = false;
            if (i > 0) {
                const CaliperCandidate& prev = pairs[static_cast<size_t>(i - 1)];
                gapPx = std::max(0.0, static_cast<double>(c.pos1 - prev.pos2));
                pitchPx = std::max(0.0, static_cast<double>(centerPos - prev.centerPos));
                hasPrev = true;
                gapsPx.push_back(gapPx);
                pitchesPx.push_back(pitchPx);
            }
            widthsPx.push_back(widthPx);
            json item = {
                {"index", i},
                {"i1", c.i1},
                {"i2", c.i2},
                {"pos1", c.pos1},
                {"pos2", c.pos2},
                {"widthPx", widthPx},
                {"centerPx", centerPos},
                {"centerX", c.center.x},
                {"centerY", c.center.y},
                {"score", c.score},
                {"hasPrev", hasPrev},
                {"gapToPrevPx", gapPx},
                {"pitchToPrevPx", pitchPx}
            };
            if (mmPerPixel_ > 0.0) {
                item["widthMM"] = widthPx * mmPerPixel_;
                item["gapToPrevMM"] = gapPx * mmPerPixel_;
                item["pitchToPrevMM"] = pitchPx * mmPerPixel_;
            }
            pairArr.push_back(std::move(item));
        }

        auto mean = [](const std::vector<double>& v) {
            if (v.empty()) return 0.0;
            return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
        };
        auto minOf = [](const std::vector<double>& v) {
            return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end());
        };
        auto maxOf = [](const std::vector<double>& v) {
            return v.empty() ? 0.0 : *std::max_element(v.begin(), v.end());
        };
        auto stdOf = [&mean](const std::vector<double>& v) {
            if (v.empty()) return 0.0;
            const double m = mean(v);
            double s = 0.0;
            for (double x : v) s += (x - m) * (x - m);
            return std::sqrt(s / static_cast<double>(v.size()));
        };

        const double widthMean = mean(widthsPx);
        const double widthMin = minOf(widthsPx);
        const double widthMax = maxOf(widthsPx);
        const double gapMean = mean(gapsPx);
        const double pitchMean = mean(pitchesPx);
        const double pitchMin = minOf(pitchesPx);
        const double pitchMax = maxOf(pitchesPx);
        const double pitchRange = pitchMax - pitchMin;
        const double pitchStd = stdOf(pitchesPx);
        const double spanPx = static_cast<double>(pairs.back().pos2 - pairs.front().pos1);

        stats["count"] = count;
        stats["pairs"] = pairArr;
        stats["items"] = pairArr;
        stats["widthsPx"] = widthsPx;
        stats["gapsPx"] = gapsPx;
        stats["pitchesPx"] = pitchesPx;
        stats["widthMeanPx"] = widthMean;
        stats["widthMinPx"] = widthMin;
        stats["widthMaxPx"] = widthMax;
        stats["gapMeanPx"] = gapMean;
        stats["spanPx"] = spanPx;
        if (!pitchesPx.empty()) {
            stats["pitchMeanPx"] = pitchMean;
            stats["pitchMinPx"] = pitchMin;
            stats["pitchMaxPx"] = pitchMax;
            stats["pitchRangePx"] = pitchRange;
            stats["pitchStdPx"] = pitchStd;
        }
        if (mmPerPixel_ > 0.0) {
            stats["mmPerPixel"] = mmPerPixel_;
            stats["widthsMM"] = json::array();
            stats["gapsMM"] = json::array();
            stats["pitchesMM"] = json::array();
            for (double v : widthsPx) stats["widthsMM"].push_back(v * mmPerPixel_);
            for (double v : gapsPx) stats["gapsMM"].push_back(v * mmPerPixel_);
            for (double v : pitchesPx) stats["pitchesMM"].push_back(v * mmPerPixel_);
            stats["widthMeanMM"] = widthMean * mmPerPixel_;
            stats["widthMinMM"] = widthMin * mmPerPixel_;
            stats["widthMaxMM"] = widthMax * mmPerPixel_;
            stats["gapMeanMM"] = gapMean * mmPerPixel_;
            stats["spanMM"] = spanPx * mmPerPixel_;
            if (!pitchesPx.empty()) {
                stats["pitchMeanMM"] = pitchMean * mmPerPixel_;
                stats["pitchMinMM"] = pitchMin * mmPerPixel_;
                stats["pitchMaxMM"] = pitchMax * mmPerPixel_;
                stats["pitchRangeMM"] = pitchRange * mmPerPixel_;
                stats["pitchStdMM"] = pitchStd * mmPerPixel_;
            }
            // 每个边缘对补上 mm 字段，便于前端直接展示
            for (auto& item : stats["pairs"]) {
                if (item.contains("widthPx")) item["widthMM"] = item["widthPx"].get<double>() * mmPerPixel_;
                if (item.contains("gapToPrevPx"))
                    item["gapToPrevMM"] = item["gapToPrevPx"].get<double>() * mmPerPixel_;
                if (item.contains("pitchToPrevPx"))
                    item["pitchToPrevMM"] = item["pitchToPrevPx"].get<double>() * mmPerPixel_;
            }
            stats["items"] = stats["pairs"];
        }

        // 判定字段：优先使用请求的字段；没有 mm 标定时自动回退到 px。
        std::string field = judgeField_;
        std::string effective = field;
        double value = 0.0;
        bool hasValue = true;
        if (field == "count") {
            value = count;
        } else if (field == "widthMeanPx") {
            value = widthMean;
        } else {
            double pxValue = 0.0;
            bool pitchField = false;
            if (field == "pitchMeanMM") { pxValue = pitchMean; pitchField = true; }
            else if (field == "pitchMinMM") { pxValue = pitchMin; pitchField = true; }
            else if (field == "pitchMaxMM") { pxValue = pitchMax; pitchField = true; }
            else if (field == "pitchRangeMM") { pxValue = pitchRange; pitchField = true; }
            else if (field == "widthMeanMM") { pxValue = widthMean; }
            else if (field == "gapMeanMM") { pxValue = gapMean; }
            else { pxValue = pitchMean; pitchField = true; }
            if (pitchField && pitchesPx.empty()) {
                hasValue = false;
                effective = field;
                value = 0.0;
            } else if (mmPerPixel_ > 0.0) {
                value = pxValue * mmPerPixel_;
            } else {
                value = pxValue;
                if (field.size() >= 2 && field.substr(field.size() - 2) == "MM")
                    effective = field.substr(0, field.size() - 2) + "Px";
            }
        }
        stats["judgeFieldRequested"] = field;
        if (!hasValue) {
            stats["judgeEnabled"] = judgeEnable_;
            stats["judgeField"] = effective;
            stats["judgeOp"] = judgeOp_;
            stats["judgeLow"] = judgeLow_;
            stats["judgeHigh"] = judgeHigh_;
            stats["judgeValue"] = 0.0;
            stats["judgeReason"] = "节距需要至少 2 个边缘对";
            // 未启用判定时，单个边缘对本身是有效测量；只有启用节距判定才 NG。
            stats["ok"] = !judgeEnable_;
        } else {
            judgeValue(stats, value, judgeEnable_, effective, judgeOp_, judgeLow_, judgeHigh_);
        }

        bool judgeOk = stats.value("ok", false);
        const bool countOk = expectedCount_ <= 0 || count == expectedCount_;
        const bool finalOk = judgeOk && countOk;
        stats["expectedCount"] = expectedCount_;
        stats["countOk"] = countOk;
        stats["ok"] = finalOk;
        stats["hit"] = finalOk;
        if (!countOk) {
            const std::string oldReason = stats.value("judgeReason", std::string());
            stats["judgeReason"] = "数量 " + std::to_string(count) + "/" +
                                   std::to_string(expectedCount_) +
                                   (oldReason.empty() ? "" : "；" + oldReason);
        }

        if (!draw_) {
            out = in;
            return;
        }
        cv::Mat canvas = asBGR(in);
        drawCaliperBand(canvas, scan);
        drawCaliperEdges(canvas, scan);
        for (const auto& c : pairs) drawCaliperPair(canvas, scan, c, false);
        for (int i = 1; i < count; ++i)
            drawPitchArrow(canvas, scan, pairs[static_cast<size_t>(i - 1)],
                           pairs[static_cast<size_t>(i)], false);
        std::ostringstream txt;
        txt.setf(std::ios::fixed);
        txt.precision(2);
        txt << "N=" << count;
        if (!pitchesPx.empty()) {
            if (mmPerPixel_ > 0.0) {
                txt << " W=" << (widthMean * mmPerPixel_) << "mm"
                    << " P=" << (pitchMean * mmPerPixel_) << "mm"
                    << " R=" << (pitchRange * mmPerPixel_) << "mm";
            } else {
                txt << " W=" << widthMean << "px P=" << pitchMean << "px R=" << pitchRange << "px";
            }
        }
        const cv::Point2f tagPos = scan.p1 + scan.normal * 18.0f;
        drawTag(canvas, cv::Point(static_cast<int>(tagPos.x), static_cast<int>(tagPos.y)),
                txt.str(), finalOk ? cv::Scalar(0, 230, 120) : cv::Scalar(80, 80, 255), 0.48);
        out = canvas;
    }

private:
    double x1_ = 5.0, y1_ = 50.0, x2_ = 95.0, y2_ = 50.0;
    int caliperWidth_ = 5, filterSize_ = 3, edgeThreshold_ = 20;
    int maxResults_ = 16, expectedCount_ = 0;
    std::string polarity_ = "any", pairMode_ = "all";
    std::string judgeField_ = "pitchMeanMM", judgeOp_ = "between";
    double idealWidthPx_ = 0.0, widthTolPx_ = 0.0, minEdgeScore_ = 0.0;
    double mmPerPixel_ = 0.0, judgeLow_ = 0.0, judgeHigh_ = 0.0;
    bool subpixel_ = true, judgeEnable_ = false, draw_ = true;
};

// ==================== 几何测量公共助手 ====================

struct MeasureLine {
    cv::Point2f p1;
    cv::Point2f p2;
    double angle = 0.0;    // 归一化到 [0,180)
    double length = 0.0;
};

inline double normalizeLineAngle(double angle) {
    angle = std::fmod(angle, 180.0);
    if (angle < 0.0) angle += 180.0;
    return angle;
}

inline MeasureLine makeMeasureLine(const cv::Point2f& p1, const cv::Point2f& p2) {
    MeasureLine l;
    l.p1 = p1;
    l.p2 = p2;
    l.length = std::hypot(p2.x - p1.x, p2.y - p1.y);
    l.angle = normalizeLineAngle(std::atan2(p2.y - p1.y, p2.x - p1.x) * 180.0 / CV_PI);
    return l;
}

inline double lineAngleDiffDeg(const MeasureLine& a, const MeasureLine& b) {
    double d = std::abs(a.angle - b.angle);
    if (d > 90.0) d = 180.0 - d;
    return d;
}

inline double pointLineDistance(const cv::Point2f& p, const cv::Point2f& a,
                                const cv::Point2f& b) {
    const cv::Point2f d = b - a;
    const double len = std::hypot(d.x, d.y);
    if (len < 1e-6) return std::hypot(p.x - a.x, p.y - a.y);
    return std::abs((p.x - a.x) * d.y - (p.y - a.y) * d.x) / len;
}

inline double pointSegmentDistance(const cv::Point2f& p, const cv::Point2f& a,
                                   const cv::Point2f& b) {
    const cv::Point2f d = b - a;
    const double len2 = d.dot(d);
    if (len2 < 1e-9) return std::hypot(p.x - a.x, p.y - a.y);
    const double t = std::clamp((p - a).dot(d) / len2, 0.0, 1.0);
    const cv::Point2f q = a + d * static_cast<float>(t);
    return std::hypot(p.x - q.x, p.y - q.y);
}

inline double cross2(const cv::Point2f& a, const cv::Point2f& b) {
    return static_cast<double>(a.x) * b.y - static_cast<double>(a.y) * b.x;
}

inline bool segmentsIntersect(const cv::Point2f& a, const cv::Point2f& b,
                              const cv::Point2f& c, const cv::Point2f& d) {
    const double d1 = cross2(b - a, c - a);
    const double d2 = cross2(b - a, d - a);
    const double d3 = cross2(d - c, a - c);
    const double d4 = cross2(d - c, b - c);
    return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) &&
           ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
}

inline double segmentDistance(const MeasureLine& a, const MeasureLine& b) {
    if (segmentsIntersect(a.p1, a.p2, b.p1, b.p2)) return 0.0;
    return std::min({pointSegmentDistance(a.p1, b.p1, b.p2),
                     pointSegmentDistance(a.p2, b.p1, b.p2),
                     pointSegmentDistance(b.p1, a.p1, a.p2),
                     pointSegmentDistance(b.p2, a.p1, a.p2)});
}

inline double lineMeanDistance(const MeasureLine& a, const MeasureLine& b) {
    return (pointLineDistance(a.p1, b.p1, b.p2) +
            pointLineDistance(a.p2, b.p1, b.p2) +
            pointLineDistance(b.p1, a.p1, a.p2) +
            pointLineDistance(b.p2, a.p1, a.p2)) * 0.25;
}

inline bool lineIntersection(const MeasureLine& a, const MeasureLine& b,
                             cv::Point2f& out) {
    const cv::Point2f da = a.p2 - a.p1;
    const cv::Point2f db = b.p2 - b.p1;
    const double den = cross2(da, db);
    if (std::abs(den) < 1e-6) return false;
    const cv::Point2f delta = b.p1 - a.p1;
    const double t = cross2(delta, db) / den;
    out = a.p1 + da * static_cast<float>(t);
    return true;
}

inline json measureLineJson(const MeasureLine& l) {
    return {{"x1", l.p1.x}, {"y1", l.p1.y},
            {"x2", l.p2.x}, {"y2", l.p2.y},
            {"angle", l.angle}, {"length", l.length}};
}

// 从结果总线读取上游直线。index < 0 表示取最长直线。
inline bool readLineFromCtx(const json& ctx, const std::string& source, int index,
                            MeasureLine& out, std::string& err) {
    if (source.empty()) {
        err = "未选择直线来源节点";
        return false;
    }
    if (!ctx.is_object() || !ctx.contains("results") || !ctx["results"].is_object() ||
        !ctx["results"].contains(source)) {
        err = "直线来源未执行或不在上游: " + source;
        return false;
    }
    const json& res = ctx["results"][source];
    if (!res.contains("lines") || !res["lines"].is_array() || res["lines"].empty()) {
        err = "节点 " + source + " 没有直线结果";
        return false;
    }
    const json& lines = res["lines"];
    int idx = index;
    if (idx < 0) {
        idx = 0;
        double bestLen = -1.0;
        for (int i = 0; i < static_cast<int>(lines.size()); ++i) {
            const double len = lines[static_cast<size_t>(i)].value("length", 0.0);
            if (len > bestLen) {
                bestLen = len;
                idx = i;
            }
        }
    }
    if (idx < 0 || idx >= static_cast<int>(lines.size())) {
        err = "直线序号越界: " + std::to_string(index) +
              " / " + std::to_string(lines.size());
        return false;
    }
    const json& l = lines[static_cast<size_t>(idx)];
    if (!l.contains("x1") || !l.contains("y1") || !l.contains("x2") || !l.contains("y2")) {
        err = "直线结果缺少端点坐标";
        return false;
    }
    out = makeMeasureLine(cv::Point2f(l.value("x1", 0.0f), l.value("y1", 0.0f)),
                          cv::Point2f(l.value("x2", 0.0f), l.value("y2", 0.0f)));
    return true;
}

// ==================== 线线测量 ====================
class LineLineMeasureOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"line_line_measure", "线线测量", "测量",
                        {mkStr("lineSourceA", "直线来源 A", "", false),
                         mkStr("lineSourceB", "直线来源 B", "", false),
                         mkInt("lineIndexA", "直线序号 A（-1=最长）", -1, 999, -1),
                         mkInt("lineIndexB", "直线序号 B（-1=最长）", -1, 999, -1),
                         mkFloat("mmPerPixel", "像素尺寸 mm/px", 0.0, 1000.0, 0.0, 0.01),
                         judgeEnableParam(),
                         judgeFieldParam({"distanceMM", "distancePx", "angleDiff"}, "distanceMM"),
                         judgeOpParam("between"),
                         judgeLowParam(),
                         judgeHighParam(),
                         mkBool("draw", "绘制", true)}};
        return i;
    }

    void setParams(const json& p) override {
        lineSourceA_ = pStr(p, "lineSourceA", "");
        lineSourceB_ = pStr(p, "lineSourceB", "");
        lineIndexA_ = pInt(p, "lineIndexA", -1, -1, 999);
        lineIndexB_ = pInt(p, "lineIndexB", -1, -1, 999);
        mmPerPixel_ = pNum(p, "mmPerPixel", 0.0, 0.0, 1000.0);
        judgeEnable_ = pBool(p, "judgeEnable", false);
        judgeField_ = pStr(p, "judgeField", "distanceMM");
        judgeOp_ = pStr(p, "judgeOp", "between");
        judgeLow_ = pNum(p, "judgeLow", 0.0, -1e9, 1e9);
        judgeHigh_ = pNum(p, "judgeHigh", 0.0, -1e9, 1e9);
        draw_ = pBool(p, "draw", true);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        json ctx = json::object();
        applyCtx(in, out, stats, ctx);
    }

    void applyCtx(const cv::Mat& in, cv::Mat& out, json& stats, json& ctx) override {
        MeasureLine a, b;
        std::string err;
        if (!readLineFromCtx(ctx, lineSourceA_, lineIndexA_, a, err) ||
            !readLineFromCtx(ctx, lineSourceB_, lineIndexB_, b, err)) {
            stats["error"] = err;
            stats["count"] = 0;
            stats["ok"] = false;
            stats["hit"] = false;
            stats["judgeReason"] = err;
            out = in;
            return;
        }

        const double angleDiff = lineAngleDiffDeg(a, b);
        const double distance = lineMeanDistance(a, b);
        const double minDistance = segmentDistance(a, b);
        cv::Point2f intersection;
        const bool hasIntersection = lineIntersection(a, b, intersection);
        const bool parallel = angleDiff < 0.05 || !hasIntersection;
        const cv::Point2f midA = (a.p1 + a.p2) * 0.5f;
        const cv::Point2f midB = (b.p1 + b.p2) * 0.5f;
        const cv::Point2f center = (midA + midB) * 0.5f;

        stats["lineSourceA"] = lineSourceA_;
        stats["lineSourceB"] = lineSourceB_;
        stats["lineIndexA"] = lineIndexA_;
        stats["lineIndexB"] = lineIndexB_;
        stats["lineA"] = measureLineJson(a);
        stats["lineB"] = measureLineJson(b);
        stats["angleA"] = a.angle;
        stats["angleB"] = b.angle;
        stats["angleDiff"] = angleDiff;
        stats["distancePx"] = distance;
        stats["minDistancePx"] = minDistance;
        stats["absoluteDistancePx"] = minDistance;
        stats["parallel"] = parallel;
        stats["centerX"] = center.x;
        stats["centerY"] = center.y;
        if (mmPerPixel_ > 0.0) {
            stats["mmPerPixel"] = mmPerPixel_;
            stats["distanceMM"] = distance * mmPerPixel_;
            stats["minDistanceMM"] = minDistance * mmPerPixel_;
            stats["absoluteDistanceMM"] = minDistance * mmPerPixel_;
        }
        if (hasIntersection) {
            stats["intersectionX"] = intersection.x;
            stats["intersectionY"] = intersection.y;
        }

        std::string field = judgeField_;
        std::string effective = field;
        double value = 0.0;
        if (field == "angleDiff") {
            value = angleDiff;
        } else if (field == "distanceMM" && mmPerPixel_ > 0.0) {
            value = distance * mmPerPixel_;
        } else if (field == "distanceMM") {
            value = distance;
            effective = "distancePx";
        } else {
            value = distance;
        }
        const bool ok = judgeValue(stats, value, judgeEnable_, effective, judgeOp_,
                                   judgeLow_, judgeHigh_);
        stats["hit"] = judgeEnable_ ? ok : true;

        if (!draw_) {
            out = in;
            return;
        }
        cv::Mat canvas = asBGR(in);
        auto drawLine = [&](const MeasureLine& l, const cv::Scalar& color,
                            const char* label) {
            cv::Point p1(cvRound(l.p1.x), cvRound(l.p1.y));
            cv::Point p2(cvRound(l.p2.x), cvRound(l.p2.y));
            cv::clipLine(canvas.size(), p1, p2);
            cv::line(canvas, p1, p2, color, 2, cv::LINE_AA);
            cv::circle(canvas, p1, 3, color, -1, cv::LINE_AA);
            cv::circle(canvas, p2, 3, color, -1, cv::LINE_AA);
            drawTag(canvas, cv::Point(p1.x, p1.y - 6), label, color);
        };
        drawLine(a, cv::Scalar(0, 230, 120), "A");
        drawLine(b, cv::Scalar(255, 170, 60), "B");
        cv::line(canvas, midA, midB, cv::Scalar(80, 220, 255), 1, cv::LINE_AA);
        if (hasIntersection)
            cv::circle(canvas, intersection, 4, cv::Scalar(80, 220, 255), 1, cv::LINE_AA);
        std::ostringstream txt;
        txt.setf(std::ios::fixed);
        txt.precision(2);
        txt << "D=" << distance << "px";
        if (mmPerPixel_ > 0.0) txt << "/" << (distance * mmPerPixel_) << "mm";
        txt << " A=" << angleDiff << "deg";
        drawTag(canvas, cv::Point(static_cast<int>(center.x),
                                  static_cast<int>(center.y) - 10), txt.str());
        out = canvas;
    }

private:
    std::string lineSourceA_, lineSourceB_;
    int lineIndexA_ = -1, lineIndexB_ = -1;
    std::string judgeField_ = "distanceMM", judgeOp_ = "between";
    double mmPerPixel_ = 0.0, judgeLow_ = 0.0, judgeHigh_ = 0.0;
    bool judgeEnable_ = false, draw_ = true;
};

// ==================== 平行线测量（ROI 自动找两条平行边） ====================
class ParallelLineMeasureOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"parallel_line_measure", "平行线测量", "测量",
                        {hiddenRoisParam(),
                         mkInt("roiX", "ROI X %", 0, 99, 0),
                         mkInt("roiY", "ROI Y %", 0, 99, 0),
                         mkInt("roiW", "ROI 宽 %", 1, 100, 100),
                         mkInt("roiH", "ROI 高 %", 1, 100, 100),
                         mkFloat("angleTolerance", "角度容差 °", 0.1, 30.0, 5.0, 0.1, true),
                         mkInt("minLength", "最短直线 px", 10, 2000, 80, "int", "slider", true),
                         mkInt("houghThreshold", "霍夫阈值", 1, 300, 60),
                         mkInt("maxGap", "最大间隔 px", 1, 100, 10),
                         mkInt("cannyLow", "Canny 低阈值", 0, 500, 50),
                         mkInt("cannyHigh", "Canny 高阈值", 0, 500, 150),
                         mkInt("blurSize", "模糊尺寸", 0, 31, 3),
                         mkFloat("minDistancePx", "最小线间距 px", 0.0, 5000.0, 2.0, 0.5),
                         mkFloat("maxDistancePx", "最大线间距 px（0=不限）",
                                 0.0, 5000.0, 0.0, 0.5),
                         mkFloat("mmPerPixel", "像素尺寸 mm/px", 0.0, 1000.0, 0.0, 0.01),
                         judgeEnableParam(),
                         judgeFieldParam({"distanceMM", "distancePx", "angleDiff"}, "distanceMM"),
                         judgeOpParam("between"),
                         judgeLowParam(),
                         judgeHighParam(),
                         mkBool("draw", "绘制", true)}};
        return i;
    }

    void setParams(const json& p) override {
        roisRaw_ = pStr(p, "rois", "");
        roiX_ = pInt(p, "roiX", 0, 0, 99);
        roiY_ = pInt(p, "roiY", 0, 0, 99);
        roiW_ = pInt(p, "roiW", 100, 1, 100);
        roiH_ = pInt(p, "roiH", 100, 1, 100);
        angleTolerance_ = pNum(p, "angleTolerance", 5.0, 0.1, 30.0);
        minLength_ = pInt(p, "minLength", 80, 10, 2000);
        houghThreshold_ = pInt(p, "houghThreshold", 60, 1, 300);
        maxGap_ = pInt(p, "maxGap", 10, 1, 100);
        cannyLow_ = pInt(p, "cannyLow", 50, 0, 500);
        cannyHigh_ = pInt(p, "cannyHigh", 150, 0, 500);
        if (cannyHigh_ < cannyLow_) std::swap(cannyLow_, cannyHigh_);
        blurSize_ = oddInt(pInt(p, "blurSize", 3, 0, 31), 1, 31);
        minDistancePx_ = pNum(p, "minDistancePx", 2.0, 0.0, 5000.0);
        maxDistancePx_ = pNum(p, "maxDistancePx", 0.0, 0.0, 5000.0);
        mmPerPixel_ = pNum(p, "mmPerPixel", 0.0, 0.0, 1000.0);
        judgeEnable_ = pBool(p, "judgeEnable", false);
        judgeField_ = pStr(p, "judgeField", "distanceMM");
        judgeOp_ = pStr(p, "judgeOp", "between");
        judgeLow_ = pNum(p, "judgeLow", 0.0, -1e9, 1e9);
        judgeHigh_ = pNum(p, "judgeHigh", 0.0, -1e9, 1e9);
        draw_ = pBool(p, "draw", true);
    }

    struct PairResult {
        bool found = false;
        cv::Rect roi;
        MeasureLine a;
        MeasureLine b;
        double score = -1.0;
    };

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        const RoiSet set = resolveRoiSet(in, roisRaw_, roiX_, roiY_, roiW_, roiH_);
        if (set.boxes.empty()) {
            stats["error"] = "没有有效 ROI";
            stats["ok"] = false;
            stats["hit"] = false;
            out = in;
            return;
        }

        // 多个 ROI 逐个检测，取全局得分最高的一对平行边。
        PairResult best;
        int totalHough = 0;
        int totalCandidates = 0;
        for (const cv::Rect& roi : set.boxes) {
            if (roi.width < 2 || roi.height < 2) continue;
            cv::Mat gray = asGray(in)(roi).clone();
            if (blurSize_ > 1)
                cv::GaussianBlur(gray, gray, cv::Size(blurSize_, blurSize_), 0.0);
            cv::Mat edges;
            cv::Canny(gray, edges, cannyLow_, cannyHigh_);

            std::vector<cv::Vec4i> hough;
            cv::HoughLinesP(edges, hough, 1, CV_PI / 180.0, houghThreshold_,
                            minLength_, maxGap_);
            totalHough += static_cast<int>(hough.size());
            std::vector<MeasureLine> lines;
            lines.reserve(hough.size());
            for (const auto& h : hough) {
                const cv::Point2f p1(static_cast<float>(roi.x + h[0]),
                                     static_cast<float>(roi.y + h[1]));
                const cv::Point2f p2(static_cast<float>(roi.x + h[2]),
                                     static_cast<float>(roi.y + h[3]));
                MeasureLine l = makeMeasureLine(p1, p2);
                if (l.length >= static_cast<double>(minLength_)) lines.push_back(l);
            }

            int candidateCount = 0;
            for (int i = 0; i < static_cast<int>(lines.size()); ++i) {
                for (int j = i + 1; j < static_cast<int>(lines.size()); ++j) {
                    const MeasureLine& a = lines[static_cast<size_t>(i)];
                    const MeasureLine& b = lines[static_cast<size_t>(j)];
                    const double ad = lineAngleDiffDeg(a, b);
                    if (ad > angleTolerance_) continue;
                    const double dist = lineMeanDistance(a, b);
                    if (dist < minDistancePx_) continue;
                    if (maxDistancePx_ > 0.0 && dist > maxDistancePx_) continue;

                    // 两条线在平均方向上的重叠长度，避免把两条错开的短线段当成平行边。
                    cv::Point2f u = a.p2 - a.p1;
                    const float lenA = static_cast<float>(a.length);
                    if (lenA > 1e-6f) u *= (1.0f / lenA);
                    const float a1 = a.p1.dot(u), a2 = a.p2.dot(u);
                    const float b1 = b.p1.dot(u), b2 = b.p2.dot(u);
                    const double lo = std::max(std::min(a1, a2), std::min(b1, b2));
                    const double hi = std::min(std::max(a1, a2), std::max(b1, b2));
                    const double overlap = std::max(0.0, hi - lo);
                    if (overlap < 0.15 * std::min(a.length, b.length)) continue;

                    ++candidateCount;
                    const double score = a.length + b.length + 0.02 * dist - 0.3 * ad;
                    if (score > best.score) {
                        best.found = true;
                        best.roi = roi;
                        best.a = a;
                        best.b = b;
                        best.score = score;
                    }
                }
            }
            totalCandidates += candidateCount;
        }

        stats["roiCount"] = static_cast<int>(set.boxes.size());
        stats["houghCount"] = totalHough;
        stats["pairCandidateCount"] = totalCandidates;
        if (!best.found) {
            stats["error"] = "未找到平行线对";
            stats["count"] = 0;
            stats["ok"] = false;
            stats["hit"] = false;
            stats["judgeReason"] = "未找到平行线对";
            if (draw_) {
                cv::Mat canvas = asBGR(in);
                for (const cv::Rect& roi : set.boxes)
                    cv::rectangle(canvas, roi, cv::Scalar(0, 180, 255), 1, cv::LINE_AA);
                const cv::Rect& first = set.boxes.front();
                drawTag(canvas, cv::Point(first.x, first.y - 6), "NO PARALLEL PAIR",
                        cv::Scalar(60, 60, 255));
                out = canvas;
            } else {
                out = in;
            }
            return;
        }

        const cv::Rect roi = best.roi;
        stats["roi"] = {{"x", roi.x}, {"y", roi.y},
                        {"w", roi.width}, {"h", roi.height}};
        const MeasureLine a = best.a;
        const MeasureLine b = best.b;
        const double angleDiff = lineAngleDiffDeg(a, b);
        const double d1 = pointLineDistance(a.p1, b.p1, b.p2);
        const double d2 = pointLineDistance(a.p2, b.p1, b.p2);
        const double d3 = pointLineDistance(b.p1, a.p1, a.p2);
        const double d4 = pointLineDistance(b.p2, a.p1, a.p2);
        const double distance = (d1 + d2 + d3 + d4) * 0.25;
        const double dMin = std::min({d1, d2, d3, d4});
        const double dMax = std::max({d1, d2, d3, d4});
        const double parallelism = dMax - dMin;
        const cv::Point2f midA = (a.p1 + a.p2) * 0.5f;
        const cv::Point2f midB = (b.p1 + b.p2) * 0.5f;
        const cv::Point2f center = (midA + midB) * 0.5f;

        stats["count"] = 1;
        stats["lineA"] = measureLineJson(a);
        stats["lineB"] = measureLineJson(b);
        stats["angleA"] = a.angle;
        stats["angleB"] = b.angle;
        stats["angleDiff"] = angleDiff;
        stats["distancePx"] = distance;
        stats["distanceMinPx"] = dMin;
        stats["distanceMaxPx"] = dMax;
        stats["parallelismPx"] = parallelism;
        stats["centerX"] = center.x;
        stats["centerY"] = center.y;
        if (mmPerPixel_ > 0.0) {
            stats["mmPerPixel"] = mmPerPixel_;
            stats["distanceMM"] = distance * mmPerPixel_;
            stats["distanceMinMM"] = dMin * mmPerPixel_;
            stats["distanceMaxMM"] = dMax * mmPerPixel_;
            stats["parallelismMM"] = parallelism * mmPerPixel_;
        }

        std::string field = judgeField_;
        std::string effective = field;
        double value = 0.0;
        if (field == "angleDiff") {
            value = angleDiff;
        } else if (field == "distanceMM" && mmPerPixel_ > 0.0) {
            value = distance * mmPerPixel_;
        } else if (field == "distanceMM") {
            value = distance;
            effective = "distancePx";
        } else {
            value = distance;
        }
        const bool ok = judgeValue(stats, value, judgeEnable_, effective, judgeOp_,
                                   judgeLow_, judgeHigh_);
        stats["hit"] = judgeEnable_ ? ok : true;

        if (!draw_) {
            out = in;
            return;
        }
        cv::Mat canvas = asBGR(in);
        cv::rectangle(canvas, roi, cv::Scalar(0, 180, 255), 1, cv::LINE_AA);
        cv::line(canvas, a.p1, a.p2, cv::Scalar(0, 230, 120), 2, cv::LINE_AA);
        cv::line(canvas, b.p1, b.p2, cv::Scalar(255, 170, 60), 2, cv::LINE_AA);
        cv::line(canvas, midA, midB, cv::Scalar(80, 220, 255), 1, cv::LINE_AA);
        cv::circle(canvas, center, 4, cv::Scalar(80, 220, 255), 1, cv::LINE_AA);
        std::ostringstream txt;
        txt.setf(std::ios::fixed);
        txt.precision(2);
        txt << "D=" << distance << "px";
        if (mmPerPixel_ > 0.0) txt << "/" << (distance * mmPerPixel_) << "mm";
        txt << " A=" << angleDiff << "deg";
        drawTag(canvas, cv::Point(static_cast<int>(center.x),
                                  static_cast<int>(center.y) - 10), txt.str());
        out = canvas;
    }

private:
    std::string roisRaw_;
    int roiX_ = 0, roiY_ = 0, roiW_ = 100, roiH_ = 100;
    int minLength_ = 80, houghThreshold_ = 60, maxGap_ = 10;
    int cannyLow_ = 50, cannyHigh_ = 150, blurSize_ = 3;
    double angleTolerance_ = 5.0, minDistancePx_ = 2.0, maxDistancePx_ = 0.0;
    std::string judgeField_ = "distanceMM", judgeOp_ = "between";
    double mmPerPixel_ = 0.0, judgeLow_ = 0.0, judgeHigh_ = 0.0;
    bool judgeEnable_ = false, draw_ = true;
};

// ==================== 圆/点几何结果 ====================

struct MeasureCircle {
    cv::Point2f center;
    double radius = 0.0;
};

struct MeasurePoint {
    cv::Point2f p;
};

inline json measureCircleJson(const MeasureCircle& c) {
    return {{"cx", c.center.x}, {"cy", c.center.y}, {"r", c.radius},
            {"diameter", c.radius * 2.0}};
}

inline json measurePointJson(const MeasurePoint& p) {
    return {{"x", p.p.x}, {"y", p.p.y}};
}

inline bool readCircleFromCtx(const json& ctx, const std::string& source, int index,
                              MeasureCircle& out, std::string& err) {
    if (source.empty()) {
        err = "未选择圆来源节点";
        return false;
    }
    if (!ctx.is_object() || !ctx.contains("results") || !ctx["results"].is_object() ||
        !ctx["results"].contains(source)) {
        err = "圆来源未执行或不在上游: " + source;
        return false;
    }
    const json& res = ctx["results"][source];
    if (res.contains("circles") && res["circles"].is_array() && !res["circles"].empty()) {
        const json& arr = res["circles"];
        int idx = index;
        if (idx < 0) {
            idx = 0;
            double bestR = -1.0;
            for (int i = 0; i < static_cast<int>(arr.size()); ++i) {
                const double r = arr[static_cast<size_t>(i)].value("r", 0.0);
                if (r > bestR) { bestR = r; idx = i; }
            }
        }
        if (idx < 0 || idx >= static_cast<int>(arr.size())) {
            err = "圆序号越界: " + std::to_string(index) + " / " + std::to_string(arr.size());
            return false;
        }
        const json& c = arr[static_cast<size_t>(idx)];
        out.center = cv::Point2f(c.value("cx", 0.0f), c.value("cy", 0.0f));
        out.radius = c.value("r", 0.0);
        return out.radius > 0.0;
    }
    if (res.contains("cx") && res.contains("cy") && res.contains("r")) {
        out.center = cv::Point2f(res.value("cx", 0.0f), res.value("cy", 0.0f));
        out.radius = res.value("r", 0.0);
        return out.radius > 0.0;
    }
    if (res.contains("centerX") && res.contains("centerY") && res.contains("radius")) {
        out.center = cv::Point2f(res.value("centerX", 0.0f), res.value("centerY", 0.0f));
        out.radius = res.value("radius", 0.0);
        return out.radius > 0.0;
    }
    err = "节点 " + source + " 没有圆结果";
    return false;
}

inline bool readPointFromCtx(const json& ctx, const std::string& source, int index,
                             MeasurePoint& out, std::string& err) {
    if (source.empty()) {
        err = "未选择点来源节点";
        return false;
    }
    if (!ctx.is_object() || !ctx.contains("results") || !ctx["results"].is_object() ||
        !ctx["results"].contains(source)) {
        err = "点来源未执行或不在上游: " + source;
        return false;
    }
    const json& res = ctx["results"][source];
    auto pointFrom = [](const json& o, cv::Point2f& p) -> bool {
        if (o.contains("centerX") && o.contains("centerY")) {
            p = cv::Point2f(o.value("centerX", 0.0f), o.value("centerY", 0.0f));
            return true;
        }
        if (o.contains("cx") && o.contains("cy")) {
            p = cv::Point2f(o.value("cx", 0.0f), o.value("cy", 0.0f));
            return true;
        }
        if (o.contains("x") && o.contains("y")) {
            p = cv::Point2f(o.value("x", 0.0f), o.value("y", 0.0f));
            return true;
        }
        return false;
    };
    if (res.contains("points") && res["points"].is_array() && !res["points"].empty()) {
        const json& arr = res["points"];
        const int idx = index < 0 ? 0 : index;
        if (idx < 0 || idx >= static_cast<int>(arr.size())) {
            err = "点序号越界: " + std::to_string(index) + " / " + std::to_string(arr.size());
            return false;
        }
        return pointFrom(arr[static_cast<size_t>(idx)], out.p);
    }
    if (res.contains("items") && res["items"].is_array() && !res["items"].empty()) {
        const json& arr = res["items"];
        const int idx = index < 0 ? 0 : index;
        if (idx < 0 || idx >= static_cast<int>(arr.size())) {
            err = "点序号越界: " + std::to_string(index) + " / " + std::to_string(arr.size());
            return false;
        }
        return pointFrom(arr[static_cast<size_t>(idx)], out.p);
    }
    if (res.contains("circles") && res["circles"].is_array() && !res["circles"].empty()) {
        const json& arr = res["circles"];
        const int idx = index < 0 ? 0 : index;
        if (idx < 0 || idx >= static_cast<int>(arr.size())) {
            err = "点序号越界: " + std::to_string(index) + " / " + std::to_string(arr.size());
            return false;
        }
        return pointFrom(arr[static_cast<size_t>(idx)], out.p);
    }
    if (pointFrom(res, out.p)) return true;
    err = "节点 " + source + " 没有点结果";
    return false;
}

// ==================== 线圆测量 ====================
class LineCircleMeasureOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"line_circle_measure", "线圆测量", "测量",
                        {mkStr("lineSource", "直线来源", "", false),
                         mkInt("lineIndex", "直线序号（-1=最长）", -1, 999, -1),
                         mkStr("circleSource", "圆来源", "", false),
                         mkInt("circleIndex", "圆序号（-1=最大）", -1, 999, -1),
                         mkFloat("mmPerPixel", "像素尺寸 mm/px", 0.0, 1000.0, 0.0, 0.01),
                         judgeEnableParam(),
                         judgeFieldParam({"distanceMM", "distancePx"}, "distanceMM"),
                         judgeOpParam("between"),
                         judgeLowParam(),
                         judgeHighParam(),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        lineSource_ = pStr(p, "lineSource", "");
        lineIndex_ = pInt(p, "lineIndex", -1, -1, 999);
        circleSource_ = pStr(p, "circleSource", "");
        circleIndex_ = pInt(p, "circleIndex", -1, -1, 999);
        mmPerPixel_ = pNum(p, "mmPerPixel", 0.0, 0.0, 1000.0);
        judgeEnable_ = pBool(p, "judgeEnable", false);
        judgeField_ = pStr(p, "judgeField", "distanceMM");
        judgeOp_ = pStr(p, "judgeOp", "between");
        judgeLow_ = pNum(p, "judgeLow", 0.0, -1e9, 1e9);
        judgeHigh_ = pNum(p, "judgeHigh", 0.0, -1e9, 1e9);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        json ctx = json::object();
        applyCtx(in, out, stats, ctx);
    }
    void applyCtx(const cv::Mat& in, cv::Mat& out, json& stats, json& ctx) override {
        MeasureLine line;
        MeasureCircle circle;
        std::string err;
        if (!readLineFromCtx(ctx, lineSource_, lineIndex_, line, err) ||
            !readCircleFromCtx(ctx, circleSource_, circleIndex_, circle, err)) {
            stats["error"] = err; stats["ok"] = false; stats["hit"] = false;
            stats["judgeReason"] = err; out = in; return;
        }
        const cv::Point2f d = line.p2 - line.p1;
        const float len2 = d.dot(d);
        const cv::Point2f foot = len2 > 1e-6f
            ? line.p1 + d * ((circle.center - line.p1).dot(d) / len2)
            : line.p1;
        const double distance = pointLineDistance(circle.center, line.p1, line.p2);
        stats["lineA"] = measureLineJson(line);
        stats["circle"] = measureCircleJson(circle);
        stats["distancePx"] = distance;
        stats["centerX"] = circle.center.x;
        stats["centerY"] = circle.center.y;
        stats["radius"] = circle.radius;
        stats["diameter"] = circle.radius * 2.0;
        stats["intersectionX"] = foot.x;
        stats["intersectionY"] = foot.y;
        if (mmPerPixel_ > 0.0) {
            stats["mmPerPixel"] = mmPerPixel_;
            stats["distanceMM"] = distance * mmPerPixel_;
            stats["radiusMM"] = circle.radius * mmPerPixel_;
            stats["diameterMM"] = circle.radius * 2.0 * mmPerPixel_;
        }
        std::string field = judgeField_, effective = field;
        double value = distance;
        if (field == "distanceMM" && mmPerPixel_ > 0.0) value = distance * mmPerPixel_;
        else if (field == "distanceMM") effective = "distancePx";
        const bool ok = judgeValue(stats, value, judgeEnable_, effective, judgeOp_,
                                   judgeLow_, judgeHigh_);
        stats["hit"] = judgeEnable_ ? ok : true;
        if (!draw_) { out = in; return; }
        cv::Mat canvas = asBGR(in);
        cv::Point p1(cvRound(line.p1.x), cvRound(line.p1.y));
        cv::Point p2(cvRound(line.p2.x), cvRound(line.p2.y));
        cv::clipLine(canvas.size(), p1, p2);
        cv::line(canvas, p1, p2, cv::Scalar(0, 230, 120), 2, cv::LINE_AA);
        cv::circle(canvas, circle.center, cvRound(circle.radius),
                   cv::Scalar(255, 170, 60), 2, cv::LINE_AA);
        cv::circle(canvas, circle.center, 3, cv::Scalar(255, 170, 60), -1, cv::LINE_AA);
        cv::line(canvas, circle.center, foot, cv::Scalar(80, 220, 255), 1, cv::LINE_AA);
        cv::circle(canvas, foot, 3, cv::Scalar(80, 220, 255), -1, cv::LINE_AA);
        std::ostringstream txt;
        txt.setf(std::ios::fixed); txt.precision(2);
        txt << "D=" << distance << "px";
        if (mmPerPixel_ > 0.0) txt << "/" << (distance * mmPerPixel_) << "mm";
        drawTag(canvas, cv::Point(static_cast<int>(circle.center.x),
                                  static_cast<int>(circle.center.y) - 12), txt.str());
        out = canvas;
    }
private:
    std::string lineSource_, circleSource_;
    int lineIndex_ = -1, circleIndex_ = -1;
    std::string judgeField_ = "distanceMM", judgeOp_ = "between";
    double mmPerPixel_ = 0.0, judgeLow_ = 0.0, judgeHigh_ = 0.0;
    bool judgeEnable_ = false, draw_ = true;
};

// ==================== 圆圆测量 ====================
class CircleCircleMeasureOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"circle_circle_measure", "圆圆测量", "测量",
                        {mkStr("circleSourceA", "圆来源 A", "", false),
                         mkInt("circleIndexA", "圆序号 A（-1=最大）", -1, 999, -1),
                         mkStr("circleSourceB", "圆来源 B", "", false),
                         mkInt("circleIndexB", "圆序号 B（-1=最大）", -1, 999, -1),
                         mkFloat("mmPerPixel", "像素尺寸 mm/px", 0.0, 1000.0, 0.0, 0.01),
                         judgeEnableParam(),
                         judgeFieldParam({"centerDistanceMM", "centerDistancePx",
                                          "edgeGapMM", "edgeGapPx",
                                          "radiusDiffMM", "radiusDiffPx"}, "centerDistanceMM"),
                         judgeOpParam("between"),
                         judgeLowParam(),
                         judgeHighParam(),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        circleSourceA_ = pStr(p, "circleSourceA", "");
        circleSourceB_ = pStr(p, "circleSourceB", "");
        circleIndexA_ = pInt(p, "circleIndexA", -1, -1, 999);
        circleIndexB_ = pInt(p, "circleIndexB", -1, -1, 999);
        mmPerPixel_ = pNum(p, "mmPerPixel", 0.0, 0.0, 1000.0);
        judgeEnable_ = pBool(p, "judgeEnable", false);
        judgeField_ = pStr(p, "judgeField", "centerDistanceMM");
        judgeOp_ = pStr(p, "judgeOp", "between");
        judgeLow_ = pNum(p, "judgeLow", 0.0, -1e9, 1e9);
        judgeHigh_ = pNum(p, "judgeHigh", 0.0, -1e9, 1e9);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        json ctx = json::object();
        applyCtx(in, out, stats, ctx);
    }
    void applyCtx(const cv::Mat& in, cv::Mat& out, json& stats, json& ctx) override {
        MeasureCircle a, b;
        std::string err;
        if (!readCircleFromCtx(ctx, circleSourceA_, circleIndexA_, a, err) ||
            !readCircleFromCtx(ctx, circleSourceB_, circleIndexB_, b, err)) {
            stats["error"] = err; stats["ok"] = false; stats["hit"] = false;
            stats["judgeReason"] = err; out = in; return;
        }
        const double centerDistance = std::hypot(a.center.x - b.center.x,
                                                 a.center.y - b.center.y);
        const double radiusDiff = std::abs(a.radius - b.radius);
        const double edgeGap = centerDistance - a.radius - b.radius;
        const bool intersect = centerDistance <= a.radius + b.radius &&
                               centerDistance >= radiusDiff;
        stats["circleA"] = measureCircleJson(a);
        stats["circleB"] = measureCircleJson(b);
        stats["centerDistancePx"] = centerDistance;
        stats["radiusDiffPx"] = radiusDiff;
        stats["edgeGapPx"] = edgeGap;
        stats["intersect"] = intersect;
        stats["centerX"] = (a.center.x + b.center.x) * 0.5;
        stats["centerY"] = (a.center.y + b.center.y) * 0.5;
        if (mmPerPixel_ > 0.0) {
            stats["mmPerPixel"] = mmPerPixel_;
            stats["centerDistanceMM"] = centerDistance * mmPerPixel_;
            stats["radiusDiffMM"] = radiusDiff * mmPerPixel_;
            stats["edgeGapMM"] = edgeGap * mmPerPixel_;
        }
        std::string field = judgeField_, effective = field;
        double value = centerDistance;
        if (field == "radiusDiffPx") value = radiusDiff;
        else if (field == "edgeGapPx") value = edgeGap;
        else if (field == "centerDistanceMM" && mmPerPixel_ > 0.0)
            value = centerDistance * mmPerPixel_;
        else if (field == "radiusDiffMM" && mmPerPixel_ > 0.0)
            value = radiusDiff * mmPerPixel_;
        else if (field == "edgeGapMM" && mmPerPixel_ > 0.0)
            value = edgeGap * mmPerPixel_;
        else if (mmPerPixel_ <= 0.0 && field.size() >= 2 &&
                 field.substr(field.size() - 2) == "MM")
            effective = field.substr(0, field.size() - 2) + "Px";
        const bool ok = judgeValue(stats, value, judgeEnable_, effective, judgeOp_,
                                   judgeLow_, judgeHigh_);
        stats["hit"] = judgeEnable_ ? ok : true;
        if (!draw_) { out = in; return; }
        cv::Mat canvas = asBGR(in);
        cv::circle(canvas, a.center, cvRound(a.radius), cv::Scalar(0, 230, 120), 2, cv::LINE_AA);
        cv::circle(canvas, b.center, cvRound(b.radius), cv::Scalar(255, 170, 60), 2, cv::LINE_AA);
        cv::circle(canvas, a.center, 3, cv::Scalar(0, 230, 120), -1, cv::LINE_AA);
        cv::circle(canvas, b.center, 3, cv::Scalar(255, 170, 60), -1, cv::LINE_AA);
        cv::line(canvas, a.center, b.center, cv::Scalar(80, 220, 255), 1, cv::LINE_AA);
        std::ostringstream txt;
        txt.setf(std::ios::fixed); txt.precision(2);
        txt << "C=" << centerDistance << "px";
        if (mmPerPixel_ > 0.0) txt << "/" << (centerDistance * mmPerPixel_) << "mm";
        txt << " G=" << edgeGap << "px";
        drawTag(canvas, cv::Point(static_cast<int>(stats["centerX"].get<double>()),
                                  static_cast<int>(stats["centerY"].get<double>()) - 10),
                txt.str());
        out = canvas;
    }
private:
    std::string circleSourceA_, circleSourceB_;
    int circleIndexA_ = -1, circleIndexB_ = -1;
    std::string judgeField_ = "centerDistanceMM", judgeOp_ = "between";
    double mmPerPixel_ = 0.0, judgeLow_ = 0.0, judgeHigh_ = 0.0;
    bool judgeEnable_ = false, draw_ = true;
};

// ==================== 点线测量 ====================
class PointLineMeasureOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"point_line_measure", "点线测量", "测量",
                        {mkStr("pointSource", "点来源", "", false),
                         mkInt("pointIndex", "点序号", 0, 999, 0),
                         mkStr("lineSource", "直线来源", "", false),
                         mkInt("lineIndex", "直线序号（-1=最长）", -1, 999, -1),
                         mkFloat("mmPerPixel", "像素尺寸 mm/px", 0.0, 1000.0, 0.0, 0.01),
                         judgeEnableParam(),
                         judgeFieldParam({"distanceMM", "distancePx"}, "distanceMM"),
                         judgeOpParam("between"),
                         judgeLowParam(),
                         judgeHighParam(),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        pointSource_ = pStr(p, "pointSource", "");
        pointIndex_ = pInt(p, "pointIndex", 0, 0, 999);
        lineSource_ = pStr(p, "lineSource", "");
        lineIndex_ = pInt(p, "lineIndex", -1, -1, 999);
        mmPerPixel_ = pNum(p, "mmPerPixel", 0.0, 0.0, 1000.0);
        judgeEnable_ = pBool(p, "judgeEnable", false);
        judgeField_ = pStr(p, "judgeField", "distanceMM");
        judgeOp_ = pStr(p, "judgeOp", "between");
        judgeLow_ = pNum(p, "judgeLow", 0.0, -1e9, 1e9);
        judgeHigh_ = pNum(p, "judgeHigh", 0.0, -1e9, 1e9);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        json ctx = json::object();
        applyCtx(in, out, stats, ctx);
    }
    void applyCtx(const cv::Mat& in, cv::Mat& out, json& stats, json& ctx) override {
        MeasurePoint point;
        MeasureLine line;
        std::string err;
        if (!readPointFromCtx(ctx, pointSource_, pointIndex_, point, err) ||
            !readLineFromCtx(ctx, lineSource_, lineIndex_, line, err)) {
            stats["error"] = err; stats["ok"] = false; stats["hit"] = false;
            stats["judgeReason"] = err; out = in; return;
        }
        const cv::Point2f d = line.p2 - line.p1;
        const float len2 = d.dot(d);
        const cv::Point2f foot = len2 > 1e-6f
            ? line.p1 + d * ((point.p - line.p1).dot(d) / len2) : line.p1;
        const double distance = pointLineDistance(point.p, line.p1, line.p2);
        const double side = cross2(d, point.p - line.p1);
        stats["point"] = measurePointJson(point);
        stats["lineA"] = measureLineJson(line);
        stats["distancePx"] = distance;
        stats["side"] = side >= 0.0 ? 1 : -1;
        stats["intersectionX"] = foot.x;
        stats["intersectionY"] = foot.y;
        if (mmPerPixel_ > 0.0) {
            stats["mmPerPixel"] = mmPerPixel_;
            stats["distanceMM"] = distance * mmPerPixel_;
        }
        std::string field = judgeField_, effective = field;
        double value = distance;
        if (field == "distanceMM" && mmPerPixel_ > 0.0) value = distance * mmPerPixel_;
        else if (field == "distanceMM") effective = "distancePx";
        const bool ok = judgeValue(stats, value, judgeEnable_, effective, judgeOp_,
                                   judgeLow_, judgeHigh_);
        stats["hit"] = judgeEnable_ ? ok : true;
        if (!draw_) { out = in; return; }
        cv::Mat canvas = asBGR(in);
        cv::Point p1(cvRound(line.p1.x), cvRound(line.p1.y));
        cv::Point p2(cvRound(line.p2.x), cvRound(line.p2.y));
        cv::clipLine(canvas.size(), p1, p2);
        cv::line(canvas, p1, p2, cv::Scalar(0, 230, 120), 2, cv::LINE_AA);
        cv::circle(canvas, point.p, 4, cv::Scalar(255, 170, 60), -1, cv::LINE_AA);
        cv::line(canvas, point.p, foot, cv::Scalar(80, 220, 255), 1, cv::LINE_AA);
        cv::circle(canvas, foot, 3, cv::Scalar(80, 220, 255), -1, cv::LINE_AA);
        std::ostringstream txt;
        txt.setf(std::ios::fixed); txt.precision(2);
        txt << "D=" << distance << "px";
        if (mmPerPixel_ > 0.0) txt << "/" << (distance * mmPerPixel_) << "mm";
        drawTag(canvas, cv::Point(static_cast<int>(point.p.x),
                                  static_cast<int>(point.p.y) - 10), txt.str());
        out = canvas;
    }
private:
    std::string pointSource_, lineSource_;
    int pointIndex_ = 0, lineIndex_ = -1;
    std::string judgeField_ = "distanceMM", judgeOp_ = "between";
    double mmPerPixel_ = 0.0, judgeLow_ = 0.0, judgeHigh_ = 0.0;
    bool judgeEnable_ = false, draw_ = true;
};

// ==================== 点点测量 ====================
class PointPointMeasureOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"point_point_measure", "点点测量", "测量",
                        {mkStr("pointSourceA", "点来源 A", "", false),
                         mkInt("pointIndexA", "点序号 A", 0, 999, 0),
                         mkStr("pointSourceB", "点来源 B", "", false),
                         mkInt("pointIndexB", "点序号 B", 0, 999, 0),
                         mkFloat("mmPerPixel", "像素尺寸 mm/px", 0.0, 1000.0, 0.0, 0.01),
                         judgeEnableParam(),
                         judgeFieldParam({"distanceMM", "distancePx"}, "distanceMM"),
                         judgeOpParam("between"),
                         judgeLowParam(),
                         judgeHighParam(),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        pointSourceA_ = pStr(p, "pointSourceA", "");
        pointSourceB_ = pStr(p, "pointSourceB", "");
        pointIndexA_ = pInt(p, "pointIndexA", 0, 0, 999);
        pointIndexB_ = pInt(p, "pointIndexB", 0, 0, 999);
        mmPerPixel_ = pNum(p, "mmPerPixel", 0.0, 0.0, 1000.0);
        judgeEnable_ = pBool(p, "judgeEnable", false);
        judgeField_ = pStr(p, "judgeField", "distanceMM");
        judgeOp_ = pStr(p, "judgeOp", "between");
        judgeLow_ = pNum(p, "judgeLow", 0.0, -1e9, 1e9);
        judgeHigh_ = pNum(p, "judgeHigh", 0.0, -1e9, 1e9);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        json ctx = json::object();
        applyCtx(in, out, stats, ctx);
    }
    void applyCtx(const cv::Mat& in, cv::Mat& out, json& stats, json& ctx) override {
        MeasurePoint a, b;
        std::string err;
        if (!readPointFromCtx(ctx, pointSourceA_, pointIndexA_, a, err) ||
            !readPointFromCtx(ctx, pointSourceB_, pointIndexB_, b, err)) {
            stats["error"] = err; stats["ok"] = false; stats["hit"] = false;
            stats["judgeReason"] = err; out = in; return;
        }
        const cv::Point2f delta = b.p - a.p;
        const double distance = std::hypot(delta.x, delta.y);
        const double angle = std::atan2(delta.y, delta.x) * 180.0 / CV_PI;
        stats["pointA"] = measurePointJson(a);
        stats["pointB"] = measurePointJson(b);
        stats["dx"] = delta.x;
        stats["dy"] = delta.y;
        stats["distancePx"] = distance;
        stats["angle"] = angle;
        stats["centerX"] = (a.p.x + b.p.x) * 0.5;
        stats["centerY"] = (a.p.y + b.p.y) * 0.5;
        if (mmPerPixel_ > 0.0) {
            stats["mmPerPixel"] = mmPerPixel_;
            stats["distanceMM"] = distance * mmPerPixel_;
            stats["dxMM"] = delta.x * mmPerPixel_;
            stats["dyMM"] = delta.y * mmPerPixel_;
        }
        std::string field = judgeField_, effective = field;
        double value = distance;
        if (field == "distanceMM" && mmPerPixel_ > 0.0) value = distance * mmPerPixel_;
        else if (field == "distanceMM") effective = "distancePx";
        const bool ok = judgeValue(stats, value, judgeEnable_, effective, judgeOp_,
                                   judgeLow_, judgeHigh_);
        stats["hit"] = judgeEnable_ ? ok : true;
        if (!draw_) { out = in; return; }
        cv::Mat canvas = asBGR(in);
        cv::line(canvas, a.p, b.p, cv::Scalar(80, 220, 255), 1, cv::LINE_AA);
        cv::circle(canvas, a.p, 4, cv::Scalar(0, 230, 120), -1, cv::LINE_AA);
        cv::circle(canvas, b.p, 4, cv::Scalar(255, 170, 60), -1, cv::LINE_AA);
        std::ostringstream txt;
        txt.setf(std::ios::fixed); txt.precision(2);
        txt << "D=" << distance << "px";
        if (mmPerPixel_ > 0.0) txt << "/" << (distance * mmPerPixel_) << "mm";
        drawTag(canvas, cv::Point(static_cast<int>(stats["centerX"].get<double>()),
                                  static_cast<int>(stats["centerY"].get<double>()) - 10),
                txt.str());
        out = canvas;
    }
private:
    std::string pointSourceA_, pointSourceB_;
    int pointIndexA_ = 0, pointIndexB_ = 0;
    std::string judgeField_ = "distanceMM", judgeOp_ = "between";
    double mmPerPixel_ = 0.0, judgeLow_ = 0.0, judgeHigh_ = 0.0;
    bool judgeEnable_ = false, draw_ = true;
};

// ==================== 多卡尺阵列 ====================
// 沿一条基线均匀放置 N 个卡尺，每个卡尺按固定角度扫描一个目标（如一排 PIN）。
class CaliperArrayOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"caliper_array", "多卡尺阵列", "测量",
                        {mkFloat("x1Pct", "阵列起点 X %", 0.0, 100.0, 10.0, 1.0, true),
                         mkFloat("y1Pct", "阵列起点 Y %", 0.0, 100.0, 50.0, 1.0, true),
                         mkFloat("x2Pct", "阵列终点 X %", 0.0, 100.0, 90.0, 1.0, true),
                         mkFloat("y2Pct", "阵列终点 Y %", 0.0, 100.0, 50.0, 1.0, true),
                         mkInt("count", "卡尺数量", 1, 256, 8, "int", "slider", true),
                         mkFloat("caliperAngle", "卡尺角度 °", 0.0, 180.0, 0.0, 1.0, true),
                         mkInt("caliperLengthPx", "卡尺长度 px", 4, 4000, 48, "int", "slider", true),
                         mkInt("caliperWidth", "卡尺宽度 px", 1, 101, 3),
                         mkInt("filterSize", "滤波尺寸 px", 1, 31, 1),
                         mkEnum("polarity", "起始边缘极性",
                                {"any", "darkToLight", "lightToDark"}, "any", true),
                         mkEnum("pairMode", "边缘对选择",
                                {"first", "last", "widest", "narrowest",
                                 "strongest", "weakest", "nearest"}, "nearest", true),
                         mkFloat("idealWidthPx", "理想宽度 px", 0.0, 10000.0, 0.0, 0.1),
                         mkFloat("widthTolPx", "宽度允许偏差 px", 0.0, 10000.0, 0.0, 0.1),
                         mkFloat("minEdgeScore", "最小边缘分数", 0.0, 255.0, 0.0, 1.0),
                         mkInt("expectedCount", "期望数量（0=不检查）", 0, 256, 0),
                         mkInt("edgeThreshold", "边缘阈值", 1, 255, 20, "int", "slider", true),
                         mkBool("subpixel", "亚像素", true),
                         mkFloat("mmPerPixel", "像素尺寸 mm/px", 0.0, 1000.0, 0.0, 0.01),
                         judgeEnableParam(),
                         judgeFieldParam({"count", "widthMeanMM", "widthMinMM",
                                          "widthMaxMM", "widthRangeMM",
                                          "pitchMeanMM", "widthMeanPx",
                                          "pitchMeanPx"}, "widthMeanMM"),
                         judgeOpParam("between"),
                         judgeLowParam(),
                         judgeHighParam(),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        x1_ = pNum(p, "x1Pct", 10.0, 0.0, 100.0);
        y1_ = pNum(p, "y1Pct", 50.0, 0.0, 100.0);
        x2_ = pNum(p, "x2Pct", 90.0, 0.0, 100.0);
        y2_ = pNum(p, "y2Pct", 50.0, 0.0, 100.0);
        count_ = pInt(p, "count", 8, 1, 256);
        caliperAngle_ = pNum(p, "caliperAngle", 0.0, 0.0, 180.0);
        caliperLength_ = pInt(p, "caliperLengthPx", 48, 4, 4000);
        caliperWidth_ = pInt(p, "caliperWidth", 3, 1, 101);
        filterSize_ = oddInt(pInt(p, "filterSize", 1, 1, 31), 1, 31);
        polarity_ = pStr(p, "polarity", "any");
        pairMode_ = pStr(p, "pairMode", "nearest");
        idealWidthPx_ = pNum(p, "idealWidthPx", 0.0, 0.0, 10000.0);
        widthTolPx_ = pNum(p, "widthTolPx", 0.0, 0.0, 10000.0);
        minEdgeScore_ = pNum(p, "minEdgeScore", 0.0, 0.0, 255.0);
        expectedCount_ = pInt(p, "expectedCount", 0, 0, 256);
        edgeThreshold_ = pInt(p, "edgeThreshold", 20, 1, 255);
        subpixel_ = pBool(p, "subpixel", true);
        mmPerPixel_ = pNum(p, "mmPerPixel", 0.0, 0.0, 1000.0);
        judgeEnable_ = pBool(p, "judgeEnable", false);
        judgeField_ = pStr(p, "judgeField", "widthMeanMM");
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
        const cv::Point2f baseDir = p2 - p1;
        const float span = std::hypot(baseDir.x, baseDir.y);
        if (span < 1.0f) {
            stats["error"] = "阵列基线太短";
            stats["count"] = 0; stats["ok"] = false; stats["hit"] = false;
            out = in; return;
        }
        const cv::Point2f baseUnit = baseDir * (1.0f / span);
        const double angleRad = caliperAngle_ * CV_PI / 180.0;
        const cv::Point2f scanDir(static_cast<float>(std::cos(angleRad)),
                                  static_cast<float>(std::sin(angleRad)));
        const float half = static_cast<float>(caliperLength_) * 0.5f;
        const int want = polarity_ == "darkToLight" ? 1
                         : (polarity_ == "lightToDark" ? -1 : 0);

        std::vector<double> widthsPx;
        std::vector<cv::Point2f> centers, edge1s, edge2s;
        std::vector<bool> valids;
        json items = json::array();
        widthsPx.reserve(static_cast<size_t>(count_));
        centers.reserve(static_cast<size_t>(count_));
        edge1s.reserve(static_cast<size_t>(count_));
        edge2s.reserve(static_cast<size_t>(count_));
        valids.reserve(static_cast<size_t>(count_));

        for (int i = 0; i < count_; ++i) {
            const float t = count_ == 1 ? 0.5f
                : static_cast<float>(i) / static_cast<float>(count_ - 1);
            const cv::Point2f center = p1 + baseDir * t;
            const cv::Point2f a = center - scanDir * half;
            const cv::Point2f b = center + scanDir * half;
            const CaliperScan scan = scanCaliper(gray, a, b, caliperWidth_, filterSize_,
                                                 edgeThreshold_, subpixel_);
            const auto candidates = caliperCandidates(scan, want, idealWidthPx_,
                                                      widthTolPx_, minEdgeScore_);
            const auto pairs = selectCaliperPairs(candidates, pairMode_, idealWidthPx_, 1);
            json item = {{"index", i}, {"valid", false},
                         {"centerX", center.x}, {"centerY", center.y}};
            bool valid = false;
            cv::Point2f e1 = a, e2 = a;
            double widthPx = 0.0;
            double score = 0.0;
            if (!pairs.empty()) {
                const auto& pair = pairs.front();
                valid = true;
                widthPx = pair.widthPx;
                score = pair.score;
                e1 = caliperPoint(scan, pair.pos1);
                e2 = caliperPoint(scan, pair.pos2);
                widthsPx.push_back(widthPx);
                item["valid"] = true;
                item["widthPx"] = widthPx;
                item["edge1X"] = e1.x; item["edge1Y"] = e1.y;
                item["edge2X"] = e2.x; item["edge2Y"] = e2.y;
                item["score"] = score;
                if (mmPerPixel_ > 0.0) item["widthMM"] = widthPx * mmPerPixel_;
            } else {
                item["error"] = "未找到边缘对";
            }
            centers.push_back(center);
            edge1s.push_back(e1);
            edge2s.push_back(e2);
            valids.push_back(valid);
            items.push_back(std::move(item));
        }

        const int validCount = static_cast<int>(widthsPx.size());
        auto mean = [](const std::vector<double>& v) {
            if (v.empty()) return 0.0;
            return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
        };
        auto minOf = [](const std::vector<double>& v) {
            return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end());
        };
        auto maxOf = [](const std::vector<double>& v) {
            return v.empty() ? 0.0 : *std::max_element(v.begin(), v.end());
        };
        const double widthMean = mean(widthsPx);
        const double widthMin = minOf(widthsPx);
        const double widthMax = maxOf(widthsPx);
        const double widthRange = widthMax - widthMin;
        const double pitchPx = count_ > 1 ? span / static_cast<double>(count_ - 1) : 0.0;

        stats["arrayCount"] = count_;
        stats["count"] = validCount;
        stats["items"] = items;
        stats["widthsPx"] = widthsPx;
        stats["widthMeanPx"] = widthMean;
        stats["widthMinPx"] = widthMin;
        stats["widthMaxPx"] = widthMax;
        stats["widthRangePx"] = widthRange;
        stats["pitchMeanPx"] = pitchPx;
        stats["spanPx"] = span;
        stats["caliperAngle"] = caliperAngle_;
        if (mmPerPixel_ > 0.0) {
            stats["mmPerPixel"] = mmPerPixel_;
            stats["widthsMM"] = json::array();
            for (double v : widthsPx) stats["widthsMM"].push_back(v * mmPerPixel_);
            stats["widthMeanMM"] = widthMean * mmPerPixel_;
            stats["widthMinMM"] = widthMin * mmPerPixel_;
            stats["widthMaxMM"] = widthMax * mmPerPixel_;
            stats["widthRangeMM"] = widthRange * mmPerPixel_;
            stats["pitchMeanMM"] = pitchPx * mmPerPixel_;
            stats["spanMM"] = span * mmPerPixel_;
        }

        std::string field = judgeField_, effective = field;
        double value = 0.0;
        bool hasValue = true;
        if (field == "count") {
            value = validCount;
        } else if (field == "widthMeanPx") {
            value = widthMean;
        } else if (field == "pitchMeanPx") {
            value = pitchPx;
        } else {
            double pxValue = 0.0;
            if (field == "widthMeanMM") pxValue = widthMean;
            else if (field == "widthMinMM") pxValue = widthMin;
            else if (field == "widthMaxMM") pxValue = widthMax;
            else if (field == "widthRangeMM") pxValue = widthRange;
            else if (field == "pitchMeanMM") pxValue = pitchPx;
            else pxValue = widthMean;
            if (validCount == 0) {
                hasValue = false;
            } else if (mmPerPixel_ > 0.0) {
                value = pxValue * mmPerPixel_;
            } else {
                value = pxValue;
                if (field.size() >= 2 && field.substr(field.size() - 2) == "MM")
                    effective = field.substr(0, field.size() - 2) + "Px";
            }
        }
        if (!hasValue) {
            stats["judgeEnabled"] = judgeEnable_;
            stats["judgeField"] = effective;
            stats["judgeOp"] = judgeOp_;
            stats["judgeLow"] = judgeLow_;
            stats["judgeHigh"] = judgeHigh_;
            stats["judgeValue"] = 0.0;
            stats["judgeReason"] = "没有有效卡尺结果";
            stats["ok"] = false;
        } else {
            judgeValue(stats, value, judgeEnable_, effective, judgeOp_, judgeLow_, judgeHigh_);
        }
        bool judgeOk = stats.value("ok", false);
        const bool countOk = expectedCount_ <= 0 || validCount == expectedCount_;
        const bool finalOk = judgeOk && countOk && validCount > 0;
        stats["expectedCount"] = expectedCount_;
        stats["countOk"] = countOk;
        stats["ok"] = finalOk;
        stats["hit"] = finalOk;
        if (!countOk) {
            const std::string old = stats.value("judgeReason", std::string());
            stats["judgeReason"] = "数量 " + std::to_string(validCount) + "/" +
                                   std::to_string(expectedCount_) +
                                   (old.empty() ? "" : "；" + old);
        }

        if (!draw_) { out = in; return; }
        cv::Mat canvas = asBGR(in);
        cv::line(canvas, p1, p2, cv::Scalar(150, 150, 150), 1, cv::LINE_AA);
        for (int i = 0; i < count_; ++i) {
            const cv::Point2f a = centers[static_cast<size_t>(i)] - scanDir * half;
            const cv::Point2f b = centers[static_cast<size_t>(i)] + scanDir * half;
            cv::line(canvas, a, b, cv::Scalar(0, 180, 255), 1, cv::LINE_AA);
            if (valids[static_cast<size_t>(i)]) {
                cv::line(canvas, edge1s[static_cast<size_t>(i)],
                         edge2s[static_cast<size_t>(i)], cv::Scalar(0, 230, 120), 2,
                         cv::LINE_AA);
            }
            drawTag(canvas, cv::Point(static_cast<int>(centers[static_cast<size_t>(i)].x),
                                      static_cast<int>(centers[static_cast<size_t>(i)].y) - 8),
                    "#" + std::to_string(i + 1), finalOk ? cv::Scalar(0, 230, 120)
                                                         : cv::Scalar(60, 60, 255), 0.38);
        }
        std::ostringstream txt;
        txt.setf(std::ios::fixed); txt.precision(2);
        txt << "N=" << validCount << "/" << count_;
        if (validCount > 0) {
            if (mmPerPixel_ > 0.0)
                txt << " W=" << (widthMean * mmPerPixel_) << "mm P="
                    << (pitchPx * mmPerPixel_) << "mm";
            else
                txt << " W=" << widthMean << "px P=" << pitchPx << "px";
        }
        drawTag(canvas, cv::Point(static_cast<int>(p1.x), static_cast<int>(p1.y) - 18),
                txt.str(), finalOk ? cv::Scalar(0, 230, 120) : cv::Scalar(60, 60, 255));
        out = canvas;
    }

private:
    double x1_ = 10.0, y1_ = 50.0, x2_ = 90.0, y2_ = 50.0;
    int count_ = 8, caliperLength_ = 48, caliperWidth_ = 3, filterSize_ = 1;
    int edgeThreshold_ = 20, expectedCount_ = 0;
    double caliperAngle_ = 0.0;
    std::string polarity_ = "any", pairMode_ = "nearest";
    double idealWidthPx_ = 0.0, widthTolPx_ = 0.0, minEdgeScore_ = 0.0;
    double mmPerPixel_ = 0.0, judgeLow_ = 0.0, judgeHigh_ = 0.0;
    std::string judgeField_ = "widthMeanMM", judgeOp_ = "between";
    bool subpixel_ = true, judgeEnable_ = false, draw_ = true;
};

inline void registerMeasureOps(Registry& r) {
    r.add("spacing_measure", [] { return std::make_unique<SpacingMeasureOp>(); });
    r.add("line_line_measure", [] { return std::make_unique<LineLineMeasureOp>(); });
    r.add("parallel_line_measure", [] { return std::make_unique<ParallelLineMeasureOp>(); });
    r.add("line_circle_measure", [] { return std::make_unique<LineCircleMeasureOp>(); });
    r.add("circle_circle_measure", [] { return std::make_unique<CircleCircleMeasureOp>(); });
    r.add("point_line_measure", [] { return std::make_unique<PointLineMeasureOp>(); });
    r.add("point_point_measure", [] { return std::make_unique<PointPointMeasureOp>(); });
    r.add("caliper_array", [] { return std::make_unique<CaliperArrayOp>(); });
}

} // namespace ops
