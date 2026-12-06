#pragma once
// VisionMaster 风格定位族：
//   target_locate —— 目标定位，复用特征匹配内核的简化入口；
//   angle_locate  —— 角度定位，ROI/基线 + 卡尺 + 直线拟合/角平分线。
//
// 两者都写入统一位姿总线 ctx["poses"] / ctx["lastPose"]，
// 可直接接位置修正（pose_align）和后续 ROI 跟随。

#include "measure_common.h"
#include "ops_match.h"
#include "ops_vision.h"
#include "pose_common.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace ops {

// ==================== 目标定位 ====================
// VM 高精度匹配/特征匹配的简化入口：底层仍是 FeatureMatchOp 的边缘特征
// 模板，不另写匹配算法。参数表裁剪为“模板 + 搜索区 + 分数/角度/尺度 + 判定”。
class TargetLocateOp : public FeatureMatchOp {
public:
    const OpInfo& info() const override {
        static OpInfo i = [] {
            FeatureMatchOp base;
            OpInfo x = base.info();
            x.op = "target_locate";
            x.title = "目标定位";
            x.category = "定位";

            // 高级匹配参数收进 feature_match，目标定位只保留定位主流程。
            const std::set<std::string> drop = {
                "minCoverage", "extendThreshold", "mmPerPixel",
                "minChain", "chainMode", "noise", "mask", "roiMask",
                "calib", "timeout", "lineWidth", "pointsWidth"
            };
            std::vector<ParamDef> keep;
            keep.reserve(x.params.size());
            for (auto& p : x.params) {
                if (drop.count(p.key)) continue;
                if (p.key == "expectedCount") p.def = 1;
                else if (p.key == "judgeEnable") p.def = true;
                else if (p.key == "judgeField") p.def = "count";
                else if (p.key == "judgeOp") p.def = "ge";
                else if (p.key == "judgeLow") p.def = 1.0;
                else if (p.key == "judgeHigh") p.def = 1.0;
                keep.push_back(p);
            }
            x.params = std::move(keep);
            return x;
        }();
        return i;
    }

    void setParams(const json& p) override {
        json q = p;
        auto setDefault = [&](const char* key, const json& value) {
            if (!q.contains(key)) q[key] = value;
        };
        setDefault("expectedCount", 1);
        setDefault("judgeEnable", true);
        setDefault("judgeField", "count");
        setDefault("judgeOp", "ge");
        setDefault("judgeLow", 1.0);
        setDefault("judgeHigh", 1.0);
        FeatureMatchOp::setParams(q);
    }
};

// ==================== 角度定位 ====================
// VM 直线查找/角平分线的自助式版本：不依赖上游直线节点。
// 沿基线均匀放置卡尺 → 垂直扫描提取亚像素边缘 → 选边缘 → 鲁棒拟合直线
// → 单线角度 / 双线夹角 / 角平分线 → 原点位姿。
class AngleLocateOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"angle_locate", "角度定位", "定位",
                        {mkEnum("mode", "定位模式", {"single", "two_line"}, "single", true),
                         mkEnum("searchMode", "搜索方式",
                                {"caliper", "auto", "circle"}, "caliper", true),
                         mkInt("autoMinLengthPx", "自动最小线长 px", 20, 4000, 120,
                               "int", "slider", true),
                         mkInt("autoHoughThreshold", "自动霍夫阈值", 5, 255, 60),
                         mkInt("autoMaxGapPx", "自动断裂容忍 px", 0, 100, 8),
                         mkInt("circleParam1", "圆 Canny 阈值", 1, 255, 100,
                               "int", "slider", true),
                         mkInt("circleParam2", "圆累加阈值", 1, 255, 30),
                         mkInt("circleMinRadius", "最小圆半径 px", 1, 2000, 10),
                         mkInt("circleMaxRadius", "最大圆半径 px", 2, 4000, 200),
                         mkInt("circleMinDist", "圆心最小间距 px", 2, 2000, 40),
                         mkFloat("x1Pct", "基线 A 起点 X %", 0.0, 100.0, 10.0, 1.0, true),
                         mkFloat("y1Pct", "基线 A 起点 Y %", 0.0, 100.0, 50.0, 1.0, true),
                         mkFloat("x2Pct", "基线 A 终点 X %", 0.0, 100.0, 90.0, 1.0, true),
                         mkFloat("y2Pct", "基线 A 终点 Y %", 0.0, 100.0, 50.0, 1.0, true),
                         mkFloat("x1PctB", "基线 B 起点 X %", 0.0, 100.0, 10.0, 1.0),
                         mkFloat("y1PctB", "基线 B 起点 Y %", 0.0, 100.0, 60.0, 1.0),
                         mkFloat("x2PctB", "基线 B 终点 X %", 0.0, 100.0, 90.0, 1.0),
                         mkFloat("y2PctB", "基线 B 终点 Y %", 0.0, 100.0, 60.0, 1.0),
                         mkInt("caliperCount", "卡尺数量", 2, 256, 16, "int", "slider", true),
                         mkInt("caliperLengthPx", "卡尺长度 px", 4, 2000, 40, "int", "slider", true),
                         mkInt("caliperWidth", "卡尺宽度 px", 1, 101, 3),
                         mkInt("filterSize", "滤波尺寸 px", 1, 31, 3),
                         mkFloat("scanAngle", "扫描方向 °（0=垂直基线）", -180.0, 180.0, 0.0, 1.0),
                         mkEnum("polarity", "边缘极性",
                                {"any", "darkToLight", "lightToDark"}, "any", true),
                         mkEnum("edgeSelect", "边缘选择",
                                {"strongest", "first", "last", "nearest"}, "strongest", true),
                         mkInt("edgeThreshold", "边缘阈值", 1, 255, 20, "int", "slider", true),
                         mkFloat("minEdgeScore", "最小边缘强度", 0.0, 255.0, 0.0, 1.0),
                         mkBool("subpixel", "亚像素", true),
                         mkEnum("fitMethod", "拟合方式", {"l2", "huber", "robust"}, "robust"),
                         mkFloat("maxResidualPx", "最大残差 px", 0.0, 100.0, 1.5, 0.1, true),
                         mkInt("minInliers", "最少内点", 3, 256, 6, "int", "slider", true),
                         mkBool("outlierReject", "剔除离群点", true),
                         mkEnum("outputMode", "输出角度",
                                {"lineA", "lineB", "included", "bisector"}, "lineA", true),
                         mkEnum("bisectorSide", "平分线取侧",
                                {"bright", "dark"}, "bright"),
                         mkEnum("angleRange", "角度范围",
                                {"signed", "unsigned", "360"}, "signed", true),
                         mkFloat("angleOffset", "角度补偿 °", -180.0, 180.0, 0.0, 1.0),
                         mkBool("direction", "反向", false),
                         mkEnum("originMode", "原点",
                                {"lineMidpoint", "intersection", "custom"}, "lineMidpoint"),
                         mkFloat("originX", "自定义原点 X %", 0.0, 100.0, 50.0, 1.0),
                         mkFloat("originY", "自定义原点 Y %", 0.0, 100.0, 50.0, 1.0),
                         mkInt("frameW", "参考框宽 px（0=图像宽）", 0, 8192, 0),
                         mkInt("frameH", "参考框高 px（0=图像高）", 0, 8192, 0),
                         judgeEnableParam(),
                         judgeFieldParam({"angle", "angle360", "includedAngle",
                                          "residual", "inliers"}, "angle"),
                         judgeOpParam("between"),
                         judgeLowParam(-180.0),
                         judgeHighParam(180.0),
                         mkBool("draw", "绘制", true)}};
        return i;
    }

    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "single");
        searchMode_ = pStr(p, "searchMode", "caliper");
        autoMinLength_ = pInt(p, "autoMinLengthPx", 120, 20, 4000);
        autoHoughThreshold_ = pInt(p, "autoHoughThreshold", 60, 5, 255);
        autoMaxGap_ = pInt(p, "autoMaxGapPx", 8, 0, 100);
        circleParam1_ = pInt(p, "circleParam1", 100, 1, 255);
        circleParam2_ = pInt(p, "circleParam2", 30, 1, 255);
        circleMinRadius_ = pInt(p, "circleMinRadius", 10, 1, 2000);
        circleMaxRadius_ = pInt(p, "circleMaxRadius", 200, 2, 4000);
        circleMinDist_ = pInt(p, "circleMinDist", 40, 2, 2000);
        x1_ = pNum(p, "x1Pct", 10.0, 0.0, 100.0);
        y1_ = pNum(p, "y1Pct", 50.0, 0.0, 100.0);
        x2_ = pNum(p, "x2Pct", 90.0, 0.0, 100.0);
        y2_ = pNum(p, "y2Pct", 50.0, 0.0, 100.0);
        x1B_ = pNum(p, "x1PctB", 10.0, 0.0, 100.0);
        y1B_ = pNum(p, "y1PctB", 60.0, 0.0, 100.0);
        x2B_ = pNum(p, "x2PctB", 90.0, 0.0, 100.0);
        y2B_ = pNum(p, "y2PctB", 60.0, 0.0, 100.0);
        caliperCount_ = pInt(p, "caliperCount", 16, 2, 256);
        caliperLength_ = pInt(p, "caliperLengthPx", 40, 4, 2000);
        caliperWidth_ = pInt(p, "caliperWidth", 3, 1, 101);
        filterSize_ = oddInt(pInt(p, "filterSize", 3, 1, 31), 1, 31);
        scanAngle_ = pNum(p, "scanAngle", 0.0, -180.0, 180.0);
        polarity_ = pStr(p, "polarity", "any");
        edgeSelect_ = pStr(p, "edgeSelect", "strongest");
        edgeThreshold_ = pInt(p, "edgeThreshold", 20, 1, 255);
        minEdgeScore_ = pNum(p, "minEdgeScore", 0.0, 0.0, 255.0);
        subpixel_ = pBool(p, "subpixel", true);
        fitMethod_ = pStr(p, "fitMethod", "robust");
        maxResidual_ = pNum(p, "maxResidualPx", 1.5, 0.0, 100.0);
        minInliers_ = pInt(p, "minInliers", 6, 3, 256);
        outlierReject_ = pBool(p, "outlierReject", true);
        outputMode_ = pStr(p, "outputMode", "lineA");
        bisectorSide_ = pStr(p, "bisectorSide", "bright");
        angleRange_ = pStr(p, "angleRange", "signed");
        angleOffset_ = pNum(p, "angleOffset", 0.0, -180.0, 180.0);
        direction_ = pBool(p, "direction", false);
        originMode_ = pStr(p, "originMode", "lineMidpoint");
        originX_ = pNum(p, "originX", 50.0, 0.0, 100.0);
        originY_ = pNum(p, "originY", 50.0, 0.0, 100.0);
        frameW_ = pInt(p, "frameW", 0, 0, 8192);
        frameH_ = pInt(p, "frameH", 0, 0, 8192);
        judgeEnable_ = pBool(p, "judgeEnable", false);
        judgeField_ = pStr(p, "judgeField", "angle");
        judgeOp_ = pStr(p, "judgeOp", "between");
        judgeLow_ = pNum(p, "judgeLow", -180.0, -1e9, 1e9);
        judgeHigh_ = pNum(p, "judgeHigh", 180.0, -1e9, 1e9);
        draw_ = pBool(p, "draw", true);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        json ctx = json::object();
        applyCtx(in, out, stats, ctx);
    }

    void applyCtx(const cv::Mat& in, cv::Mat& out, json& stats, json& ctx) override {
        const cv::Mat gray = asGray(in);
        if (searchMode_ == "circle") {
            applyCircleAngle(gray, in, out, stats, ctx);
            return;
        }
        const cv::Point2f a(in.cols * static_cast<float>(x1_ / 100.0),
                            in.rows * static_cast<float>(y1_ / 100.0));
        const cv::Point2f b(in.cols * static_cast<float>(x2_ / 100.0),
                            in.rows * static_cast<float>(y2_ / 100.0));
        const cv::Point2f aB(in.cols * static_cast<float>(x1B_ / 100.0),
                             in.rows * static_cast<float>(y1B_ / 100.0));
        const cv::Point2f bB(in.cols * static_cast<float>(x2B_ / 100.0),
                             in.rows * static_cast<float>(y2B_ / 100.0));

        FitLine lineA, lineB;
        std::string err;
        const bool autoMode = (searchMode_ == "auto");
        const bool twoLine = (mode_ == "two_line");
        if (autoMode) {
            if (twoLine) {
                if (!fitAutoTwoLines(gray, lineA, lineB, err)) {
                    fail(in, out, stats, "自动双线: " + err);
                    return;
                }
            } else if (!fitAutoLine(gray, lineA, err)) {
                fail(in, out, stats, "自动直线: " + err);
                return;
            }
        } else if (!fitFromBaseline(gray, a, b, lineA, err)) {
            fail(in, out, stats, "基线 A: " + err);
            return;
        }
        if (!autoMode && twoLine && !fitFromBaseline(gray, aB, bB, lineB, err)) {
            fail(in, out, stats, "基线 B: " + err);
            return;
        }

        cv::Point2f origin;
        bool hasIntersection = false;
        cv::Point2f intersection;
        if (twoLine) hasIntersection = intersectLines(lineA, lineB, intersection);

        const double angleA = lineA.angle;
        const double angleB = twoLine ? lineB.angle : angleA;
        const double included = twoLine
            ? std::abs(normalizePoseAngle(angleA - angleB)) : 0.0;
        double bisector = angleA;
        if (twoLine) {
            if (autoMode) {
                const cv::Point2f vertex = hasIntersection
                    ? intersection : (lineA.mid + lineB.mid) * 0.5f;
                bisector = insideBisector(gray, lineA, lineB, vertex);
            } else {
                bisector = bisectorAngle(lineA, lineB);
            }
        }

        std::string outMode = outputMode_;
        if (!twoLine) outMode = "lineA";
        double selected = angleA;
        if (outMode == "lineB") selected = angleB;
        else if (outMode == "included") selected = included;
        else if (outMode == "bisector") selected = bisector;

        if (direction_) selected += 180.0;
        selected = normalizePoseAngle(selected + angleOffset_);
        double angle360 = selected < 0.0 ? selected + 360.0 : selected;
        // 数值噪声会让 0° 变成 359.999°；在 0/360 边界吸附，保证初始读数就是 0。
        if (angle360 < 0.01 || angle360 > 359.99) angle360 = 0.0;
        const double display = (angleRange_ == "360")
            ? angle360
            : ((angleRange_ == "unsigned") ? normalizeAxisAngle(selected) : selected);

        if (originMode_ == "intersection" && twoLine && hasIntersection) {
            origin = intersection;
        } else if (originMode_ == "custom") {
            origin = cv::Point2f(in.cols * static_cast<float>(originX_ / 100.0),
                                 in.rows * static_cast<float>(originY_ / 100.0));
        } else {
            origin = lineA.mid;
        }

        const int pointsA = lineA.points;
        const int pointsB = twoLine ? lineB.points : 0;
        const int inliersA = lineA.inliers;
        const int inliersB = twoLine ? lineB.inliers : 0;
        const int totalPoints = pointsA + pointsB;
        const int totalInliers = inliersA + inliersB;
        const double rmsA = lineA.rms;
        const double rmsB = twoLine ? lineB.rms : 0.0;
        const double rms = std::max(rmsA, rmsB);
        const double scoreA = pointsA > 0 ? static_cast<double>(inliersA) / pointsA : 0.0;
        const double scoreB = pointsB > 0 ? static_cast<double>(inliersB) / pointsB : 1.0;
        const double score = std::min(scoreA, scoreB);

        const int frameW = frameW_ > 0 ? frameW_ : in.cols;
        const int frameH = frameH_ > 0 ? frameH_ : in.rows;
        const float modelX = frameW * 0.5f;
        const float modelY = frameH * 0.5f;

        json item = {
            {"index", 1},
            {"x", origin.x}, {"y", origin.y}, {"angle", selected},
            {"angle360", angle360},
            {"scaleX", 1.0}, {"scaleY", 1.0}, {"skew", 0.0},
            {"score", score}, {"tplW", frameW}, {"tplH", frameH},
            {"modelX", modelX}, {"modelY", modelY},
            {"angleA", angleA}, {"angleB", angleB},
            {"includedAngle", included}, {"bisectorAngle", bisector},
            {"rms", rms}, {"inliers", totalInliers}, {"points", totalPoints},
            {"lineA", lineJson(lineA)},
        };
        if (twoLine) item["lineB"] = lineJson(lineB);

        stats["mode"] = mode_;
        stats["searchMode"] = searchMode_;
        stats["angle"] = selected;
        stats["angle360"] = angle360;
        stats["angleDisplay"] = display;
        stats["angleSigned"] = normalizePoseAngle(selected);
        stats["angleUnsigned"] = normalizeAxisAngle(selected);
        stats["angleA"] = angleA;
        stats["angleB"] = angleB;
        stats["includedAngle"] = included;
        stats["bisectorAngle"] = bisector;
        stats["x"] = origin.x;
        stats["y"] = origin.y;
        stats["rms"] = rms;
        stats["rmsA"] = rmsA;
        stats["rmsB"] = rmsB;
        stats["inliers"] = totalInliers;
        stats["points"] = totalPoints;
        stats["inliersA"] = inliersA;
        stats["inliersB"] = inliersB;
        stats["pointsA"] = pointsA;
        stats["pointsB"] = pointsB;
        stats["score"] = score;
        stats["lineA"] = lineJson(lineA);
        if (twoLine) stats["lineB"] = lineJson(lineB);
        if (hasIntersection) {
            stats["intersectionX"] = intersection.x;
            stats["intersectionY"] = intersection.y;
        }
        stats["hit"] = true;

        double judgeVal = selected;
        if (judgeField_ == "angle360") judgeVal = angle360;
        else if (judgeField_ == "includedAngle") judgeVal = included;
        else if (judgeField_ == "residual") judgeVal = rms;
        else if (judgeField_ == "inliers") judgeVal = totalInliers;
        const bool ok = judgeValue(stats, judgeVal, judgeEnable_, judgeField_,
                                   judgeOp_, judgeLow_, judgeHigh_);
        stats["ok"] = ok;

        json items = json::array();
        items.push_back(item);
        publishPose(ctx, nodeId, items);

        if (!draw_) {
            out = in;
            return;
        }
        cv::Mat canvas = asBGR(in);
        if (!autoMode) drawBaseline(canvas, a, b, cv::Scalar(130, 130, 130));
        drawFit(canvas, lineA, cv::Scalar(0, 220, 80));
        if (twoLine) {
            drawBaseline(canvas, aB, bB, cv::Scalar(130, 130, 130));
            drawFit(canvas, lineB, cv::Scalar(255, 180, 60));
        }
        drawOrigin(canvas, origin, selected, stats);
        out = canvas;
    }

private:
    struct FitLine {
        cv::Point2f p1{0, 0}, p2{0, 0}, dir{1, 0}, mid{0, 0};
        double angle = 0.0;
        double rms = 0.0;
        int points = 0, inliers = 0;
        bool ok = false;
        std::vector<cv::Point2f> inlierPts;
    };

    void fail(const cv::Mat& in, cv::Mat& out, json& stats, const std::string& err) const {
        out = in;
        stats["error"] = err;
        stats["hit"] = false;
        stats["ok"] = false;
    }

    static int signOfPolarity(const std::string& polarity) {
        if (polarity == "darkToLight") return 1;
        if (polarity == "lightToDark") return -1;
        return 0;
    }

    static int pickEdge(const CaliperScan& scan, const std::string& mode,
                        int wantSign, double minScore) {
        int best = -1;
        for (int i = 0; i < static_cast<int>(scan.edges.size()); ++i) {
            const CaliperEdge& e = scan.edges[static_cast<size_t>(i)];
            if (wantSign != 0 && e.sign != wantSign) continue;
            if (e.strength < minScore) continue;
            if (best < 0) { best = i; continue; }
            const CaliperEdge& b = scan.edges[static_cast<size_t>(best)];
            bool take = false;
            if (mode == "first") take = e.pos < b.pos;
            else if (mode == "last") take = e.pos > b.pos;
            else if (mode == "nearest") {
                take = std::abs(e.pos - scan.len * 0.5f) <
                       std::abs(b.pos - scan.len * 0.5f);
            } else {
                take = e.strength > b.strength;
            }
            if (take) best = i;
        }
        return best;
    }

    static cv::Point2f angleDir(double deg) {
        const double r = deg * CV_PI / 180.0;
        return cv::Point2f(static_cast<float>(std::cos(r)),
                           static_cast<float>(std::sin(r)));
    }

    static bool fitPoints(const std::vector<cv::Point2f>& pts,
                          const cv::Point2f& baseDir,
                          const std::string& method, double maxResidual,
                          int minInliers, bool reject, FitLine& out,
                          std::string& err) {
        const int need = std::max(3, minInliers);
        if (static_cast<int>(pts.size()) < need) {
            err = "有效边缘点不足: " + std::to_string(pts.size()) +
                  " / " + std::to_string(need);
            return false;
        }
        std::vector<cv::Point2f> cur = pts;
        const int distType = (method == "huber") ? cv::DIST_HUBER : cv::DIST_L2;
        const double distParam = (method == "huber") ? 1.345 : 0.0;
        for (int iter = 0; iter < 4; ++iter) {
            if (static_cast<int>(cur.size()) < need) {
                err = "内点不足: " + std::to_string(cur.size()) +
                      " / " + std::to_string(need);
                return false;
            }
            cv::Vec4f line;
            cv::fitLine(cur, line, distType, distParam, 0.01, 0.01);
            cv::Point2f d(line[0], line[1]);
            const float n = std::hypot(d.x, d.y);
            if (n < 1e-6f) { err = "直线拟合失败"; return false; }
            d *= 1.0f / n;
            const cv::Point2f p0(line[2], line[3]);

            if (!reject) break;
            std::vector<double> res;
            res.reserve(cur.size());
            for (const auto& p : cur) {
                res.push_back(std::abs((p.x - p0.x) * d.y -
                                       (p.y - p0.y) * d.x));
            }
            double thr = maxResidual;
            if (thr <= 0.0) {
                std::vector<double> tmp = res;
                std::sort(tmp.begin(), tmp.end());
                const double med = tmp[tmp.size() / 2];
                thr = std::max(1.0, 3.0 * med);
            }
            std::vector<cv::Point2f> keep;
            for (size_t i = 0; i < cur.size(); ++i)
                if (res[i] <= thr) keep.push_back(cur[i]);
            if (keep.size() == cur.size()) break;
            if (static_cast<int>(keep.size()) < need) {
                err = "剔除离群点后内点不足: " + std::to_string(keep.size()) +
                      " / " + std::to_string(need);
                return false;
            }
            cur.swap(keep);
        }

        cv::Vec4f line;
        cv::fitLine(cur, line, distType, distParam, 0.01, 0.01);
        cv::Point2f d(line[0], line[1]);
        const float n = std::hypot(d.x, d.y);
        if (n < 1e-6f) { err = "直线拟合失败"; return false; }
        d *= 1.0f / n;
        const cv::Point2f p0(line[2], line[3]);
        if (d.dot(baseDir) < 0.0f) d = -d;

        double tmin = 1e30, tmax = -1e30;
        for (const auto& p : cur) {
            const double t = (p - p0).dot(d);
            tmin = std::min(tmin, t);
            tmax = std::max(tmax, t);
        }
        if (tmax - tmin < 2.0) {
            err = "拟合直线长度不足";
            return false;
        }

        double sumsq = 0.0;
        for (const auto& p : cur) {
            const double dist = (p.x - p0.x) * d.y - (p.y - p0.y) * d.x;
            sumsq += dist * dist;
        }
        out.p1 = p0 + d * static_cast<float>(tmin);
        out.p2 = p0 + d * static_cast<float>(tmax);
        out.dir = d;
        out.mid = (out.p1 + out.p2) * 0.5f;
        out.angle = std::atan2(d.y, d.x) * 180.0 / CV_PI;
        out.rms = std::sqrt(sumsq / static_cast<double>(cur.size()));
        out.points = static_cast<int>(pts.size());
        out.inliers = static_cast<int>(cur.size());
        out.inlierPts = cur;
        out.ok = true;
        return true;
    }

    // 自动搜索：Canny + HoughLinesP 找最长直线，再用卡尺沿法线精修。
    // 用边缘亮侧定向：让亮侧始终位于拟合方向的 +90°，从而得到 0~360° 有向角。
    static void orientToBright(const cv::Mat& gray, FitLine& l) {
        cv::Point2f n(-l.dir.y, l.dir.x);
        float vPlus = 0, vMinus = 0;
        const bool okPlus = bilinearGray(gray, l.mid + n * 6.0f, vPlus);
        const bool okMinus = bilinearGray(gray, l.mid - n * 6.0f, vMinus);
        if (okPlus && okMinus && vMinus > vPlus + 1.0f) {
            l.dir = -l.dir;
            std::swap(l.p1, l.p2);
        }
        l.angle = std::atan2(l.dir.y, l.dir.x) * 180.0 / CV_PI;
    }

    bool houghSegments(const cv::Mat& gray, std::vector<cv::Vec4i>& lines,
                       int threshold, int minLength) const {
        cv::Mat edges;
        const int high = std::clamp(edgeThreshold_, 10, 255);
        cv::Canny(gray, edges, std::max(5, high / 2), high, 3);
        cv::HoughLinesP(edges, lines, 1.0, CV_PI / 180.0,
                        threshold, minLength, autoMaxGap_);
        return !lines.empty();
    }

    bool houghSegments(const cv::Mat& gray, std::vector<cv::Vec4i>& lines) const {
        return houghSegments(gray, lines, autoHoughThreshold_, autoMinLength_);
    }

    static double segmentLength(const cv::Vec4i& l) {
        return std::hypot(l[2] - l[0], l[3] - l[1]);
    }

    static cv::Point2f unitVec(cv::Point2f v) {
        const float n = std::hypot(v.x, v.y);
        return n > 1e-6f ? v * (1.0f / n) : cv::Point2f(1.0f, 0.0f);
    }

    // Hough 直线端点 → 多卡尺精修 → 鲁棒拟合。失败时回退到 Hough 端点。
    bool refineSegment(const cv::Mat& gray, const cv::Point2f& a,
                       const cv::Point2f& b, FitLine& out, std::string& err) const {
        const cv::Point2f delta = b - a;
        const float len = std::hypot(delta.x, delta.y);
        if (len < 10.0f) { err = "直线太短"; return false; }
        const cv::Point2f baseUnit = delta * (1.0f / len);
        const cv::Point2f normal(-baseUnit.y, baseUnit.x);
        const float half = static_cast<float>(caliperLength_) * 0.5f;
        const int wantSign = signOfPolarity(polarity_);
        const int n = std::max(6, caliperCount_);
        std::vector<cv::Point2f> pts;
        pts.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const float t = (static_cast<float>(i) + 0.5f) / static_cast<float>(n);
            const cv::Point2f center = a + delta * t;
            const CaliperScan scan = scanCaliper(
                gray, center - normal * half, center + normal * half,
                caliperWidth_, filterSize_, edgeThreshold_, subpixel_);
            const int pick = pickEdge(scan, edgeSelect_, wantSign, minEdgeScore_);
            if (pick >= 0) pts.push_back(scan.edges[static_cast<size_t>(pick)].pt);
        }
        bool ok = false;
        if (static_cast<int>(pts.size()) >= std::max(3, minInliers_)) {
            ok = fitPoints(pts, baseUnit, fitMethod_, maxResidual_, minInliers_,
                           outlierReject_, out, err);
        }
        if (!ok) {
            out.p1 = a;
            out.p2 = b;
            out.dir = baseUnit;
            out.mid = (a + b) * 0.5f;
            out.angle = std::atan2(baseUnit.y, baseUnit.x) * 180.0 / CV_PI;
            out.rms = 0.0;
            out.points = 2;
            out.inliers = 2;
            out.inlierPts = {a, b};
            out.ok = true;
            err.clear();
        }
        return true;
    }

    bool fitAutoLine(const cv::Mat& gray, FitLine& out, std::string& err) const {
        std::vector<cv::Vec4i> lines;
        if (!houghSegments(gray, lines)) { err = "未找到直线"; return false; }
        int best = -1;
        double bestLen = -1.0;
        for (int i = 0; i < static_cast<int>(lines.size()); ++i) {
            const double len = segmentLength(lines[i]);
            if (len > bestLen) { bestLen = len; best = i; }
        }
        if (best < 0 || bestLen < 10.0) { err = "直线太短"; return false; }
        const cv::Point2f a(static_cast<float>(lines[best][0]),
                            static_cast<float>(lines[best][1]));
        const cv::Point2f b(static_cast<float>(lines[best][2]),
                            static_cast<float>(lines[best][3]));
        if (!refineSegment(gray, a, b, out, err)) return false;
        orientToBright(gray, out);
        return true;
    }

    // 自动双线：最长线 + 与其夹角至少 15° 的最长线；用于角平分线场景。
    bool fitAutoTwoLines(const cv::Mat& gray, FitLine& aLine, FitLine& bLine,
                         std::string& err) const {
        std::vector<cv::Vec4i> lines;
        int ia = -1, ib = -1;
        auto pickPair = [&]() -> bool {
            ia = ib = -1;
            double lenA = -1.0;
            for (int i = 0; i < static_cast<int>(lines.size()); ++i) {
                const double len = segmentLength(lines[i]);
                if (len > lenA) { lenA = len; ia = i; }
            }
            if (ia < 0) return false;
            const double angA = normalizeAxisAngle(
                std::atan2(lines[ia][3] - lines[ia][1],
                           lines[ia][2] - lines[ia][0]) * 180.0 / CV_PI);
            double lenB = -1.0;
            for (int i = 0; i < static_cast<int>(lines.size()); ++i) {
                if (i == ia) continue;
                const double len = segmentLength(lines[i]);
                if (len < 20.0) continue;
                const double ang = normalizeAxisAngle(
                    std::atan2(lines[i][3] - lines[i][1],
                               lines[i][2] - lines[i][0]) * 180.0 / CV_PI);
                double diff = std::abs(normalizeAxisAngle(angA - ang));
                diff = std::min(diff, 180.0 - diff);
                if (diff < 15.0) continue;
                if (len > lenB) { lenB = len; ib = i; }
            }
            return ib >= 0;
        };

        if (!houghSegments(gray, lines) || !pickPair()) {
            // 接近水平/垂直时一条边可能只是弱响应；降低阈值/线长再试一次。
            lines.clear();
            if (!houghSegments(gray, lines,
                               std::max(5, autoHoughThreshold_ * 2 / 3),
                               std::max(20, autoMinLength_ * 2 / 3)) ||
                !pickPair()) {
                err = "未找到第二条不同方向的直线";
                return false;
            }
        }
        const cv::Point2f a1(static_cast<float>(lines[ia][0]),
                             static_cast<float>(lines[ia][1]));
        const cv::Point2f a2(static_cast<float>(lines[ia][2]),
                             static_cast<float>(lines[ia][3]));
        const cv::Point2f b1(static_cast<float>(lines[ib][0]),
                             static_cast<float>(lines[ib][1]));
        const cv::Point2f b2(static_cast<float>(lines[ib][2]),
                             static_cast<float>(lines[ib][3]));
        if (!refineSegment(gray, a1, a2, aLine, err)) return false;
        if (!refineSegment(gray, b1, b2, bLine, err)) return false;
        orientToBright(gray, aLine);
        orientToBright(gray, bLine);
        return true;
    }

    // 在两条线的两个角平分线中，选指向亮侧/暗侧的那一条；返回 0~360 有向角。
    double insideBisector(const cv::Mat& gray, const FitLine& a, const FitLine& b,
                          const cv::Point2f& vertex) const {
        const cv::Point2f da = unitVec(a.dir);
        const cv::Point2f db = unitVec(b.dir);
        cv::Point2f c1 = unitVec(da + db);
        cv::Point2f c2 = unitVec(da - db);
        if (std::hypot(da.x + db.x, da.y + db.y) < 1e-4f ||
            std::hypot(da.x - db.x, da.y - db.y) < 1e-4f) {
            c1 = unitVec(cv::Point2f(-da.y, da.x));
            c2 = cv::Point2f(-c1.x, -c1.y);
        }
        // 平分线是一条直线，有 ± 两个方向；四条候选里只有一条真正指向
        // 亮区/暗区内部。逐条采样，选最亮/最暗的方向，避免 180° 选反。
        const bool wantDark = (bisectorSide_ == "dark");
        const std::vector<cv::Point2f> candidates = {
            c1, cv::Point2f(-c1.x, -c1.y), c2, cv::Point2f(-c2.x, -c2.y)};
        cv::Point2f best = c1;
        float bestValue = wantDark ? 1e9f : -1e9f;
        bool found = false;
        for (const auto& c : candidates) {
            float v = 0.0f;
            if (!bilinearGray(gray, vertex + c * 30.0f, v)) continue;
            if (!found || (wantDark ? v < bestValue : v > bestValue)) {
                best = c;
                bestValue = v;
                found = true;
            }
        }
        return std::atan2(best.y, best.x) * 180.0 / CV_PI;
    }

    bool fitFromBaseline(const cv::Mat& gray, const cv::Point2f& a,
                         const cv::Point2f& b, FitLine& out,
                         std::string& err) const {
        const cv::Point2f delta = b - a;
        const float span = std::hypot(delta.x, delta.y);
        if (span < 4.0f) { err = "基线太短"; return false; }
        const cv::Point2f baseUnit = delta * (1.0f / span);
        cv::Point2f normal(-baseUnit.y, baseUnit.x);
        const double rad = scanAngle_ * CV_PI / 180.0;
        cv::Point2f scanDir(
            static_cast<float>(normal.x * std::cos(rad) - normal.y * std::sin(rad)),
            static_cast<float>(normal.x * std::sin(rad) + normal.y * std::cos(rad)));
        const float half = static_cast<float>(caliperLength_) * 0.5f;
        const int wantSign = signOfPolarity(polarity_);

        std::vector<cv::Point2f> pts;
        for (int i = 0; i < caliperCount_; ++i) {
            const float t = (static_cast<float>(i) + 0.5f) /
                            static_cast<float>(caliperCount_);
            const cv::Point2f center = a + delta * t;
            const CaliperScan scan = scanCaliper(
                gray, center - scanDir * half, center + scanDir * half,
                caliperWidth_, filterSize_, edgeThreshold_, subpixel_);
            const int pick = pickEdge(scan, edgeSelect_, wantSign, minEdgeScore_);
            if (pick >= 0) pts.push_back(scan.edges[static_cast<size_t>(pick)].pt);
        }
        return fitPoints(pts, baseUnit, fitMethod_, maxResidual_, minInliers_,
                         outlierReject_, out, err);
    }

    static bool intersectLines(const FitLine& a, const FitLine& b, cv::Point2f& out) {
        const double den = a.dir.x * b.dir.y - a.dir.y * b.dir.x;
        if (std::abs(den) < 1e-6) return false;
        const cv::Point2f delta = b.p1 - a.p1;
        const double t = (delta.x * b.dir.y - delta.y * b.dir.x) / den;
        out = a.p1 + a.dir * static_cast<float>(t);
        return true;
    }

    static double bisectorAngle(const FitLine& a, const FitLine& b) {
        cv::Point2f da = a.dir;
        cv::Point2f db = b.dir;
        if (da.dot(db) < 0.0f) db = -db;
        cv::Point2f d = da + db;
        const float n = std::hypot(d.x, d.y);
        if (n < 1e-4f) d = cv::Point2f(-da.y, da.x);
        else d *= 1.0f / n;
        return std::atan2(d.y, d.x) * 180.0 / CV_PI;
    }

    static json lineJson(const FitLine& l) {
        return {{"x1", l.p1.x}, {"y1", l.p1.y},
                {"x2", l.p2.x}, {"y2", l.p2.y},
                {"angle", l.angle}, {"rms", l.rms},
                {"points", l.points}, {"inliers", l.inliers}};
    }

    static void drawBaseline(cv::Mat& canvas, const cv::Point2f& a,
                             const cv::Point2f& b, const cv::Scalar& color) {
        cv::line(canvas, a, b, color, 1, cv::LINE_AA);
    }

    static void drawFit(cv::Mat& canvas, const FitLine& l, const cv::Scalar& color) {
        if (!l.ok) return;
        const int thick = canvas.cols >= 1000 ? 3 : 2;
        cv::line(canvas, l.p1, l.p2, color, thick, cv::LINE_AA);
        const int radius = canvas.cols >= 1000 ? 3 : 2;
        for (const auto& p : l.inlierPts)
            cv::circle(canvas, p, radius, cv::Scalar(0, 165, 255), -1, cv::LINE_AA);
    }

    static void drawBadge(cv::Mat& canvas, const std::string& text, double scale) {
        int baseline = 0;
        const cv::Size sz = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX,
                                            scale, 2, &baseline);
        cv::Rect box(12, 12, sz.width + 18, sz.height + baseline + 14);
        box &= cv::Rect(0, 0, canvas.cols, canvas.rows);
        if (box.width < 4 || box.height < 4) return;
        cv::rectangle(canvas, box, cv::Scalar(18, 18, 18), cv::FILLED);
        cv::rectangle(canvas, box, cv::Scalar(0, 180, 80), 1, cv::LINE_AA);
        cv::putText(canvas, text,
                    cv::Point(box.x + 8, box.y + sz.height + 6),
                    cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(0, 255, 0),
                    2, cv::LINE_AA);
    }

    void drawOrigin(cv::Mat& canvas, const cv::Point2f& origin, double angle,
                    const json& stats) const {
        const cv::Scalar green(0, 255, 0);
        cv::drawMarker(canvas, origin, green, cv::MARKER_CROSS, 20, 2, cv::LINE_AA);
        const float arrowLen = canvas.cols >= 1000 ? 70.0f : 48.0f;
        const cv::Point2f d = angleDir(angle) * arrowLen;
        cv::arrowedLine(canvas, origin, origin + d, green,
                        3, cv::LINE_AA, 0, 0.28);
        const double shown = stats.value("angleDisplay", angle);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << shown
            << "deg   RMS " << stats.value("rms", 0.0) << "px"
            << "   N " << stats.value("inliers", 0) << "/"
            << stats.value("points", 0);
        const double scale = std::clamp(canvas.cols / 1200.0, 0.9, 1.5);
        drawBadge(canvas, oss.str(), scale);
    }

    // 径向卡尺精修圆心/半径：Hough 只给初始值，这里把精度提到亚像素。
    bool refineCircle(const cv::Mat& gray, const cv::Point2f& c0, float r0,
                      cv::Point2f& c, float& r) const {
        c = c0;
        r = r0;
        for (int iter = 0; iter < 2; ++iter) {
            std::vector<cv::Point2f> pts;
            constexpr int N = 72;
            const float half = 12.0f;
            for (int i = 0; i < N; ++i) {
                const double a = 2.0 * CV_PI * i / N;
                const cv::Point2f dir(static_cast<float>(std::cos(a)),
                                      static_cast<float>(std::sin(a)));
                const CaliperScan scan = scanCaliper(
                    gray, c + dir * (r - half), c + dir * (r + half),
                    std::max(1, caliperWidth_), 3, 20, true);
                if (scan.edges.empty()) continue;
                int best = 0;
                for (int k = 1; k < static_cast<int>(scan.edges.size()); ++k) {
                    if (std::abs(scan.edges[k].pos - scan.len * 0.5f) <
                        std::abs(scan.edges[best].pos - scan.len * 0.5f)) {
                        best = k;
                    }
                }
                pts.push_back(scan.edges[static_cast<size_t>(best)].pt);
            }
            if (pts.size() < 12) return false;
            // 代数圆拟合：x²+y² = 2cx·x + 2cy·y + (r²-cx²-cy²)
            cv::Mat A(static_cast<int>(pts.size()), 3, CV_64F);
            cv::Mat b(static_cast<int>(pts.size()), 1, CV_64F);
            for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
                const double x = pts[static_cast<size_t>(i)].x;
                const double y = pts[static_cast<size_t>(i)].y;
                A.at<double>(i, 0) = 2.0 * x;
                A.at<double>(i, 1) = 2.0 * y;
                A.at<double>(i, 2) = 1.0;
                b.at<double>(i, 0) = x * x + y * y;
            }
            cv::Mat sol;
            if (!cv::solve(A, b, sol, cv::DECOMP_SVD)) return false;
            const double cx = sol.at<double>(0);
            const double cy = sol.at<double>(1);
            const double rr2 = sol.at<double>(2) + cx * cx + cy * cy;
            if (!std::isfinite(rr2) || rr2 <= 0.0) return false;
            c = cv::Point2f(static_cast<float>(cx), static_cast<float>(cy));
            r = static_cast<float>(std::sqrt(rr2));
        }
        return std::isfinite(c.x) && std::isfinite(c.y) && r > 1.0f;
    }

    // ---------- 圆角度标定：大圆→小圆 的圆心向量定义 0~360° ----------
    void applyCircleAngle(const cv::Mat& gray, const cv::Mat& in, cv::Mat& out,
                          json& stats, json& ctx) {
        std::vector<cv::Vec3f> circles;
        cv::HoughCircles(gray, circles, cv::HOUGH_GRADIENT, 1.2,
                         std::max(2, circleMinDist_), std::max(1, circleParam1_),
                         std::max(1, circleParam2_), circleMinRadius_,
                         circleMaxRadius_);
        if (circles.size() < 2) {
            fail(in, out, stats, "检测到的圆不足 2 个: " +
                                 std::to_string(circles.size()));
            return;
        }
        std::sort(circles.begin(), circles.end(),
                  [](const cv::Vec3f& a, const cv::Vec3f& b) { return a[2] > b[2]; });
        const cv::Vec3f A = circles[0];
        cv::Vec3f B;
        bool found = false;
        for (size_t i = 1; i < circles.size(); ++i) {
            const float d = std::hypot(circles[i][0] - A[0], circles[i][1] - A[1]);
            // 选一个明显更小、且圆心分开的圆，避免同一圆被重复检测。
            if (d > std::max(2.0f, circleMinDist_ * 0.5f) &&
                circles[i][2] < A[2] * 0.9f) {
                B = circles[i];
                found = true;
                break;
            }
        }
        if (!found) {
            fail(in, out, stats, "未找到与最大圆区分开的第二个圆");
            return;
        }
        cv::Point2f ca(A[0], A[1]);
        cv::Point2f cb(B[0], B[1]);
        float ra = A[2], rb = B[2];
        cv::Point2f rca, rcb;
        float rra = ra, rrb = rb;
        if (refineCircle(gray, ca, ra, rca, rra)) { ca = rca; ra = rra; }
        if (refineCircle(gray, cb, rb, rcb, rrb)) { cb = rcb; rb = rrb; }
        const double vx = cb.x - ca.x;
        const double vy = cb.y - ca.y;
        if (std::hypot(vx, vy) < 1.0) {
            fail(in, out, stats, "两圆圆心太近");
            return;
        }
        double selected = std::atan2(vy, vx) * 180.0 / CV_PI;
        if (direction_) selected += 180.0;
        selected = normalizePoseAngle(selected + angleOffset_);
        double angle360 = selected < 0.0 ? selected + 360.0 : selected;
        if (angle360 < 0.01 || angle360 > 359.99) angle360 = 0.0;
        const double display = (angleRange_ == "360")
            ? angle360
            : ((angleRange_ == "unsigned") ? normalizeAxisAngle(selected) : selected);
        const cv::Point2f origin = (originMode_ == "custom")
            ? cv::Point2f(in.cols * static_cast<float>(originX_ / 100.0),
                          in.rows * static_cast<float>(originY_ / 100.0))
            : ca;
        const int frameW = frameW_ > 0 ? frameW_ : in.cols;
        const int frameH = frameH_ > 0 ? frameH_ : in.rows;
        const float modelX = frameW * 0.5f;
        const float modelY = frameH * 0.5f;
        const double score = 1.0;
        json circleA = {{"x", ca.x}, {"y", ca.y}, {"r", ra}};
        json circleB = {{"x", cb.x}, {"y", cb.y}, {"r", rb}};
        json all = json::array();
        for (const auto& c : circles)
            all.push_back({{"x", c[0]}, {"y", c[1]}, {"r", c[2]}});
        json item = {
            {"index", 1}, {"x", origin.x}, {"y", origin.y},
            {"angle", selected}, {"angle360", angle360},
            {"scaleX", 1.0}, {"scaleY", 1.0}, {"skew", 0.0},
            {"score", score}, {"tplW", frameW}, {"tplH", frameH},
            {"modelX", modelX}, {"modelY", modelY},
            {"angleA", selected}, {"angleB", selected},
            {"includedAngle", 0.0}, {"bisectorAngle", selected},
            {"rms", 0.0}, {"inliers", 2}, {"points", 2},
            {"circleA", circleA}, {"circleB", circleB}
        };
        stats["mode"] = mode_;
        stats["searchMode"] = searchMode_;
        stats["angle"] = selected;
        stats["angle360"] = angle360;
        stats["angleDisplay"] = display;
        stats["angleSigned"] = normalizePoseAngle(selected);
        stats["angleUnsigned"] = normalizeAxisAngle(selected);
        stats["angleA"] = selected;
        stats["angleB"] = selected;
        stats["includedAngle"] = 0.0;
        stats["bisectorAngle"] = selected;
        stats["x"] = origin.x;
        stats["y"] = origin.y;
        stats["rms"] = 0.0;
        stats["inliers"] = 2;
        stats["points"] = 2;
        stats["score"] = score;
        stats["circleA"] = circleA;
        stats["circleB"] = circleB;
        stats["circles"] = all;
        stats["hit"] = true;
        double judgeVal = selected;
        if (judgeField_ == "angle360") judgeVal = angle360;
        const bool ok = judgeValue(stats, judgeVal, judgeEnable_, judgeField_,
                                   judgeOp_, judgeLow_, judgeHigh_);
        stats["ok"] = ok;
        json items = json::array();
        items.push_back(item);
        publishPose(ctx, nodeId, items);

        if (!draw_) { out = in; return; }
        cv::Mat canvas = asBGR(in);
        const cv::Scalar green(0, 255, 0);
        cv::circle(canvas, ca, cvRound(ra), green, 2, cv::LINE_AA);
        cv::circle(canvas, cb, cvRound(rb), green, 2, cv::LINE_AA);
        cv::drawMarker(canvas, ca, green, cv::MARKER_CROSS, 20, 2, cv::LINE_AA);
        cv::drawMarker(canvas, cb, green, cv::MARKER_CROSS, 14, 2, cv::LINE_AA);
        cv::arrowedLine(canvas, ca, cb, green, 3, cv::LINE_AA, 0, 0.25);
        std::ostringstream oss;
        oss.setf(std::ios::fixed);
        oss.precision(2);
        oss << display << "deg   C2  R " << ra << "/" << rb;
        const double scale = std::clamp(canvas.cols / 1200.0, 0.9, 1.5);
        drawBadge(canvas, oss.str(), scale);
        out = canvas;
    }

    std::string mode_ = "single";
    std::string searchMode_ = "caliper";
    int autoMinLength_ = 120;
    int autoHoughThreshold_ = 60;
    int autoMaxGap_ = 8;
    int circleParam1_ = 100, circleParam2_ = 30;
    int circleMinRadius_ = 10, circleMaxRadius_ = 200, circleMinDist_ = 40;
    double x1_ = 10.0, y1_ = 50.0, x2_ = 90.0, y2_ = 50.0;
    double x1B_ = 10.0, y1B_ = 60.0, x2B_ = 90.0, y2B_ = 60.0;
    int caliperCount_ = 16, caliperLength_ = 40, caliperWidth_ = 3, filterSize_ = 3;
    double scanAngle_ = 0.0;
    std::string polarity_ = "any";
    std::string edgeSelect_ = "strongest";
    int edgeThreshold_ = 20;
    double minEdgeScore_ = 0.0;
    bool subpixel_ = true;
    std::string fitMethod_ = "robust";
    double maxResidual_ = 1.5;
    int minInliers_ = 6;
    bool outlierReject_ = true;
    std::string outputMode_ = "lineA";
    std::string bisectorSide_ = "bright";
    std::string angleRange_ = "signed";
    double angleOffset_ = 0.0;
    bool direction_ = false;
    std::string originMode_ = "lineMidpoint";
    double originX_ = 50.0, originY_ = 50.0;
    int frameW_ = 0, frameH_ = 0;
    bool judgeEnable_ = false;
    std::string judgeField_ = "angle";
    std::string judgeOp_ = "between";
    double judgeLow_ = -180.0, judgeHigh_ = 180.0;
    bool draw_ = true;
};

inline void registerLocateOps(Registry& r) {
    r.add("target_locate", [] { return std::make_unique<TargetLocateOp>(); });
    r.add("angle_locate", [] { return std::make_unique<AngleLocateOp>(); });
}

} // namespace ops
