#pragma once
#include "assets.h"
#include "ops_vision.h"
#include "param.h"
#include "pose_common.h"

#include <opencv2/geometry/2d.hpp>   // OpenCV 5: convexHull / minEnclosingCircle / fitEllipse
#include <opencv2/imgproc.hpp>

namespace ops {

// ==================== 形状分析 ====================

// 提取外轮廓（三种算子共用）
inline std::vector<std::vector<cv::Point>> shapeContours(const cv::Mat& gray,
                                                        const std::string& prep) {
    cv::Mat bin;
    if (prep == "canny") cv::Canny(gray, bin, 50, 150);
    else cv::threshold(gray, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    return contours;
}

// ---------- 凸包 ----------
class ConvexHullOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"convex_hull", "凸包", "形状",
                        {mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkInt("minArea", "最小面积", 0, 200000, 100, "int", "slider", true),
                         mkInt("maxCount", "最多绘制", 1, 200, 20)}};
        return i;
    }
    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 100, 0, 200000);
        maxCount_ = pInt(p, "maxCount", 20, 1, 200);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        cv::Mat canvas = asBGR(in);
        int drawn = 0;
        for (const auto& c : contours) {
            if (cv::contourArea(c) < minArea_) continue;
            if (drawn >= maxCount_) break;
            std::vector<cv::Point> hull;
            cv::convexHull(c, hull);
            cv::polylines(canvas, hull, true, accentColor(), 2, cv::LINE_AA);
            ++drawn;
        }
        out = canvas;
        stats["count"] = drawn;
    }
private:
    std::string prep_ = "otsu";
    int minArea_ = 100, maxCount_ = 20;
};

// ---------- 最小外接圆 ----------
class MinCircleOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"min_circle", "最小外接圆", "形状",
                        {mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkInt("minArea", "最小面积", 0, 200000, 100, "int", "slider", true),
                         mkInt("maxCount", "最多绘制", 1, 200, 20)}};
        return i;
    }
    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 100, 0, 200000);
        maxCount_ = pInt(p, "maxCount", 20, 1, 200);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        cv::Mat canvas = asBGR(in);
        int drawn = 0;
        double maxR = 0;
        std::vector<json> circleItems;
        for (const auto& c : contours) {
            if (cv::contourArea(c) < minArea_) continue;
            if (drawn >= maxCount_) break;
            cv::Point2f center;
            float radius = 0;
            cv::minEnclosingCircle(c, center, radius);
            maxR = std::max(maxR, static_cast<double>(radius));
            cv::circle(canvas, center, static_cast<int>(radius), accentColor(), 2, cv::LINE_AA);
            cv::circle(canvas, center, 2, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
            drawTag(canvas, cv::Point(static_cast<int>(center.x), static_cast<int>(center.y) - 6),
                    fmtNum(radius, 1));
            circleItems.push_back({{"cx", center.x}, {"cy", center.y}, {"r", radius}});
            ++drawn;
        }
        std::sort(circleItems.begin(), circleItems.end(),
                  [](const json& a, const json& b) {
                      return a.value("r", 0.0) > b.value("r", 0.0);
                  });
        for (size_t i = 0; i < circleItems.size(); ++i)
            circleItems[i]["index"] = static_cast<int>(i);
        out = canvas;
        stats["count"] = drawn;
        stats["maxRadius"] = maxR;
        stats["circles"] = std::move(circleItems);
    }
private:
    std::string prep_ = "otsu";
    int minArea_ = 100, maxCount_ = 20;
};

// ---------- 拟合椭圆 ----------
class FitEllipseOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"fit_ellipse", "拟合椭圆", "形状",
                        {mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkInt("minArea", "最小面积", 0, 200000, 200, "int", "slider", true),
                         mkInt("maxCount", "最多绘制", 1, 200, 20),
                         mkEnum("method", "算法", {"default", "ams", "direct"}, "default")}};
        return i;
    }
    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 200, 0, 200000);
        maxCount_ = pInt(p, "maxCount", 20, 1, 200);
        method_ = pStr(p, "method", "default");
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        cv::Mat canvas = asBGR(in);
        int drawn = 0;
        for (const auto& c : contours) {
            if (cv::contourArea(c) < minArea_) continue;
            if (c.size() < 5) continue;          // fitEllipse 至少需要 5 个点
            if (drawn >= maxCount_) break;
            cv::RotatedRect e = method_ == "ams"    ? cv::fitEllipseAMS(c)
                              : method_ == "direct" ? cv::fitEllipseDirect(c)
                                                    : cv::fitEllipse(c);
            cv::ellipse(canvas, e, accentColor(), 2, cv::LINE_AA);
            drawTag(canvas, cv::Point(static_cast<int>(e.center.x), static_cast<int>(e.center.y)),
                    fmtNum(e.size.width, 0) + "x" + fmtNum(e.size.height, 0));
            ++drawn;
        }
        out = canvas;
        stats["count"] = drawn;
    }
private:
    std::string prep_ = "otsu", method_ = "default";
    int minArea_ = 200, maxCount_ = 20;
};

// ---------- 最小外接矩形 ----------
class MinAreaRectOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"min_area_rect", "最小外接矩形", "形状",
                        {mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkInt("minArea", "最小面积", 0, 200000, 200, "int", "slider", true),
                         mkInt("maxCount", "最多绘制", 1, 200, 20),
                         mkBool("draw", "画框", true)}};
        return i;
    }
    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 200, 0, 200000);
        maxCount_ = pInt(p, "maxCount", 20, 1, 200);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        cv::Mat canvas = asBGR(in);
        json items = json::array();
        int n = 0;
        double maxArea = 0;
        for (const auto& c : contours) {
            const double area = cv::contourArea(c);
            if (area < minArea_) continue;
            if (n >= maxCount_) break;
            cv::RotatedRect rr = cv::minAreaRect(c);
            maxArea = std::max(maxArea, area);
            if (draw_) {
                cv::Point2f pts[4];
                rr.points(pts);
                for (int k = 0; k < 4; ++k)
                    cv::line(canvas, pts[k], pts[(k + 1) % 4], accentColor(), 2, cv::LINE_AA);
                drawTag(canvas,
                        cv::Point(static_cast<int>(rr.center.x), static_cast<int>(rr.center.y) - 8),
                        fmtNum(rr.size.width, 0) + "x" + fmtNum(rr.size.height, 0) +
                            "@" + fmtNum(rr.angle, 1));
            }
            items.push_back({{"cx", rr.center.x},       {"cy", rr.center.y},
                             {"w", rr.size.width},      {"h", rr.size.height},
                             {"angle", rr.angle},       {"area", area}});
            ++n;
        }
        out = canvas;
        stats["count"] = n;
        stats["maxArea"] = maxArea;
        if (n) stats["items"] = items;
    }
private:
    std::string prep_ = "otsu";
    int minArea_ = 200, maxCount_ = 20;
    bool draw_ = true;
};

// ---------- 多边形逼近 ----------
class ApproxPolyOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"approx_poly", "多边形逼近", "形状",
                        {mkFloat("epsilon", "逼近精度 %", 0.1, 20.0, 2.0, 0.1, true),
                         mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkInt("minArea", "最小面积", 0, 200000, 200),
                         mkInt("maxCount", "最多绘制", 1, 200, 20),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        epsilon_ = pNum(p, "epsilon", 2.0, 0.1, 20.0);
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 200, 0, 200000);
        maxCount_ = pInt(p, "maxCount", 20, 1, 200);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        cv::Mat canvas = asBGR(in);
        int n = 0, maxVerts = 0;
        for (const auto& c : contours) {
            if (cv::contourArea(c) < minArea_) continue;
            if (n >= maxCount_) break;
            const double peri = cv::arcLength(c, true);
            std::vector<cv::Point> poly;
            cv::approxPolyDP(c, poly, peri * epsilon_ / 100.0, true);
            maxVerts = std::max(maxVerts, static_cast<int>(poly.size()));
            if (draw_) {
                cv::polylines(canvas, poly, true, accentColor(), 2, cv::LINE_AA);
                for (const auto& pt : poly)
                    cv::circle(canvas, pt, 3, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
            }
            ++n;
        }
        out = canvas;
        stats["count"] = n;
        stats["maxVertices"] = maxVerts;
    }
private:
    std::string prep_ = "otsu";
    double epsilon_ = 2.0;
    int minArea_ = 200, maxCount_ = 20;
    bool draw_ = true;
};

// ---------- 矩特征 ----------
class MomentsOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"moments_feat", "矩特征", "形状",
                        {mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkInt("minArea", "最小面积", 0, 200000, 500, "int", "slider", true),
                         mkInt("maxCount", "最多绘制", 1, 50, 5),
                         mkBool("draw", "标注质心", true)}};
        return i;
    }
    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 500, 0, 200000);
        maxCount_ = pInt(p, "maxCount", 5, 1, 50);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        cv::Mat canvas = asBGR(in);
        json items = json::array();
        int n = 0;
        for (const auto& c : contours) {
            if (cv::contourArea(c) < minArea_) continue;
            if (n >= maxCount_) break;
            cv::Moments m = cv::moments(c);
            if (m.m00 == 0) continue;
            const double cx = m.m10 / m.m00, cy = m.m01 / m.m00;
            const double angle = 0.5 * std::atan2(2 * m.mu11, m.mu20 - m.mu02) * 180.0 / CV_PI;
            double hu[7] = {0};
            cv::HuMoments(m, hu);
            if (draw_) {
                cv::circle(canvas, cv::Point(static_cast<int>(cx), static_cast<int>(cy)), 4,
                           cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
                drawTag(canvas, cv::Point(static_cast<int>(cx) + 6, static_cast<int>(cy) - 6),
                        fmtNum(angle, 1) + "deg");
            }
            items.push_back({{"cx", cx}, {"cy", cy}, {"angle", angle},
                             {"area", m.m00}, {"hu1", hu[0]}, {"hu2", hu[1]}});
            ++n;
        }
        out = canvas;
        stats["count"] = n;
        if (n) stats["items"] = items;
    }
private:
    std::string prep_ = "otsu";
    int minArea_ = 500, maxCount_ = 5;
    bool draw_ = true;
};

// ---------- 形状匹配（与模板轮廓比 Hu 矩） ----------
class ShapeMatchOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"shape_match", "形状匹配", "匹配",
                        {assetParam(),
                         mkEnum("method", "匹配方法", {"hu1", "hu2", "hu3"}, "hu1", true),
                         mkFloat("minScore", "最小形状分数", 0.0, 1.0, 0.0, 0.01, true),
                         mkFloat("limit", "相似距离阈值（兼容）", 0.0, 1.0, 0.2, 0.01),
                         mkEnum("prep", "输入预处理", {"otsu", "canny"}, "otsu"),
                         mkInt("minArea", "最小面积", 0, 200000, 300, "int", "slider", true),
                         mkInt("maxArea", "最大面积（0=不限）", 0, 2000000, 0),
                         mkInt("roiX", "ROI X %", 0, 99, 0),
                         mkInt("roiY", "ROI Y %", 0, 99, 0),
                         mkInt("roiW", "ROI 宽 %", 1, 100, 100),
                         mkInt("roiH", "ROI 高 %", 1, 100, 100),
                         mkFloat("angleMin", "起始角度", -180.0, 180.0, -180.0, 1.0),
                         mkFloat("angleMax", "结束角度", -180.0, 180.0, 180.0, 1.0),
                         mkFloat("scaleMin", "最小尺度", 0.1, 10.0, 0.5, 0.01),
                         mkFloat("scaleMax", "最大尺度", 0.1, 10.0, 2.0, 0.01),
                         mkInt("maxCount", "最多匹配数", 1, 100, 10, "int", "slider", true),
                         mkInt("overlap", "最大重叠率", 0, 100, 30),
                         mkEnum("sort", "排序", {"score", "x", "y", "xy"}, "score"),
                         mkInt("expectedCount", "期望个数（0=不判定）", 0, 1000, 0),
                         judgeEnableParam(),
                         judgeFieldParam({"count", "bestScore"}, "count"),
                         judgeOpParam("ge"),
                         judgeLowParam(1.0),
                         judgeHighParam(1.0),
                         mkBool("draw", "绘制结果", true),
                         mkBool("drawAngle", "绘制角度", true),
                         mkBool("drawIndex", "绘制序号", true)}};
        return i;
    }
    void setParams(const json& p) override {
        assetId_ = pStr(p, "asset", "");
        method_ = pStr(p, "method", "hu1");
        minScore_ = pNum(p, "minScore", 0.0, 0.0, 1.0);
        limit_ = pNum(p, "limit", 0.2, 0.0, 1.0);
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 300, 0, 200000);
        maxArea_ = pInt(p, "maxArea", 0, 0, 2000000);
        roiX_ = pInt(p, "roiX", 0, 0, 99);
        roiY_ = pInt(p, "roiY", 0, 0, 99);
        roiW_ = pInt(p, "roiW", 100, 1, 100);
        roiH_ = pInt(p, "roiH", 100, 1, 100);
        angleMin_ = pNum(p, "angleMin", -180.0, -180.0, 180.0);
        angleMax_ = pNum(p, "angleMax", 180.0, -180.0, 180.0);
        scaleMin_ = pNum(p, "scaleMin", 0.5, 0.1, 10.0);
        scaleMax_ = pNum(p, "scaleMax", 2.0, 0.1, 10.0);
        maxCount_ = pInt(p, "maxCount", 10, 1, 100);
        overlap_ = pInt(p, "overlap", 30, 0, 100);
        sort_ = pStr(p, "sort", "score");
        expectedCount_ = pInt(p, "expectedCount", 0, 0, 1000);
        judgeEnable_ = pBool(p, "judgeEnable", false);
        judgeField_ = pStr(p, "judgeField", "count");
        judgeOp_ = pStr(p, "judgeOp", "ge");
        judgeLow_ = pNum(p, "judgeLow", 1.0, -1e9, 1e9);
        judgeHigh_ = pNum(p, "judgeHigh", 1.0, -1e9, 1e9);
        draw_ = pBool(p, "draw", true);
        drawAngle_ = pBool(p, "drawAngle", true);
        drawIndex_ = pBool(p, "drawIndex", true);
    }

    struct Candidate {
        double score = 0.0, distance = 0.0;
        double angle = 0.0, scale = 1.0, area = 0.0;
        cv::Point2f center;
        cv::Rect2f bbox;
        cv::RotatedRect rr;
        std::vector<cv::Point> contour;
    };

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat tpl = AssetStore::instance().image(assetId_);
        if (tpl.empty()) {
            out = in;
            stats["error"] = "模板缺失: " + assetId_;
            stats["ok"] = false;
            stats["hit"] = false;
            return;
        }
        auto refs = shapeContours(asGray(tpl), "otsu");
        if (refs.empty()) {
            out = in;
            stats["error"] = "模板中未找到轮廓";
            stats["ok"] = false;
            stats["hit"] = false;
            return;
        }
        const std::vector<cv::Point>* ref = &refs[0];
        for (const auto& c : refs)
            if (cv::contourArea(c) > cv::contourArea(*ref)) ref = &c;
        const double refArea = std::max(1.0, cv::contourArea(*ref));

        const int method = method_ == "hu2" ? cv::CONTOURS_MATCH_I2
                         : method_ == "hu3" ? cv::CONTOURS_MATCH_I3
                                            : cv::CONTOURS_MATCH_I1;
        const RoiRect roi = percentRoi(in, roiX_, roiY_, roiW_, roiH_);
        const cv::Mat roiGray = asGray(in)(roi.box).clone();
        auto contours = shapeContours(roiGray, prep_);

        std::vector<Candidate> candidates;
        for (const auto& c : contours) {
            const double area = cv::contourArea(c);
            if (area < minArea_) continue;
            if (maxArea_ > 0 && area > maxArea_) continue;
            const double distance = cv::matchShapes(*ref, c, method, 0);
            const double score = 1.0 / (1.0 + std::max(0.0, distance));
            if (minScore_ > 0.0) {
                if (score < minScore_) continue;
            } else if (limit_ > 0.0 && distance > limit_) {
                continue;
            }
            const cv::Rect box = cv::boundingRect(c);
            cv::Moments mo = cv::moments(c);
            const cv::Point2f center = mo.m00 > 1e-9
                ? cv::Point2f(static_cast<float>(mo.m10 / mo.m00 + roi.box.x),
                              static_cast<float>(mo.m01 / mo.m00 + roi.box.y))
                : cv::Point2f(static_cast<float>(box.x + box.width * 0.5 + roi.box.x),
                              static_cast<float>(box.y + box.height * 0.5 + roi.box.y));
            const cv::RotatedRect rr = cv::minAreaRect(c);
            const double angle = normalizeAngle(rr.angle);
            const double scale = std::sqrt(area / refArea);
            if (!angleAllowed(angle) || scale < scaleMin_ || scale > scaleMax_) continue;
            Candidate cd;
            cd.score = score; cd.distance = distance;
            cd.angle = angle; cd.scale = scale; cd.area = area;
            cd.center = center;
            cd.bbox = cv::Rect2f(static_cast<float>(box.x + roi.box.x),
                                 static_cast<float>(box.y + roi.box.y),
                                 static_cast<float>(box.width),
                                 static_cast<float>(box.height));
            cd.rr = rr;
            cd.rr.center += cv::Point2f(static_cast<float>(roi.box.x),
                                        static_cast<float>(roi.box.y));
            cd.contour = c;
            candidates.push_back(std::move(cd));
        }

        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& a, const Candidate& b) {
                      return a.score > b.score;
                  });
        std::vector<Candidate> kept;
        for (const auto& c : candidates) {
            bool skip = false;
            for (const auto& k : kept) {
                const float inter = (c.bbox & k.bbox).area();
                const float uni = c.bbox.area() + k.bbox.area() - inter;
                if (uni > 0 && inter / uni * 100.0f > overlap_) {
                    skip = true;
                    break;
                }
            }
            if (!skip) kept.push_back(c);
            if (static_cast<int>(kept.size()) >= maxCount_) break;
        }
        if (sort_ == "x") {
            std::sort(kept.begin(), kept.end(), [](const Candidate& a, const Candidate& b) {
                return a.center.x < b.center.x;
            });
        } else if (sort_ == "y") {
            std::sort(kept.begin(), kept.end(), [](const Candidate& a, const Candidate& b) {
                return a.center.y < b.center.y;
            });
        } else if (sort_ == "xy") {
            std::sort(kept.begin(), kept.end(), [](const Candidate& a, const Candidate& b) {
                if (std::abs(a.center.y - b.center.y) > 8.0f)
                    return a.center.y < b.center.y;
                return a.center.x < b.center.x;
            });
        }

        json items = json::array();
        for (size_t i = 0; i < kept.size(); ++i) {
            const Candidate& c = kept[i];
            cv::Point2f pts[4];
            c.rr.points(pts);
            json corners = json::array();
            for (const auto& p : pts) corners.push_back({p.x, p.y});
            items.push_back({
                {"index", static_cast<int>(i)},
                {"score", c.score}, {"distance", c.distance},
                {"x", c.center.x}, {"y", c.center.y},
                {"angle", c.angle}, {"scale", c.scale}, {"area", c.area},
                {"scaleX", c.scale}, {"scaleY", c.scale},
                {"tplW", tpl.cols}, {"tplH", tpl.rows},
                {"modelX", tpl.cols * 0.5f}, {"modelY", tpl.rows * 0.5f},
                {"bbox", {{"x", c.bbox.x}, {"y", c.bbox.y},
                          {"w", c.bbox.width}, {"h", c.bbox.height}}},
                {"corners", std::move(corners)}
            });
        }

        stats["count"] = static_cast<int>(kept.size());
        stats["best"] = kept.empty() ? 0.0 : kept.front().score;
        stats["bestDistance"] = kept.empty() ? -1.0 : kept.front().distance;
        stats["contourCount"] = static_cast<int>(contours.size());
        stats["roi"] = {{"x", roi.box.x}, {"y", roi.box.y},
                        {"w", roi.box.width}, {"h", roi.box.height}};
        stats["items"] = std::move(items);
        if (!assetId_.empty()) {
            auto meta = AssetStore::instance().meta(assetId_);
            if (meta.is_object()) stats["template"] = meta.value("name", assetId_);
        }

        double judgeVal = static_cast<double>(kept.size());
        if (judgeField_ == "bestScore") judgeVal = kept.empty() ? 0.0 : kept.front().score;
        const bool judgeOk = judgeValue(stats, judgeVal, judgeEnable_, judgeField_,
                                        judgeOp_, judgeLow_, judgeHigh_);
        const bool countOk = expectedCount_ <= 0 ||
                             static_cast<int>(kept.size()) == expectedCount_;
        const bool finalOk = judgeOk && countOk;
        stats["expectedCount"] = expectedCount_;
        stats["countOk"] = countOk;
        stats["ok"] = finalOk;
        stats["hit"] = (judgeEnable_ || expectedCount_ > 0)
                           ? finalOk : (!kept.empty());
        if (!countOk) {
            const std::string old = stats.value("judgeReason", std::string());
            stats["judgeReason"] = "数量 " + std::to_string(kept.size()) + "/" +
                                   std::to_string(expectedCount_) +
                                   (old.empty() ? "" : "；" + old);
        }

        if (!draw_) {
            out = in;
            return;
        }
        cv::Mat canvas = asBGR(in);
        for (size_t i = 0; i < kept.size(); ++i) {
            const Candidate& c = kept[i];
            std::vector<cv::Point> poly;
            poly.reserve(c.contour.size());
            for (const auto& p : c.contour)
                poly.emplace_back(p.x + roi.box.x, p.y + roi.box.y);
            cv::polylines(canvas, poly, true, cv::Scalar(0, 220, 120), 2, cv::LINE_AA);
            cv::rectangle(canvas, c.bbox, cv::Scalar(0, 220, 120), 1, cv::LINE_AA);
            cv::Point2f pts[4];
            c.rr.points(pts);
            for (int k = 0; k < 4; ++k)
                cv::line(canvas, pts[k], pts[(k + 1) % 4],
                         cv::Scalar(80, 220, 255), 1, cv::LINE_AA);
            cv::circle(canvas, c.center, 3, cv::Scalar(80, 220, 255), -1, cv::LINE_AA);
            std::ostringstream txt;
            txt.setf(std::ios::fixed); txt.precision(3);
            txt << (drawIndex_ ? "#" + std::to_string(i + 1) + " " : "")
                << c.score;
            if (drawAngle_) {
                txt << " " << c.angle << "deg";
            }
            drawTag(canvas, cv::Point(static_cast<int>(c.bbox.x),
                                      static_cast<int>(c.bbox.y) - 6), txt.str());
        }
        out = canvas;
    }

    void applyCtx(const cv::Mat& in, cv::Mat& out, json& stats, json& ctx) override {
        apply(in, out, stats);
        if (stats.contains("items")) publishPose(ctx, nodeId, stats["items"]);
    }

private:
    static double normalizeAngle(double angle) {
        while (angle <= -180.0) angle += 360.0;
        while (angle > 180.0) angle -= 360.0;
        return angle;
    }
    bool angleAllowed(double angle) const {
        if (angleMin_ <= angleMax_)
            return angle >= angleMin_ && angle <= angleMax_;
        return angle >= angleMin_ || angle <= angleMax_;
    }
    static ParamDef assetParam() {
        ParamDef d;
        d.key = "asset";
        d.label = "参考模板";
        d.type = "asset";
        d.control = "asset";
        d.primary = true;
        d.def = "";
        return d;
    }
    std::string assetId_, method_ = "hu1", prep_ = "otsu", sort_ = "score";
    std::string judgeField_ = "count", judgeOp_ = "ge";
    double minScore_ = 0.0, limit_ = 0.2;
    double angleMin_ = -180.0, angleMax_ = 180.0;
    double scaleMin_ = 0.5, scaleMax_ = 2.0;
    int minArea_ = 300, maxArea_ = 0, maxCount_ = 10, overlap_ = 30;
    int roiX_ = 0, roiY_ = 0, roiW_ = 100, roiH_ = 100;
    int expectedCount_ = 0;
    double judgeLow_ = 1.0, judgeHigh_ = 1.0;
    bool judgeEnable_ = false, draw_ = true, drawAngle_ = true, drawIndex_ = true;
};

// ---------- 点在多边形内 ----------
class PointInPolyOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"point_in_poly", "点在轮廓内", "形状",
                        {mkInt("x", "测试点 X %", 0, 100, 50, "int", "slider", true),
                         mkInt("y", "测试点 Y %", 0, 100, 50, "int", "slider", true),
                         mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu"),
                         mkInt("minArea", "最小面积", 0, 200000, 300),
                         mkBool("dist", "计算距离", true)}};
        return i;
    }
    void setParams(const json& p) override {
        x_ = pInt(p, "x", 50, 0, 100);
        y_ = pInt(p, "y", 50, 0, 100);
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 300, 0, 200000);
        dist_ = pBool(p, "dist", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        const cv::Point2f pt(in.cols * x_ / 100.0f, in.rows * y_ / 100.0f);
        cv::Mat canvas = asBGR(in);
        int inside = 0;
        double nearest = -1;
        for (const auto& c : contours) {
            if (cv::contourArea(c) < minArea_) continue;
            const double d = cv::pointPolygonTest(c, pt, dist_);
            if (d >= 0) ++inside;
            if (dist_ && (nearest < 0 || std::abs(d) < nearest)) nearest = std::abs(d);
            cv::polylines(canvas, c, true, d >= 0 ? cv::Scalar(0, 220, 120) : cv::Scalar(64, 64, 235),
                          2, cv::LINE_AA);
        }
        cv::drawMarker(canvas, pt, cv::Scalar(0, 200, 255), cv::MARKER_CROSS, 18, 2, cv::LINE_AA);
        out = canvas;
        stats["inside"] = inside;
        stats["x"] = pt.x;
        stats["y"] = pt.y;
        if (dist_) stats["nearestDist"] = nearest;
    }
private:
    std::string prep_ = "otsu";
    int x_ = 50, y_ = 50, minArea_ = 300;
    bool dist_ = true;
};

// ---------- 凸缺陷 ----------
class ConvexityOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"convexity", "凸缺陷", "形状",
                        {mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkInt("minArea", "最小面积", 0, 200000, 500, "int", "slider", true),
                         mkInt("minDepth", "最小深度", 1, 200, 10),
                         mkInt("maxCount", "最多绘制", 1, 50, 10)}};
        return i;
    }
    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 500, 0, 200000);
        minDepth_ = pInt(p, "minDepth", 10, 1, 200);
        maxCount_ = pInt(p, "maxCount", 10, 1, 50);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        cv::Mat canvas = asBGR(in);
        int n = 0, defects = 0;
        double deepest = 0;
        for (const auto& c : contours) {
            if (cv::contourArea(c) < minArea_) continue;
            if (n >= maxCount_) break;
            std::vector<int> hullIdx;
            cv::convexHull(c, hullIdx, true, false);
            if (hullIdx.size() < 3) continue;
            std::vector<cv::Vec4i> def;
            cv::convexityDefects(c, hullIdx, def);
            cv::polylines(canvas, c, true, accentColor(), 1, cv::LINE_AA);
            for (const auto& d : def) {
                const double depth = d[3] / 256.0;
                if (depth < minDepth_) continue;
                deepest = std::max(deepest, depth);
                const cv::Point farPt = c[d[2]];
                cv::line(canvas, c[d[0]], farPt, cv::Scalar(0, 200, 255), 2, cv::LINE_AA);
                cv::line(canvas, c[d[1]], farPt, cv::Scalar(0, 200, 255), 2, cv::LINE_AA);
                cv::circle(canvas, farPt, 4, cv::Scalar(64, 64, 235), -1, cv::LINE_AA);
                ++defects;
            }
            ++n;
        }
        out = canvas;
        stats["count"] = n;
        stats["defects"] = defects;
        stats["maxDepth"] = deepest;
    }
private:
    std::string prep_ = "otsu";
    int minArea_ = 500, minDepth_ = 10, maxCount_ = 10;
};

// ---------- 轮廓填充 ----------
class FillContourOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"fill_contour", "轮廓填充", "形状",
                        {mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkEnum("mode", "输出", {"mask", "overlay"}, "mask", true),
                         mkInt("minArea", "最小面积", 0, 200000, 200),
                         mkInt("maxCount", "最多填充", 1, 200, 50)}};
        return i;
    }
    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "otsu");
        mode_ = pStr(p, "mode", "mask");
        minArea_ = pInt(p, "minArea", 200, 0, 200000);
        maxCount_ = pInt(p, "maxCount", 50, 1, 200);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        std::vector<std::vector<cv::Point>> keep;
        for (const auto& c : contours) {
            if (cv::contourArea(c) < minArea_) continue;
            if (static_cast<int>(keep.size()) >= maxCount_) break;
            keep.push_back(c);
        }
        cv::Mat mask = cv::Mat::zeros(in.size(), CV_8U);
        if (!keep.empty()) cv::drawContours(mask, keep, -1, cv::Scalar(255), cv::FILLED);
        if (mode_ == "mask") {
            out = mask;
        } else {
            cv::Mat canvas = asBGR(in);
            canvas.setTo(cv::Scalar(0, 200, 255), mask);
            out = canvas;
        }
        const int filled = cv::countNonZero(mask);
        stats["count"] = static_cast<int>(keep.size());
        stats["filledPixels"] = filled;
        stats["fillRatio"] = in.total() ? static_cast<double>(filled) / in.total() : 0.0;
    }
private:
    std::string prep_ = "otsu", mode_ = "mask";
    int minArea_ = 200, maxCount_ = 50;
};

// ---------- 直线拟合 ----------
class FitLineOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"fit_line", "直线拟合", "形状",
                        {mkEnum("prep", "预处理", {"otsu", "canny"}, "canny", true),
                         mkInt("minArea", "最小面积", 0, 200000, 200, "int", "slider", true),
                         mkInt("maxCount", "最多绘制", 1, 100, 20)}};
        return i;
    }
    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "canny");
        minArea_ = pInt(p, "minArea", 200, 0, 200000);
        maxCount_ = pInt(p, "maxCount", 20, 1, 100);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        cv::Mat canvas = asBGR(in);
        int n = 0;
        double lastAngle = 0;
        std::vector<json> lineItems;
        for (const auto& c : contours) {
            if (c.size() < 2) continue;
            if (cv::contourArea(c) < minArea_) continue;
            if (n >= maxCount_) break;
            cv::Vec4f line;
            cv::fitLine(c, line, cv::DIST_L2, 0, 0.01, 0.01);
            const cv::Point2f d(line[0], line[1]), p0(line[2], line[3]);
            const double len = 2000;
            cv::Point p1(cvRound(p0.x - d.x * len), cvRound(p0.y - d.y * len));
            cv::Point p2(cvRound(p0.x + d.x * len), cvRound(p0.y + d.y * len));
            cv::clipLine(in.size(), p1, p2);
            cv::line(canvas, p1, p2, accentColor(), 2, cv::LINE_AA);
            lastAngle = std::atan2(d.y, d.x) * 180.0 / CV_PI;
            double normAngle = lastAngle;
            if (normAngle < 0.0) normAngle += 180.0;
            if (normAngle >= 180.0) normAngle -= 180.0;
            drawTag(canvas, cv::Point(p1.x, p1.y - 6), fmtNum(normAngle, 1) + "deg");

            double maxDist = 0.0;
            for (const auto& p : c) {
                const cv::Point2f q(static_cast<float>(p.x), static_cast<float>(p.y));
                maxDist = std::max(maxDist,
                                   static_cast<double>(std::abs((q.x - p0.x) * d.y -
                                                                (q.y - p0.y) * d.x)));
            }
            const double lineLen = std::hypot(p2.x - p1.x, p2.y - p1.y);
            lineItems.push_back({{"index", n},
                                 {"x1", p1.x}, {"y1", p1.y},
                                 {"x2", p2.x}, {"y2", p2.y},
                                 {"angle", normAngle},
                                 {"length", lineLen},
                                 {"residual", maxDist},
                                 {"score", lineLen}});
            ++n;
        }
        std::sort(lineItems.begin(), lineItems.end(),
                  [](const json& a, const json& b) {
                      return a.value("length", 0.0) > b.value("length", 0.0);
                  });
        for (size_t i = 0; i < lineItems.size(); ++i)
            lineItems[i]["index"] = static_cast<int>(i);
        out = canvas;
        stats["count"] = n;
        stats["lastAngle"] = lastAngle;
        stats["lines"] = std::move(lineItems);
    }
private:
    std::string prep_ = "canny";
    int minArea_ = 200, maxCount_ = 20;
};

// ---------- 最小外接三角形 ----------
class MinTriangleOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"min_triangle", "最小外接三角形", "形状",
                        {mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkInt("minArea", "最小面积", 0, 200000, 300, "int", "slider", true),
                         mkInt("maxCount", "最多绘制", 1, 100, 10)}};
        return i;
    }
    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 300, 0, 200000);
        maxCount_ = pInt(p, "maxCount", 10, 1, 100);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        cv::Mat canvas = asBGR(in);
        int n = 0;
        double maxTri = 0;
        for (const auto& c : contours) {
            if (cv::contourArea(c) < minArea_) continue;
            if (n >= maxCount_) break;
            std::vector<cv::Point2f> pts;
            pts.reserve(c.size());
            for (const auto& p : c) pts.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));
            std::vector<cv::Point2f> tri;
            const double area = cv::minEnclosingTriangle(pts, tri);
            if (tri.size() != 3) continue;
            maxTri = std::max(maxTri, area);
            std::vector<cv::Point> poly;
            for (const auto& p : tri) poly.emplace_back(cvRound(p.x), cvRound(p.y));
            cv::polylines(canvas, poly, true, accentColor(), 2, cv::LINE_AA);
            ++n;
        }
        out = canvas;
        stats["count"] = n;
        stats["maxTriangleArea"] = maxTri;
    }
private:
    std::string prep_ = "otsu";
    int minArea_ = 300, maxCount_ = 10;
};

// ---------- 轮廓筛选 ----------
class ContourFilterOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"contour_filter", "轮廓筛选", "形状",
                        {mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkInt("minArea", "最小面积", 0, 200000, 200, "int", "slider", true),
                         mkInt("maxArea", "最大面积", 0, 2000000, 200000),
                         mkFloat("minCircularity", "最小圆度", 0.0, 1.0, 0.0, 0.01),
                         mkBool("convexOnly", "仅凸形", false),
                         mkInt("maxCount", "最多绘制", 1, 200, 20),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 200, 0, 200000);
        maxArea_ = pInt(p, "maxArea", 200000, 0, 2000000);
        minCirc_ = pNum(p, "minCircularity", 0.0, 0.0, 1.0);
        convexOnly_ = pBool(p, "convexOnly", false);
        maxCount_ = pInt(p, "maxCount", 20, 1, 200);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        cv::Mat canvas = asBGR(in);
        int n = 0;
        double bestCirc = 0;
        for (const auto& c : contours) {
            const double area = cv::contourArea(c);
            if (area < minArea_ || area > maxArea_) continue;
            if (convexOnly_ && !cv::isContourConvex(c)) continue;
            const double peri = cv::arcLength(c, true);
            const double circ = peri > 0 ? 4.0 * CV_PI * area / (peri * peri) : 0.0;
            if (circ < minCirc_) continue;
            bestCirc = std::max(bestCirc, circ);
            if (n >= maxCount_) break;
            if (draw_) {
                cv::Rect box = cv::boundingRect(c);
                cv::rectangle(canvas, box, accentColor(), 2, cv::LINE_AA);
                drawTag(canvas, cv::Point(box.x, box.y - 6),
                        fmtNum(area, 0) + " " + fmtNum(circ, 2));
            }
            ++n;
        }
        out = canvas;
        stats["count"] = n;
        stats["bestCircularity"] = bestCirc;
    }
private:
    std::string prep_ = "otsu";
    int minArea_ = 200, maxArea_ = 200000, maxCount_ = 20;
    double minCirc_ = 0.0;
    bool convexOnly_ = false, draw_ = true;
};

// ---------- 顶点数逼近（指定多边形边数） ----------
class ApproxPolyNOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"approx_polyn", "顶点数逼近", "形状",
                        {mkInt("sides", "目标边数", 3, 20, 4, "int", "slider", true),
                         mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkInt("minArea", "最小面积", 0, 200000, 200),
                         mkBool("convex", "强制凸形", true),
                         mkInt("maxCount", "最多绘制", 1, 200, 20),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        sides_ = pInt(p, "sides", 4, 3, 20);
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 200, 0, 200000);
        convex_ = pBool(p, "convex", true);
        maxCount_ = pInt(p, "maxCount", 20, 1, 200);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        cv::Mat canvas = asBGR(in);
        int n = 0;
        for (const auto& c : contours) {
            if (cv::contourArea(c) < minArea_) continue;
            if (n >= maxCount_) break;
            std::vector<cv::Point> poly;
            try {
                cv::approxPolyN(c, poly, sides_, -1.0f, convex_);
            } catch (const cv::Exception&) {
                continue;
            }
            if (draw_ && poly.size() >= 3) {
                cv::polylines(canvas, poly, true, accentColor(), 2, cv::LINE_AA);
                for (const auto& pt : poly) cv::circle(canvas, pt, 3, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
            }
            ++n;
        }
        out = canvas;
        stats["count"] = n;
        stats["sides"] = sides_;
    }
private:
    std::string prep_ = "otsu";
    int sides_ = 4, minArea_ = 200, maxCount_ = 20;
    bool convex_ = true, draw_ = true;
};

// ---------- 凸包相交（两两比较） ----------
class ConvexIntersectOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"convex_intersect", "凸包相交", "形状",
                        {mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkInt("minArea", "最小面积", 0, 200000, 300, "int", "slider", true),
                         mkInt("maxCount", "最多轮廓", 2, 50, 10)}};
        return i;
    }
    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 300, 0, 200000);
        maxCount_ = pInt(p, "maxCount", 10, 2, 50);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        std::vector<std::vector<cv::Point>> hulls;
        for (const auto& c : contours) {
            if (cv::contourArea(c) < minArea_) continue;
            if (static_cast<int>(hulls.size()) >= maxCount_) break;
            std::vector<cv::Point> h;
            cv::convexHull(c, h);
            hulls.push_back(h);
        }
        cv::Mat canvas = asBGR(in);
        int pairs = 0;
        double maxRatio = 0;
        for (size_t i = 0; i < hulls.size(); ++i) {
            for (size_t j = i + 1; j < hulls.size(); ++j) {
                std::vector<cv::Point> inter;
                const float area = cv::intersectConvexConvex(hulls[i], hulls[j], inter, true);
                if (area <= 0) continue;
                const double base = std::min(cv::contourArea(hulls[i]), cv::contourArea(hulls[j]));
                maxRatio = std::max(maxRatio, base > 0 ? area / base : 0.0);
                ++pairs;
                if (inter.size() >= 3) cv::polylines(canvas, inter, true, cv::Scalar(0, 200, 255), 2, cv::LINE_AA);
            }
            cv::polylines(canvas, hulls[i], true, accentColor(), 1, cv::LINE_AA);
        }
        out = canvas;
        stats["contours"] = static_cast<int>(hulls.size());
        stats["pairs"] = pairs;
        stats["maxOverlapRatio"] = maxRatio;
    }
private:
    std::string prep_ = "otsu";
    int minArea_ = 300, maxCount_ = 10;
};

// ---------- 旋转矩形相交 ----------
class RotRectIntersectOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"rot_rect_intersect", "旋转矩形相交", "形状",
                        {mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkInt("minArea", "最小面积", 0, 200000, 300, "int", "slider", true),
                         mkInt("maxCount", "最多矩形", 2, 50, 10)}};
        return i;
    }
    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 300, 0, 200000);
        maxCount_ = pInt(p, "maxCount", 10, 2, 50);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        std::vector<cv::RotatedRect> rects;
        for (const auto& c : contours) {
            if (cv::contourArea(c) < minArea_) continue;
            if (static_cast<int>(rects.size()) >= maxCount_) break;
            rects.push_back(cv::minAreaRect(c));
        }
        cv::Mat canvas = asBGR(in);
        int pairs = 0, partial = 0, full = 0;
        for (size_t i = 0; i < rects.size(); ++i) {
            for (size_t j = i + 1; j < rects.size(); ++j) {
                std::vector<cv::Point2f> region;
                const int type = cv::rotatedRectangleIntersection(rects[i], rects[j], region);
                if (type == cv::INTERSECT_NONE) continue;
                ++pairs;
                if (type == cv::INTERSECT_FULL) ++full; else ++partial;
                if (region.size() >= 3) {
                    std::vector<cv::Point> poly;
                    for (const auto& p : region) poly.emplace_back(cvRound(p.x), cvRound(p.y));
                    cv::polylines(canvas, poly, true, cv::Scalar(0, 200, 255), 2, cv::LINE_AA);
                }
            }
            cv::Point2f pts[4];
            rects[i].points(pts);
            for (int k = 0; k < 4; ++k)
                cv::line(canvas, pts[k], pts[(k + 1) % 4], accentColor(), 1, cv::LINE_AA);
        }
        out = canvas;
        stats["rects"] = static_cast<int>(rects.size());
        stats["pairs"] = pairs;
        stats["full"] = full;
        stats["partial"] = partial;
    }
private:
    std::string prep_ = "otsu";
    int minArea_ = 300, maxCount_ = 10;
};

// ---------- 最小凸多边形（指定顶点数包围） ----------
class MinConvexPolyOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"min_convex_poly", "最小凸多边形", "形状",
                        {mkInt("vertices", "顶点数", 3, 12, 5, "int", "slider", true),
                         mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu", true),
                         mkInt("minArea", "最小面积", 0, 200000, 500),
                         mkInt("maxCount", "最多绘制", 1, 50, 5)}};
        return i;
    }
    void setParams(const json& p) override {
        vertices_ = pInt(p, "vertices", 5, 3, 12);
        prep_ = pStr(p, "prep", "otsu");
        minArea_ = pInt(p, "minArea", 500, 0, 200000);
        maxCount_ = pInt(p, "maxCount", 5, 1, 50);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto contours = shapeContours(asGray(in), prep_);
        cv::Mat canvas = asBGR(in);
        int n = 0;
        double maxArea = 0;
        for (const auto& c : contours) {
            if (cv::contourArea(c) < minArea_) continue;
            if (n >= maxCount_) break;
            std::vector<cv::Point2f> pts;
            pts.reserve(c.size());
            for (const auto& p : c) pts.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));
            std::vector<cv::Point2f> poly;
            double area = 0;
            try {
                area = cv::minEnclosingConvexPolygon(pts, poly, vertices_);
            } catch (const cv::Exception&) {
                continue;
            }
            maxArea = std::max(maxArea, area);
            if (poly.size() >= 3) {
                std::vector<cv::Point> ip;
                for (const auto& p : poly) ip.emplace_back(cvRound(p.x), cvRound(p.y));
                cv::polylines(canvas, ip, true, accentColor(), 2, cv::LINE_AA);
            }
            ++n;
        }
        out = canvas;
        stats["count"] = n;
        stats["vertices"] = vertices_;
        stats["maxArea"] = maxArea;
    }
private:
    std::string prep_ = "otsu";
    int vertices_ = 5, minArea_ = 500, maxCount_ = 5;
};

inline void registerShapeOps(Registry& r) {
    r.add("convex_hull",    [] { return std::make_unique<ConvexHullOp>(); });
    r.add("min_circle",     [] { return std::make_unique<MinCircleOp>(); });
    r.add("fit_ellipse",    [] { return std::make_unique<FitEllipseOp>(); });
    r.add("min_area_rect",  [] { return std::make_unique<MinAreaRectOp>(); });
    r.add("approx_poly",    [] { return std::make_unique<ApproxPolyOp>(); });
    r.add("moments_feat",   [] { return std::make_unique<MomentsOp>(); });
    r.add("shape_match",    [] { return std::make_unique<ShapeMatchOp>(); });
    r.add("point_in_poly",  [] { return std::make_unique<PointInPolyOp>(); });
    r.add("convexity",      [] { return std::make_unique<ConvexityOp>(); });
    r.add("fill_contour",   [] { return std::make_unique<FillContourOp>(); });
    r.add("fit_line",       [] { return std::make_unique<FitLineOp>(); });
    r.add("min_triangle",   [] { return std::make_unique<MinTriangleOp>(); });
    r.add("contour_filter", [] { return std::make_unique<ContourFilterOp>(); });
    r.add("approx_polyn",      [] { return std::make_unique<ApproxPolyNOp>(); });
    r.add("convex_intersect",  [] { return std::make_unique<ConvexIntersectOp>(); });
    r.add("rot_rect_intersect", [] { return std::make_unique<RotRectIntersectOp>(); });
    r.add("min_convex_poly",   [] { return std::make_unique<MinConvexPolyOp>(); });
}

} // namespace ops
