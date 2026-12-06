#pragma once
#include "assets.h"
#include "param.h"

#include <opencv2/features.hpp>
#include <opencv2/geometry/2d.hpp>   // OpenCV 5: contourArea / boundingRect 在 geometry 模块
#include <opencv2/geometry/3d.hpp>   // OpenCV 5: findHomography 移入 geometry 3d 模块
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>
#include <opencv2/objdetect/aruco_dictionary.hpp>

namespace ops {

// ==================== 检测 ====================

// ---------- 轮廓检测 ----------
class ContourOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"contour", "轮廓检测", "检测",
                        {mkEnum("prep", "预处理", {"otsu", "canny", "raw"}, "otsu", true),
                         mkEnum("mode", "轮廓层级", {"external", "all"}, "external"),
                         mkInt("minArea", "最小面积", 0, 200000, 100, "int", "slider", true),
                         mkInt("maxCount", "最多绘制", 1, 200, 20),
                         mkBool("draw", "画框", true),
                         mkBool("chain", "链码扫描", false)}};
        return i;
    }

    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "otsu");
        mode_ = pStr(p, "mode", "external");
        minArea_ = pInt(p, "minArea", 100, 0, 200000);
        maxCount_ = pInt(p, "maxCount", 20, 1, 200);
        draw_ = pBool(p, "draw", true);
        chain_ = pBool(p, "chain", false);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), bin;
        if (prep_ == "canny") cv::Canny(gray, bin, 50, 150);
        else if (prep_ == "raw") bin = gray;
        else cv::threshold(gray, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

        std::vector<std::vector<cv::Point>> contours;
        if (chain_) {
            // 链码扫描：沿行程边界走，速度快但只给外轮廓，适合先粗筛再精算
            cv::findContoursLinkRuns(bin, contours);
            stats["chainMode"] = true;
        } else {
            cv::findContours(bin, contours,
                             mode_ == "all" ? cv::RETR_LIST : cv::RETR_EXTERNAL,
                             cv::CHAIN_APPROX_SIMPLE);
        }

        cv::Mat canvas = asBGR(in);
        int drawn = 0;
        double maxArea = 0.0;
        for (const auto& c : contours) {
            double area = cv::contourArea(c);
            if (area < minArea_) continue;
            maxArea = std::max(maxArea, area);
            if (drawn >= maxCount_) continue;
            cv::Rect r = cv::boundingRect(c);
            cv::rectangle(canvas, r, accentColor(), 2);
            drawTag(canvas, cv::Point(r.x, r.y - 6), fmtNum(area, 0));
            ++drawn;
        }

        out = draw_ ? canvas : asBGR(in);
        stats["count"] = drawn;
        stats["maxArea"] = maxArea;
    }

private:
    std::string prep_ = "otsu", mode_ = "external";
    int minArea_ = 100, maxCount_ = 20;
    bool draw_ = true, chain_ = false;
};

// ---------- 直线检测 ----------
class HoughLinesOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"hough_lines", "直线检测", "检测",
                        {mkInt("threshold", "累加阈值", 1, 300, 80, "int", "slider", true),
                         mkInt("minLength", "最短长度", 10, 1000, 50, "int", "slider", true),
                         mkInt("maxGap", "最大间隔", 1, 100, 10),
                         mkBool("draw", "画线", true)}};
        return i;
    }

    void setParams(const json& p) override {
        threshold_ = pInt(p, "threshold", 80, 1, 300);
        minLength_ = pInt(p, "minLength", 50, 10, 1000);
        maxGap_ = pInt(p, "maxGap", 10, 1, 100);
        draw_ = pBool(p, "draw", true);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), edges;
        cv::Canny(gray, edges, 50, 150);

        std::vector<cv::Vec4i> lines;
        cv::HoughLinesP(edges, lines, 1, CV_PI / 180.0, threshold_, minLength_, maxGap_);

        cv::Mat canvas = asBGR(in);
        if (draw_) {
            for (const auto& l : lines) {
                cv::line(canvas, cv::Point(l[0], l[1]), cv::Point(l[2], l[3]),
                         accentColor(), 2, cv::LINE_AA);
            }
        }

        std::vector<json> lineItems;
        lineItems.reserve(lines.size());
        for (const auto& l : lines) {
            const double dx = static_cast<double>(l[2] - l[0]);
            const double dy = static_cast<double>(l[3] - l[1]);
            double angle = std::atan2(dy, dx) * 180.0 / CV_PI;
            if (angle < 0.0) angle += 180.0;
            if (angle >= 180.0) angle -= 180.0;
            const double len = std::hypot(dx, dy);
            lineItems.push_back({{"x1", l[0]}, {"y1", l[1]},
                                 {"x2", l[2]}, {"y2", l[3]},
                                 {"angle", angle}, {"length", len},
                                 {"score", len}});
        }
        // 最长优先，便于下游按 index=0/1 选择两条主直线。
        std::sort(lineItems.begin(), lineItems.end(),
                  [](const json& a, const json& b) {
                      return a.value("length", 0.0) > b.value("length", 0.0);
                  });
        for (size_t i = 0; i < lineItems.size(); ++i)
            lineItems[i]["index"] = static_cast<int>(i);
        out = canvas;
        stats["count"] = static_cast<int>(lines.size());
        stats["lines"] = std::move(lineItems);
    }

private:
    int threshold_ = 80, minLength_ = 50, maxGap_ = 10;
    bool draw_ = true;
};

// ---------- 圆检测 ----------
class HoughCirclesOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"hough_circles", "圆检测", "检测",
                        {mkInt("minDist", "圆心最小距", 10, 500, 50, "int", "slider", true),
                         mkInt("param2", "累加阈值", 10, 150, 30, "int", "slider", true),
                         mkInt("param1", "边缘阈值", 50, 300, 100),
                         mkInt("minRadius", "最小半径", 0, 300, 0),
                         mkInt("maxRadius", "最大半径", 0, 500, 0),
                         mkBool("draw", "画圆", true)}};
        return i;
    }

    void setParams(const json& p) override {
        minDist_ = pInt(p, "minDist", 50, 10, 500);
        param2_ = pInt(p, "param2", 30, 10, 150);
        param1_ = pInt(p, "param1", 100, 50, 300);
        minRadius_ = pInt(p, "minRadius", 0, 0, 300);
        maxRadius_ = pInt(p, "maxRadius", 0, 0, 500);
        draw_ = pBool(p, "draw", true);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), denoised;
        cv::medianBlur(gray, denoised, 5);

        std::vector<cv::Vec3f> circles;
        cv::HoughCircles(denoised, circles, cv::HOUGH_GRADIENT, 1, minDist_,
                         param1_, param2_, minRadius_, maxRadius_);
        std::sort(circles.begin(), circles.end(),
                  [](const cv::Vec3f& a, const cv::Vec3f& b) { return a[2] > b[2]; });

        cv::Mat canvas = asBGR(in);
        json circleItems = json::array();
        for (size_t i = 0; i < circles.size(); ++i) {
            const auto& c = circles[i];
            cv::Point center(cvRound(c[0]), cvRound(c[1]));
            const int radius = cvRound(c[2]);
            if (draw_) {
                cv::circle(canvas, center, radius, accentColor(), 2, cv::LINE_AA);
                cv::circle(canvas, center, 2, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
            }
            circleItems.push_back({{"index", static_cast<int>(i)},
                                   {"cx", c[0]}, {"cy", c[1]}, {"r", c[2]}});
        }
        out = canvas;
        stats["count"] = static_cast<int>(circles.size());
        stats["circles"] = std::move(circleItems);
    }

private:
    int minDist_ = 50, param2_ = 30, param1_ = 100, minRadius_ = 0, maxRadius_ = 0;
    bool draw_ = true;
};

// ---------- 二维码检测 ----------
class QrCodeOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"qrcode", "二维码", "检测", {mkBool("draw", "画框", true)}};
        return i;
    }
    void setParams(const json& p) override { draw_ = pBool(p, "draw", true); }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::QRCodeDetector detector;
        cv::Mat points;
        std::string text = detector.detectAndDecode(in, points);

        cv::Mat canvas = asBGR(in);
        if (draw_ && !text.empty() && !points.empty()) {
            cv::Mat src = points.isContinuous() ? points : points.clone();
            cv::Mat flat = src.reshape(2, 1);
            std::vector<cv::Point> poly;
            poly.reserve(flat.cols);
            for (int i = 0; i < flat.cols; ++i) {
                cv::Point2f q = flat.at<cv::Point2f>(0, i);
                poly.emplace_back(cvRound(q.x), cvRound(q.y));
            }
            if (poly.size() >= 4) {
                cv::polylines(canvas, poly, true, accentColor(), 2, cv::LINE_AA);
                drawTag(canvas, poly[0], text.size() > 24 ? text.substr(0, 24) + "..." : text);
            }
        }
        out = canvas;

        stats["found"] = !text.empty();
        if (!text.empty()) stats["text"] = text.size() > 64 ? text.substr(0, 64) : text;
    }

private:
    bool draw_ = true;
};

// ---------- Harris 角点 ----------
class HarrisOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"harris", "Harris 角点", "检测",
                        {mkInt("blockSize", "邻域", 2, 10, 2, "int", "slider", true),
                         mkInt("ksize", "核大小", 3, 31, 3, "int", "slider", false, true),
                         mkFloat("k", "κ", 0.01, 0.2, 0.04, 0.01),
                         mkFloat("threshold", "响应阈值", 1.0, 255.0, 120.0, 1.0, true),
                         mkInt("maxPoints", "最多绘制", 1, 500, 100)}};
        return i;
    }
    void setParams(const json& p) override {
        blockSize_ = pInt(p, "blockSize", 2, 2, 10);
        ksize_ = oddInt(pInt(p, "ksize", 3, 3, 31), 3, 31);
        k_ = pNum(p, "k", 0.04, 0.01, 0.2);
        threshold_ = pNum(p, "threshold", 120.0, 1.0, 255.0);
        maxPoints_ = pInt(p, "maxPoints", 100, 1, 500);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), resp, norm, mask;
        cv::cornerHarris(gray, resp, blockSize_, ksize_, k_);
        cv::normalize(resp, norm, 0, 255, cv::NORM_MINMAX, CV_32F);
        cv::compare(norm, threshold_, mask, cv::CMP_GT);

        std::vector<cv::Point> pts;
        cv::findNonZero(mask, pts);
        cv::Mat canvas = asBGR(in);
        int drawn = 0;
        for (const auto& pt : pts) {
            if (drawn >= maxPoints_) break;
            cv::circle(canvas, pt, 3, accentColor(), 1, cv::LINE_AA);
            ++drawn;
        }
        out = canvas;
        stats["count"] = static_cast<int>(pts.size());
    }
private:
    int blockSize_ = 2, ksize_ = 3, maxPoints_ = 100;
    double k_ = 0.04, threshold_ = 120.0;
};

// ---------- Shi-Tomasi 角点 ----------
class ShiTomasiOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"shi_tomasi", "Shi-Tomasi 角点", "检测",
                        {mkInt("maxCorners", "最多角点", 1, 500, 100, "int", "slider", true),
                         mkFloat("quality", "质量系数", 0.001, 0.5, 0.01, 0.001, true),
                         mkFloat("minDist", "最小间距", 1.0, 50.0, 10.0, 1.0)}};
        return i;
    }
    void setParams(const json& p) override {
        maxCorners_ = pInt(p, "maxCorners", 100, 1, 500);
        quality_ = pNum(p, "quality", 0.01, 0.001, 0.5);
        minDist_ = pNum(p, "minDist", 10.0, 1.0, 50.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in);
        std::vector<cv::Point2f> corners;
        cv::goodFeaturesToTrack(gray, corners, maxCorners_, quality_, minDist_);

        cv::Mat canvas = asBGR(in);
        for (const auto& c : corners) cv::circle(canvas, c, 4, accentColor(), 1, cv::LINE_AA);
        out = canvas;
        stats["count"] = static_cast<int>(corners.size());
    }
private:
    int maxCorners_ = 100;
    double quality_ = 0.01, minDist_ = 10.0;
};

// ---------- FAST 角点 ----------
class FastOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"fast", "FAST 角点", "检测",
                        {mkInt("threshold", "阈值", 1, 100, 20, "int", "slider", true),
                         mkBool("nonmax", "非极大抑制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        threshold_ = pInt(p, "threshold", 20, 1, 100);
        nonmax_ = pBool(p, "nonmax", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in);
        auto detector = cv::FastFeatureDetector::create(threshold_, nonmax_);
        std::vector<cv::KeyPoint> kps;
        detector->detect(gray, kps);

        cv::Mat canvas = asBGR(in);
        cv::drawKeypoints(canvas, kps, out, accentColor(), cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
        stats["count"] = static_cast<int>(kps.size());
    }
private:
    int threshold_ = 20;
    bool nonmax_ = true;
};

// ---------- 斑点检测 ----------
class BlobOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"blob", "斑点检测", "检测",
                        {mkFloat("minArea", "最小面积", 1.0, 50000.0, 100.0, 10.0, true),
                         mkFloat("maxArea", "最大面积", 100.0, 500000.0, 50000.0, 100.0),
                         mkFloat("minCircularity", "最小圆度", 0.0, 1.0, 0.0, 0.05)}};
        return i;
    }
    void setParams(const json& p) override {
        minArea_ = pNum(p, "minArea", 100.0, 1.0, 50000.0);
        maxArea_ = pNum(p, "maxArea", 50000.0, 100.0, 500000.0);
        minCirc_ = pNum(p, "minCircularity", 0.0, 0.0, 1.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::SimpleBlobDetector::Params bp;
        bp.filterByArea = true;
        bp.minArea = static_cast<float>(minArea_);
        bp.maxArea = static_cast<float>(maxArea_);
        bp.minDistBetweenBlobs = 5.0f;
        if (minCirc_ > 0.0) {
            bp.filterByCircularity = true;
            bp.minCircularity = static_cast<float>(minCirc_);
        }
        auto detector = cv::SimpleBlobDetector::create(bp);
        std::vector<cv::KeyPoint> kps;
        detector->detect(asGray(in), kps);

        cv::Mat canvas = asBGR(in);
        cv::drawKeypoints(canvas, kps, out, accentColor(), cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
        stats["count"] = static_cast<int>(kps.size());
    }
private:
    double minArea_ = 100.0, maxArea_ = 50000.0, minCirc_ = 0.0;
};

// ---------- MSER 区域 ----------
class MserOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"mser", "MSER 区域", "检测",
                        {mkInt("minArea", "最小面积", 10, 50000, 60, "int", "slider", true),
                         mkInt("maxArea", "最大面积", 100, 500000, 14400),
                         mkInt("delta", "灰度步长", 1, 10, 5)}};
        return i;
    }
    void setParams(const json& p) override {
        minArea_ = pInt(p, "minArea", 60, 10, 50000);
        maxArea_ = pInt(p, "maxArea", 14400, 100, 500000);
        delta_ = pInt(p, "delta", 5, 1, 10);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto detector = cv::MSER::create(delta_, minArea_, maxArea_);
        std::vector<cv::KeyPoint> kps;
        detector->detect(asGray(in), kps);

        cv::Mat canvas = asBGR(in);
        cv::drawKeypoints(canvas, kps, out, accentColor(), cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
        stats["count"] = static_cast<int>(kps.size());
    }
private:
    int minArea_ = 60, maxArea_ = 14400, delta_ = 5;
};

// ---------- ORB 特征点 ----------
class OrbOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"orb", "ORB 特征点", "检测",
                        {mkInt("features", "特征点数", 10, 5000, 500, "int", "slider", true)}};
        return i;
    }
    void setParams(const json& p) override { features_ = pInt(p, "features", 500, 10, 5000); }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto orb = cv::ORB::create(features_);
        std::vector<cv::KeyPoint> kps;
        cv::Mat desc;
        orb->detectAndCompute(asGray(in), cv::noArray(), kps, desc);

        cv::Mat canvas = asBGR(in);
        cv::drawKeypoints(canvas, kps, out, accentColor(), cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
        stats["count"] = static_cast<int>(kps.size());
    }
private:
    int features_ = 500;
};

// ---------- SIFT 特征点 ----------
class SiftOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"sift", "SIFT 特征点", "检测",
                        {mkInt("features", "特征点数", 10, 5000, 300, "int", "slider", true)}};
        return i;
    }
    void setParams(const json& p) override { features_ = pInt(p, "features", 300, 10, 5000); }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        auto sift = cv::SIFT::create(features_);
        std::vector<cv::KeyPoint> kps;
        cv::Mat desc;
        sift->detectAndCompute(asGray(in), cv::noArray(), kps, desc);

        cv::Mat canvas = asBGR(in);
        cv::drawKeypoints(canvas, kps, out, accentColor(), cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
        stats["count"] = static_cast<int>(kps.size());
    }
private:
    int features_ = 300;
};

// ---------- 亚像素角点 ----------
class CornerSubPixOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"corner_subpix", "亚像素角点", "检测",
                        {mkInt("maxCorners", "最多角点", 1, 500, 100, "int", "slider", true),
                         mkFloat("quality", "质量系数", 0.001, 0.5, 0.01, 0.001, true),
                         mkInt("win", "细化窗口", 3, 15, 5),
                         mkInt("iterations", "迭代", 1, 50, 20)}};
        return i;
    }
    void setParams(const json& p) override {
        maxCorners_ = pInt(p, "maxCorners", 100, 1, 500);
        quality_ = pNum(p, "quality", 0.01, 0.001, 0.5);
        win_ = oddInt(pInt(p, "win", 5, 3, 15), 3, 15);
        iterations_ = pInt(p, "iterations", 20, 1, 50);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in);
        std::vector<cv::Point2f> corners;
        cv::goodFeaturesToTrack(gray, corners, maxCorners_, quality_, 10.0);
        if (!corners.empty()) {
            cv::cornerSubPix(gray, corners, cv::Size(win_, win_), cv::Size(-1, -1),
                             cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER,
                                              iterations_, 0.01));
        }
        cv::Mat canvas = asBGR(in);
        for (const auto& c : corners) {
            cv::line(canvas, cv::Point(c.x - 4, c.y), cv::Point(c.x + 4, c.y),
                     accentColor(), 1, cv::LINE_AA);
            cv::line(canvas, cv::Point(c.x, c.y - 4), cv::Point(c.x, c.y + 4),
                     accentColor(), 1, cv::LINE_AA);
        }
        out = canvas;
        stats["count"] = static_cast<int>(corners.size());
    }
private:
    int maxCorners_ = 100, win_ = 5, iterations_ = 20;
    double quality_ = 0.01;
};

// ---------- 棋盘格角点 ----------
class ChessboardOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"chessboard", "棋盘格角点", "检测",
                        {mkInt("cols", "内角点列", 3, 20, 9, "int", "slider", true),
                         mkInt("rows", "内角点行", 3, 20, 6, "int", "slider", true),
                         mkBool("subpix", "亚像素细化", true),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        cols_ = pInt(p, "cols", 9, 3, 20);
        rows_ = pInt(p, "rows", 6, 3, 20);
        subpix_ = pBool(p, "subpix", true);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in);
        cv::Size pattern(cols_, rows_);
        std::vector<cv::Point2f> corners;
        bool found = cv::findChessboardCorners(
            gray, pattern, corners,
            cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE);

        if (found && subpix_) {
            cv::cornerSubPix(gray, corners, cv::Size(11, 11), cv::Size(-1, -1),
                             cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER,
                                              30, 0.01));
        }

        cv::Mat canvas = asBGR(in);
        if (draw_) cv::drawChessboardCorners(canvas, pattern, corners, found);
        out = canvas;
        stats["found"] = found;
        stats["count"] = found ? static_cast<int>(corners.size()) : 0;
    }
private:
    int cols_ = 9, rows_ = 6;
    bool subpix_ = true, draw_ = true;
};

// ---------- ArUco 标记 ----------
class ArucoOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"aruco", "ArUco 标记", "检测",
                        {mkEnum("dict", "字典", {"4x4_50", "5x5_100", "6x6_250", "7x7_1000"},
                                "4x4_50", true),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        dict_ = pStr(p, "dict", "4x4_50");
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::aruco::Dictionary dict = cv::aruco::getPredefinedDictionary(dictOf(dict_));
        cv::aruco::ArucoDetector detector(dict, cv::aruco::DetectorParameters());

        std::vector<std::vector<cv::Point2f>> corners;
        std::vector<int> ids;
        detector.detectMarkers(in, corners, ids);

        cv::Mat canvas = asBGR(in);
        if (draw_ && !ids.empty()) cv::aruco::drawDetectedMarkers(canvas, corners, ids);
        out = canvas;
        stats["count"] = static_cast<int>(ids.size());
    }

private:
    static cv::aruco::PredefinedDictionaryType dictOf(const std::string& name) {
        if (name == "5x5_100") return cv::aruco::DICT_5X5_100;
        if (name == "6x6_250") return cv::aruco::DICT_6X6_250;
        if (name == "7x7_1000") return cv::aruco::DICT_7X7_1000;
        return cv::aruco::DICT_4X4_50;
    }

    std::string dict_ = "4x4_50";
    bool draw_ = true;
};

// ---------- 标准霍夫直线 ----------
class HoughLinesStdOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"hough_lines_std", "霍夫直线（标准）", "检测",
                        {mkInt("threshold", "累加阈值", 1, 500, 150, "int", "slider", true),
                         mkInt("maxCount", "最多绘制", 1, 200, 30, "int", "slider", true),
                         mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu"),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        threshold_ = pInt(p, "threshold", 150, 1, 500);
        maxCount_ = pInt(p, "maxCount", 30, 1, 200);
        prep_ = pStr(p, "prep", "otsu");
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), edges;
        if (prep_ == "otsu") cv::threshold(gray, edges, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        else cv::Canny(gray, edges, 50, 150);

        std::vector<cv::Vec2f> lines;
        cv::HoughLines(edges, lines, 1, CV_PI / 180.0, threshold_);

        cv::Mat canvas = asBGR(in);
        int n = 0;
        for (const auto& l : lines) {
            if (n >= maxCount_) break;
            const float rho = l[0], theta = l[1];
            const double a = std::cos(theta), b = std::sin(theta);
            const cv::Point2f p0(rho * a, rho * b);
            cv::Point p1(cvRound(p0.x + 2000 * (-b)), cvRound(p0.y + 2000 * a));
            cv::Point p2(cvRound(p0.x - 2000 * (-b)), cvRound(p0.y - 2000 * a));
            cv::clipLine(in.size(), p1, p2);
            if (draw_) cv::line(canvas, p1, p2, accentColor(), 2, cv::LINE_AA);
            ++n;
        }
        out = canvas;
        stats["count"] = static_cast<int>(lines.size());
        stats["drawn"] = n;
    }
private:
    int threshold_ = 150, maxCount_ = 30;
    std::string prep_ = "canny";
    bool draw_ = true;
};

// ---------- 最小特征值角点响应 ----------
class CornerEigenOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"corner_eigen", "角点响应图", "检测",
                        {mkInt("blockSize", "窗口", 3, 31, 3, "int", "slider", true, true),
                         mkInt("ksize", "Sobel 核", 3, 7, 3),
                         mkFloat("threshold", "响应阈值", 0.0, 1.0, 0.05, 0.01, true),
                         mkInt("maxPoints", "最多标记", 10, 2000, 200),
                         mkBool("heatmap", "伪彩显示", true)}};
        return i;
    }
    void setParams(const json& p) override {
        blockSize_ = oddInt(pInt(p, "blockSize", 3, 3, 31), 3, 31);
        ksize_ = oddInt(pInt(p, "ksize", 3, 3, 7), 3, 7);
        threshold_ = pNum(p, "threshold", 0.05, 0.0, 1.0);
        maxPoints_ = pInt(p, "maxPoints", 200, 10, 2000);
        heat_ = pBool(p, "heatmap", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat resp;
        cv::cornerMinEigenVal(asGray(in), resp, blockSize_, ksize_);
        double mx = 0;
        cv::minMaxLoc(resp, nullptr, &mx);

        cv::Mat norm;
        if (mx > 0) resp.convertTo(norm, CV_8U, 255.0 / mx);
        else norm = cv::Mat::zeros(resp.size(), CV_8U);

        cv::Mat canvas;
        if (heat_) cv::applyColorMap(norm, canvas, cv::COLORMAP_INFERNO);
        else cv::cvtColor(norm, canvas, cv::COLOR_GRAY2BGR);

        cv::Mat mask;
        cv::compare(resp, mx * threshold_, mask, cv::CMP_GT);
        std::vector<cv::Point> pts;
        cv::findNonZero(mask, pts);
        int drawn = 0;
        for (const auto& p : pts) {
            if (drawn >= maxPoints_) break;
            cv::circle(canvas, p, 3, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
            ++drawn;
        }
        out = canvas;
        stats["count"] = static_cast<int>(pts.size());
        stats["drawn"] = drawn;
        stats["maxResponse"] = mx;
    }
private:
    int blockSize_ = 3, ksize_ = 3, maxPoints_ = 200;
    double threshold_ = 0.05;
    bool heat_ = true;
};

// ---------- 圆点标定板 ----------
class CirclesGridOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"circles_grid", "圆点标定板", "检测",
                        {mkInt("cols", "列数", 2, 20, 4, "int", "slider", true),
                         mkInt("rows", "行数", 2, 20, 3, "int", "slider", true),
                         mkEnum("pattern", "排布", {"symmetric", "asymmetric"}, "symmetric"),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        cols_ = pInt(p, "cols", 4, 2, 20);
        rows_ = pInt(p, "rows", 3, 2, 20);
        pattern_ = pStr(p, "pattern", "symmetric");
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        const int flags = pattern_ == "asymmetric" ? cv::CALIB_CB_ASYMMETRIC_GRID
                                                   : cv::CALIB_CB_SYMMETRIC_GRID;
        std::vector<cv::Point2f> centers;
        const bool ok = cv::findCirclesGrid(asGray(in), cv::Size(cols_, rows_), centers, flags);

        cv::Mat canvas = asBGR(in);
        if (draw_ && ok) {
            for (const auto& c : centers)
                cv::circle(canvas, c, 5, accentColor(), 2, cv::LINE_AA);
        }
        out = canvas;
        stats["found"] = ok;
        stats["count"] = static_cast<int>(centers.size());
    }
private:
    int cols_ = 4, rows_ = 3;
    std::string pattern_ = "symmetric";
    bool draw_ = true;
};

// ---------- 生成 ArUco 标记图 ----------
class ArucoGenOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"aruco_gen", "生成 ArUco 标记", "检测",
                        {mkInt("id", "标记 ID", 0, 999, 0, "int", "slider", true),
                         mkInt("side", "边长 px", 100, 1200, 400, "int", "slider", true),
                         mkEnum("dict", "字典", {"4x4_50", "5x5_100", "6x6_250", "7x7_1000"}, "4x4_50"),
                         mkInt("border", "黑边位数", 0, 4, 1),
                         mkInt("margin", "白边 px", 0, 200, 40)}};
        return i;
    }
    void setParams(const json& p) override {
        id_ = pInt(p, "id", 0, 0, 999);
        side_ = pInt(p, "side", 400, 100, 1200);
        dict_ = pStr(p, "dict", "4x4_50");
        border_ = pInt(p, "border", 1, 0, 4);
        margin_ = pInt(p, "margin", 40, 0, 200);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::aruco::Dictionary dict = cv::aruco::getPredefinedDictionary(dictOf(dict_));
        const int maxId = dict.bytesList.rows - 1;
        const int id = std::min(id_, maxId);
        cv::Mat marker;
        cv::aruco::generateImageMarker(dict, id, side_, marker, border_);
        if (marker.channels() == 1) cv::cvtColor(marker, out, cv::COLOR_GRAY2BGR);
        else out = marker;
        // 打印用的静默区：marker 自身不带白边，需要时补一圈纯白
        if (margin_ > 0)
            cv::copyMakeBorder(out, out, margin_, margin_, margin_, margin_,
                               cv::BORDER_CONSTANT, cv::Scalar::all(255));
        stats["id"] = id;
        stats["side"] = side_;
        stats["outWidth"] = out.cols;
        stats["maxId"] = maxId;
    }
private:
    static cv::aruco::PredefinedDictionaryType dictOf(const std::string& name) {
        if (name == "5x5_100") return cv::aruco::DICT_5X5_100;
        if (name == "6x6_250") return cv::aruco::DICT_6X6_250;
        if (name == "7x7_1000") return cv::aruco::DICT_7X7_1000;
        return cv::aruco::DICT_4X4_50;
    }
    int id_ = 0, side_ = 400, border_ = 1, margin_ = 40;
    std::string dict_ = "4x4_50";
};

// ---------- 特征点匹配（与模板比） ----------
class FeatureMatchOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"feature_match", "特征匹配", "匹配",
                        {assetParam(),
                         mkInt("features", "特征点数", 50, 4000, 500, "int", "slider", true),
                         mkFloat("ratio", "比值阈值", 0.5, 0.95, 0.75, 0.01, true),
                         mkInt("minInliers", "最少内点", 0, 100, 8, "int", "slider", true),
                         mkBool("draw", "绘制匹配", true)}};
        return i;
    }
    void setParams(const json& p) override {
        assetId_ = pStr(p, "asset", "");
        features_ = pInt(p, "features", 500, 50, 4000);
        ratio_ = pNum(p, "ratio", 0.75, 0.5, 0.95);
        minInliers_ = pInt(p, "minInliers", 8, 0, 100);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat ref = AssetStore::instance().image(assetId_);
        if (ref.empty()) {
            out = in;
            stats["error"] = "模板缺失: " + assetId_;
            return;
        }
        cv::Mat g1 = asGray(ref), g2 = asGray(in);
        auto sift = cv::SIFT::create(features_);
        std::vector<cv::KeyPoint> k1, k2;
        cv::Mat d1, d2;
        sift->detectAndCompute(g1, cv::noArray(), k1, d1);
        sift->detectAndCompute(g2, cv::noArray(), k2, d2);
        if (d1.empty() || d2.empty()) {
            out = in;
            stats["error"] = "特征点不足";
            stats["kpt1"] = static_cast<int>(k1.size());
            stats["kpt2"] = static_cast<int>(k2.size());
            return;
        }

        cv::BFMatcher matcher(cv::NORM_L2);
        std::vector<std::vector<cv::DMatch>> knn;
        matcher.knnMatch(d1, d2, knn, 2);
        std::vector<cv::DMatch> good;
        for (const auto& pair : knn) {
            if (pair.size() == 2 && pair[0].distance < ratio_ * pair[1].distance)
                good.push_back(pair[0]);
        }

        // ---- RANSAC 单应：过滤误匹配 + 模板四角定位框 ----
        // good matches 里混着错配（ratio 筛不干净），findHomography 用内点
        // 估计模板到当前帧的透视变换，统计内点数并反算目标四角
        int inliers = 0;
        cv::Point2f center(-1, -1);
        if (static_cast<int>(good.size()) >= 4) {
            std::vector<cv::Point2f> src, dst;
            src.reserve(good.size());
            dst.reserve(good.size());
            for (const auto& m : good) {
                src.push_back(k1[m.queryIdx].pt);
                dst.push_back(k2[m.trainIdx].pt);
            }
            cv::Mat H = cv::findHomography(src, dst, cv::RANSAC, 3.0);
            if (!H.empty()) {
                std::vector<cv::Point2f> proj;
                cv::perspectiveTransform(src, proj, H);
                for (size_t i = 0; i < src.size(); ++i)
                    if (cv::norm(proj[i] - dst[i]) < 3.0) ++inliers;
                stats["inliers"] = inliers;
                stats["inlierRatio"] =
                    static_cast<double>(inliers) / std::max<size_t>(1, good.size());

                std::vector<cv::Point2f> corners = {
                    {0.f, 0.f}, {static_cast<float>(g1.cols), 0.f},
                    {static_cast<float>(g1.cols), static_cast<float>(g1.rows)},
                    {0.f, static_cast<float>(g1.rows)}};
                std::vector<cv::Point2f> mapped;
                cv::perspectiveTransform(corners, mapped, H);
                for (const auto& c : mapped) center += c;
                center *= 0.25f;
                stats["centerX"] = center.x;
                stats["centerY"] = center.y;

                if (draw_) {
                    // 定位框画在 drawMatches 拼接图的右侧（当前帧区域偏移 g1.cols）
                    std::vector<cv::Point> poly;
                    for (const auto& c : mapped)
                        poly.emplace_back(static_cast<int>(c.x) + g1.cols,
                                          static_cast<int>(c.y));
                    cv::polylines(out, poly, true, cv::Scalar(0, 220, 120), 2, cv::LINE_AA);
                    std::ostringstream oss;
                    oss << "inliers " << inliers << "/" << good.size();
                    cv::putText(out, oss.str(),
                                cv::Point(static_cast<int>(center.x) + g1.cols - 60,
                                          static_cast<int>(center.y) + 4),
                                cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 220, 120),
                                2, cv::LINE_AA);
                }
            } else {
                stats["homography"] = false;
            }
        }
        stats["matched"] = static_cast<int>(good.size());
        stats["hit"] = inliers >= minInliers_;   // 命中：单应内点数达标

        if (draw_) {
            cv::drawMatches(g1, k1, g2, k2, good, out, cv::Scalar(0, 220, 120),
                            cv::Scalar(120, 130, 150), std::vector<char>(),
                            cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);
        } else {
            out = in;
        }
        stats["kpt1"] = static_cast<int>(k1.size());
        stats["kpt2"] = static_cast<int>(k2.size());
        stats["count"] = static_cast<int>(good.size());
        if (!assetId_.empty()) {
            auto meta = AssetStore::instance().meta(assetId_);
            if (meta.is_object()) stats["template"] = meta.value("name", assetId_);
        }
    }
private:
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
    std::string assetId_;
    int features_ = 500;
    double ratio_ = 0.75;
    int minInliers_ = 8;
    bool draw_ = true;
};

// ---------- 点集霍夫 ----------
class HoughPointSetOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"hough_pointset", "点集霍夫", "检测",
                        {mkInt("threshold", "投票阈值", 1, 500, 20, "int", "slider", true),
                         mkInt("maxPoints", "参与点数", 100, 20000, 4000, "int", "slider", true),
                         mkInt("maxCount", "最多直线", 1, 100, 20),
                         mkEnum("prep", "预处理", {"otsu", "canny"}, "otsu"),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        threshold_ = pInt(p, "threshold", 20, 1, 500);
        maxPoints_ = pInt(p, "maxPoints", 4000, 100, 20000);
        maxCount_ = pInt(p, "maxCount", 20, 1, 100);
        prep_ = pStr(p, "prep", "otsu");
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), edges;
        if (prep_ == "otsu") cv::threshold(gray, edges, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        else cv::Canny(gray, edges, 50, 150);
        std::vector<cv::Point> nz;
        cv::findNonZero(edges, nz);
        if (nz.empty()) {
            out = in;
            stats["count"] = 0;
            return;
        }
        const int stride = std::max(1, static_cast<int>(nz.size()) / maxPoints_);
        std::vector<cv::Point2f> pts;
        pts.reserve(nz.size() / stride + 1);
        for (size_t i = 0; i < nz.size(); i += stride)
            pts.emplace_back(static_cast<float>(nz[i].x), static_cast<float>(nz[i].y));

        std::vector<cv::Vec3f> lines;
        const double diag = std::hypot(gray.cols, gray.rows);
        cv::HoughLinesPointSet(pts, lines, maxCount_, threshold_, 0, diag, 1.0,
                               0.0, CV_PI, CV_PI / 180.0);

        cv::Mat canvas = asBGR(in);
        int n = 0;
        for (const auto& l : lines) {
            const float rho = l[0], theta = l[1];
            const double a = std::cos(theta), b = std::sin(theta);
            const cv::Point2f p0(rho * a, rho * b);
            cv::Point p1(cvRound(p0.x + 2000 * (-b)), cvRound(p0.y + 2000 * a));
            cv::Point p2(cvRound(p0.x - 2000 * (-b)), cvRound(p0.y - 2000 * a));
            cv::clipLine(in.size(), p1, p2);
            if (draw_) cv::line(canvas, p1, p2, accentColor(), 2, cv::LINE_AA);
            ++n;
        }
        out = canvas;
        stats["points"] = static_cast<int>(pts.size());
        stats["count"] = n;
    }
private:
    int threshold_ = 20, maxPoints_ = 4000, maxCount_ = 20;
    std::string prep_ = "otsu";
    bool draw_ = true;
};

// ---------- 棋盘格校验 ----------
class ChessboardCheckOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"chessboard_check", "棋盘格校验", "检测",
                        {mkInt("cols", "内角点列", 2, 30, 9, "int", "slider", true),
                         mkInt("rows", "内角点行", 2, 30, 6, "int", "slider", true)}};
        return i;
    }
    void setParams(const json& p) override {
        cols_ = pInt(p, "cols", 9, 2, 30);
        rows_ = pInt(p, "rows", 6, 2, 30);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        const bool ok = cv::checkChessboard(asGray(in), cv::Size(cols_, rows_));
        cv::Mat canvas = asBGR(in);
        drawTag(canvas, cv::Point(12, 28), ok ? "CHESSBOARD OK" : "NO CHESSBOARD",
                ok ? cv::Scalar(0, 220, 120) : cv::Scalar(64, 64, 235), 0.6);
        out = canvas;
        stats["found"] = ok;
        stats["pattern"] = {cols_, rows_};
    }
private:
    int cols_ = 9, rows_ = 6;
};

// ---------- 棋盘格清晰度 ----------
class ChessboardSharpOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"chessboard_sharp", "棋盘清晰度", "检测",
                        {mkInt("cols", "内角点列", 2, 30, 9, "int", "slider", true),
                         mkInt("rows", "内角点行", 2, 30, 6, "int", "slider", true),
                         mkBool("draw", "绘制角点", true)}};
        return i;
    }
    void setParams(const json& p) override {
        cols_ = pInt(p, "cols", 9, 2, 30);
        rows_ = pInt(p, "rows", 6, 2, 30);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in);
        std::vector<cv::Point2f> corners;
        const bool ok = cv::findChessboardCorners(gray, cv::Size(cols_, rows_), corners);
        cv::Mat canvas = asBGR(in);
        if (!ok) {
            drawTag(canvas, cv::Point(12, 28), "NO CHESSBOARD", cv::Scalar(64, 64, 235), 0.6);
            out = canvas;
            stats["found"] = false;
            return;
        }
        const cv::Scalar s = cv::estimateChessboardSharpness(gray, cv::Size(cols_, rows_), corners);
        if (draw_) {
            for (const auto& c : corners) cv::circle(canvas, c, 4, accentColor(), 2, cv::LINE_AA);
            drawTag(canvas, cv::Point(12, 28), "sharp " + fmtNum(s[0], 2) + " px",
                    cv::Scalar(210, 220, 235), 0.6);
        }
        out = canvas;
        stats["found"] = true;
        stats["overall"] = s[0];
        stats["vertical"] = s[1];
        stats["horizontal"] = s[2];
        stats["corners"] = static_cast<int>(corners.size());
    }
private:
    int cols_ = 9, rows_ = 6;
    bool draw_ = true;
};

// ---------- 颜色反投影 ----------
// 从参考模板提取 HSV 的 H-S 二维直方图，calcBackProject 在当前帧上逐像素
// 求"该颜色出现概率"，用于按颜色分布定位相似区域（与 compare_hist 的区别：
// compare_hist 给整图一个分数，backproject 给出每个像素的响应图）
class BackprojectOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"backproject", "颜色反投影", "匹配",
                        {assetParam(),
                         mkInt("bins", "直方图分箱", 8, 64, 32, "int", "slider", true),
                         mkInt("thresh", "响应阈值", 0, 255, 60, "int", "slider", true),
                         mkFloat("alpha", "热图浓度", 0.0, 1.0, 0.45, 0.05, true),
                         mkBool("draw", "画命中框", true)}};
        return i;
    }
    void setParams(const json& p) override {
        assetId_ = pStr(p, "asset", "");
        bins_ = pInt(p, "bins", 32, 8, 64);
        thresh_ = pInt(p, "thresh", 60, 0, 255);
        alpha_ = pNum(p, "alpha", 0.45, 0.0, 1.0);
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat ref = AssetStore::instance().image(assetId_);
        if (ref.empty()) {
            out = in;
            stats["error"] = "参考模板缺失: " + assetId_;
            return;
        }

        cv::Mat refHSV, curHSV;
        cv::cvtColor(asBGR(ref), refHSV, cv::COLOR_BGR2HSV);
        cv::cvtColor(asBGR(in), curHSV, cv::COLOR_BGR2HSV);

        // 参考图 H-S 2D 直方图，归一化到 0~255 作为概率查找表
        const int channels[] = {0, 1};
        const int histSize[] = {bins_, bins_};
        const float hr[] = {0, 180}, sr[] = {0, 256};
        const float* ranges[] = {hr, sr};
        cv::Mat hist;
        cv::calcHist(&refHSV, 1, channels, cv::Mat(), hist, 2, histSize, ranges);
        cv::normalize(hist, hist, 0, 255, cv::NORM_MINMAX);

        cv::Mat bp;
        cv::calcBackProject(&curHSV, 1, channels, hist, bp, ranges);
        cv::Mat mask;
        cv::threshold(bp, mask, thresh_, 255, cv::THRESH_BINARY);
        const int hits = cv::countNonZero(mask);
        stats["hitRatio"] = static_cast<double>(hits) / std::max(1, bp.rows * bp.cols);
        stats["hitPixels"] = hits;

        // 响应热图叠加
        cv::Mat canvas = asBGR(in);
        cv::Mat nrm;
        cv::normalize(bp, nrm, 0, 255, cv::NORM_MINMAX);
        nrm.convertTo(nrm, CV_8U);
        cv::Mat heat;
        cv::applyColorMap(nrm, heat, cv::COLORMAP_HOT);
        cv::addWeighted(heat, alpha_, canvas, 1.0 - alpha_, 0, canvas);

        // 最大连通域外接框：命中判定与是否绘制解耦（供节点"命中/未命中"徽标）
        bool found = false;
        if (hits > 0) {
            cv::Mat grown;
            cv::morphologyEx(mask, grown, cv::MORPH_CLOSE,
                             cv::getStructuringElement(cv::MORPH_RECT, {9, 9}));
            std::vector<std::vector<cv::Point>> cs;
            cv::findContours(grown, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            if (!cs.empty()) {
                size_t best = 0;
                double bestArea = 0;
                for (size_t i = 0; i < cs.size(); ++i) {
                    const double a = cv::contourArea(cs[i]);
                    if (a > bestArea) { bestArea = a; best = i; }
                }
                if (bestArea > 0) {
                    found = true;
                    const cv::Rect r = cv::boundingRect(cs[best]);
                    if (draw_) cv::rectangle(canvas, r, cv::Scalar(0, 220, 120), 2);
                    stats["x"] = r.x; stats["y"] = r.y;
                    stats["w"] = r.width; stats["h"] = r.height;
                }
            }
        }
        stats["hit"] = found;
        out = canvas;
        if (!assetId_.empty()) {
            auto meta = AssetStore::instance().meta(assetId_);
            if (meta.is_object()) stats["template"] = meta.value("name", assetId_);
        }
    }
private:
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
    std::string assetId_;
    int bins_ = 32, thresh_ = 60;
    double alpha_ = 0.45;
    bool draw_ = true;
};

inline void registerDetectOps(Registry& r) {
    r.add("contour",       [] { return std::make_unique<ContourOp>(); });
    r.add("hough_lines",   [] { return std::make_unique<HoughLinesOp>(); });
    r.add("hough_circles", [] { return std::make_unique<HoughCirclesOp>(); });
    r.add("qrcode",        [] { return std::make_unique<QrCodeOp>(); });
    r.add("harris",        [] { return std::make_unique<HarrisOp>(); });
    r.add("shi_tomasi",    [] { return std::make_unique<ShiTomasiOp>(); });
    r.add("fast",          [] { return std::make_unique<FastOp>(); });
    r.add("blob",          [] { return std::make_unique<BlobOp>(); });
    r.add("mser",          [] { return std::make_unique<MserOp>(); });
    r.add("orb",           [] { return std::make_unique<OrbOp>(); });
    r.add("sift",          [] { return std::make_unique<SiftOp>(); });
    r.add("corner_subpix", [] { return std::make_unique<CornerSubPixOp>(); });
    r.add("chessboard",    [] { return std::make_unique<ChessboardOp>(); });
    r.add("aruco",         [] { return std::make_unique<ArucoOp>(); });
    r.add("hough_lines_std", [] { return std::make_unique<HoughLinesStdOp>(); });
    r.add("corner_eigen",    [] { return std::make_unique<CornerEigenOp>(); });
    r.add("circles_grid",    [] { return std::make_unique<CirclesGridOp>(); });
    r.add("aruco_gen",       [] { return std::make_unique<ArucoGenOp>(); });
    r.add("feature_match",   [] { return std::make_unique<FeatureMatchOp>(); });
    r.add("backproject",     [] { return std::make_unique<BackprojectOp>(); });
    r.add("hough_pointset",     [] { return std::make_unique<HoughPointSetOp>(); });
    r.add("chessboard_check",   [] { return std::make_unique<ChessboardCheckOp>(); });
    r.add("chessboard_sharp",   [] { return std::make_unique<ChessboardSharpOp>(); });
}

} // namespace ops
