#pragma once
#include "param.h"

#include <opencv2/features.hpp>
#include <opencv2/geometry/2d.hpp>   // OpenCV 5: contourArea / boundingRect 在 geometry 模块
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
                         mkBool("draw", "画框", true)}};
        return i;
    }

    void setParams(const json& p) override {
        prep_ = pStr(p, "prep", "otsu");
        mode_ = pStr(p, "mode", "external");
        minArea_ = pInt(p, "minArea", 100, 0, 200000);
        maxCount_ = pInt(p, "maxCount", 20, 1, 200);
        draw_ = pBool(p, "draw", true);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), bin;
        if (prep_ == "canny") cv::Canny(gray, bin, 50, 150);
        else if (prep_ == "raw") bin = gray;
        else cv::threshold(gray, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(bin, contours,
                         mode_ == "all" ? cv::RETR_LIST : cv::RETR_EXTERNAL,
                         cv::CHAIN_APPROX_SIMPLE);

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
    bool draw_ = true;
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
        out = canvas;
        stats["count"] = static_cast<int>(lines.size());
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

        cv::Mat canvas = asBGR(in);
        if (draw_) {
            for (const auto& c : circles) {
                cv::Point center(cvRound(c[0]), cvRound(c[1]));
                int radius = cvRound(c[2]);
                cv::circle(canvas, center, radius, accentColor(), 2, cv::LINE_AA);
                cv::circle(canvas, center, 2, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
            }
        }
        out = canvas;
        stats["count"] = static_cast<int>(circles.size());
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
}

} // namespace ops
