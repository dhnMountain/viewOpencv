#pragma once
#include "param.h"

#include <opencv2/geometry/2d.hpp>   // OpenCV 5: DistanceTypes (DIST_L2) 在 geometry 模块
#include <opencv2/imgproc.hpp>

namespace ops {

// ==================== 形态学 ====================

// ---------- 形态学操作 ----------
class MorphOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"morph", "形态学", "形态学",
                        {mkEnum("mode", "操作",
                                {"open", "close", "erode", "dilate", "gradient", "tophat", "blackhat"},
                                "open", true),
                         mkInt("ksize", "核大小", 1, 63, 5, "int", "slider", true, true),
                         mkEnum("shape", "核形状", {"rect", "ellipse", "cross"}, "rect"),
                         mkInt("iterations", "迭代次数", 1, 10, 1)}};
        return i;
    }

    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "open");
        ksize_ = oddInt(pInt(p, "ksize", 5, 1, 63), 1, 63);
        shape_ = pStr(p, "shape", "rect");
        iterations_ = pInt(p, "iterations", 1, 1, 10);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        int op = cv::MORPH_OPEN;
        if (mode_ == "close") op = cv::MORPH_CLOSE;
        else if (mode_ == "erode") op = cv::MORPH_ERODE;
        else if (mode_ == "dilate") op = cv::MORPH_DILATE;
        else if (mode_ == "gradient") op = cv::MORPH_GRADIENT;
        else if (mode_ == "tophat") op = cv::MORPH_TOPHAT;
        else if (mode_ == "blackhat") op = cv::MORPH_BLACKHAT;

        int shape = cv::MORPH_RECT;
        if (shape_ == "ellipse") shape = cv::MORPH_ELLIPSE;
        else if (shape_ == "cross") shape = cv::MORPH_CROSS;

        cv::Mat kernel = cv::getStructuringElement(shape, cv::Size(ksize_, ksize_));
        cv::morphologyEx(in, out, op, kernel, cv::Point(-1, -1), iterations_);

        stats["mode"] = mode_;
        stats["ksize"] = ksize_;
    }

private:
    std::string mode_ = "open", shape_ = "rect";
    int ksize_ = 5, iterations_ = 1;
};

// ---------- 距离变换 ----------
class DistanceOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"distance", "距离变换", "形态学",
                        {mkBool("normalize", "归一化显示", true),
                         mkEnum("type", "距离类型", {"l2", "l1", "c"}, "l2", true)}};
        return i;
    }
    void setParams(const json& p) override {
        norm_ = pBool(p, "normalize", true);
        type_ = pStr(p, "type", "l2");
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), bin, dst;
        cv::threshold(gray, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        const int dt = type_ == "l1" ? cv::DIST_L1 : type_ == "c" ? cv::DIST_C : cv::DIST_L2;
        cv::distanceTransform(bin, dst, dt, 5);
        if (norm_) cv::normalize(dst, out, 0, 255, cv::NORM_MINMAX, CV_8U);
        else dst.convertTo(out, CV_8U);
        double mx = 0;
        cv::minMaxLoc(dst, nullptr, &mx);
        stats["maxDist"] = mx;
    }

private:
    bool norm_ = true;
    std::string type_ = "l2";
};

// ---------- 连通域分析 ----------
class ConnectedOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"connected", "连通域", "形态学",
                        {mkInt("minArea", "最小面积", 0, 200000, 100, "int", "slider", true),
                         mkBool("colorize", "随机上色", true),
                         mkBool("draw", "画框", true)}};
        return i;
    }
    void setParams(const json& p) override {
        minArea_ = pInt(p, "minArea", 100, 0, 200000);
        colorize_ = pBool(p, "colorize", true);
        draw_ = pBool(p, "draw", true);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), bin, labels, cstats, centroids;
        cv::threshold(gray, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        int n = cv::connectedComponentsWithStats(bin, labels, cstats, centroids, 8, CV_32S);

        cv::Mat canvas = asBGR(in);
        int kept = 0;
        for (int i = 1; i < n; ++i) {   // 0 号是背景
            int area = cstats.at<int>(i, cv::CC_STAT_AREA);
            if (area < minArea_) continue;
            ++kept;
            cv::Rect r(cstats.at<int>(i, cv::CC_STAT_LEFT), cstats.at<int>(i, cv::CC_STAT_TOP),
                       cstats.at<int>(i, cv::CC_STAT_WIDTH), cstats.at<int>(i, cv::CC_STAT_HEIGHT));
            cv::Scalar color = colorize_
                ? cv::Scalar((i * 47) % 200 + 55, (i * 91) % 200 + 55, (i * 137) % 200 + 55)
                : accentColor();
            if (colorize_) {
                cv::Mat mask = (labels == i);
                canvas.setTo(color, mask);
            }
            if (draw_) {
                cv::rectangle(canvas, r, color, 2);
                drawTag(canvas, cv::Point(r.x, r.y - 6), fmtNum(area, 0), color);
            }
        }
        out = canvas;
        stats["count"] = kept;
        stats["total"] = n - 1;
    }

private:
    int minArea_ = 100;
    bool colorize_ = true, draw_ = true;
};

// ---------- 漫水填充 ----------
class FloodFillOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"floodfill", "漫水填充", "形态学",
                        {mkInt("x", "种子 X %", 0, 100, 50, "int", "slider", true),
                         mkInt("y", "种子 Y %", 0, 100, 50, "int", "slider", true),
                         mkInt("loDiff", "下限差", 0, 255, 10),
                         mkInt("upDiff", "上限差", 0, 255, 10),
                         mkInt("r", "填充 R", 0, 255, 0),
                         mkInt("g", "填充 G", 0, 255, 220),
                         mkInt("b", "填充 B", 0, 255, 120)}};
        return i;
    }
    void setParams(const json& p) override {
        x_ = pInt(p, "x", 50, 0, 100);
        y_ = pInt(p, "y", 50, 0, 100);
        loDiff_ = pInt(p, "loDiff", 10, 0, 255);
        upDiff_ = pInt(p, "upDiff", 10, 0, 255);
        r_ = pInt(p, "r", 0, 0, 255);
        g_ = pInt(p, "g", 220, 0, 255);
        b_ = pInt(p, "b", 120, 0, 255);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat canvas = asBGR(in);
        cv::Point seed(std::clamp(canvas.cols * x_ / 100, 0, canvas.cols - 1),
                       std::clamp(canvas.rows * y_ / 100, 0, canvas.rows - 1));
        int area = cv::floodFill(canvas, seed, cv::Scalar(b_, g_, r_), nullptr,
                                 cv::Scalar::all(loDiff_), cv::Scalar::all(upDiff_), 4);
        out = canvas;
        stats["area"] = area;
    }

private:
    int x_ = 50, y_ = 50, loDiff_ = 10, upDiff_ = 10, r_ = 0, g_ = 220, b_ = 120;
};

inline void registerMorphOps(Registry& r) {
    r.add("morph",     [] { return std::make_unique<MorphOp>(); });
    r.add("distance",  [] { return std::make_unique<DistanceOp>(); });
    r.add("connected", [] { return std::make_unique<ConnectedOp>(); });
    r.add("floodfill", [] { return std::make_unique<FloodFillOp>(); });
}

} // namespace ops
