#pragma once
#include "param.h"

#include <opencv2/imgproc.hpp>

namespace ops {

// ==================== 分析 ====================

// ---------- 直方图 ----------
class HistOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"hist", "直方图", "分析",
                        {mkInt("bins", "分箱数", 16, 256, 64, "int", "slider", true),
                         mkBool("cumulative", "累积", false)}};
        return i;
    }
    void setParams(const json& p) override {
        bins_ = pInt(p, "bins", 64, 16, 256);
        cumulative_ = pBool(p, "cumulative", false);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in);
        int histSize[1] = {bins_};
        float range[2] = {0.0f, 256.0f};
        const float* ranges[1] = {range};
        int channels[1] = {0};

        cv::Mat hist;
        cv::calcHist(&gray, 1, channels, cv::Mat(), hist, 1, histSize, ranges);
        if (cumulative_) {
            for (int i = 1; i < bins_; ++i) hist.at<float>(i) += hist.at<float>(i - 1);
        }

        const int W = 512, H = 256, PAD = 12;
        cv::Mat canvas(H, W, CV_8UC3, cv::Scalar(24, 26, 32));
        double mx = 0;
        cv::minMaxLoc(hist, nullptr, &mx);
        for (int i = 0; i < bins_; ++i) {
            int x0 = i * W / bins_;
            int x1 = (i + 1) * W / bins_;
            int hgt = mx > 0 ? static_cast<int>(hist.at<float>(i) / mx * (H - PAD * 2)) : 0;
            cv::rectangle(canvas, cv::Rect(x0, H - PAD - hgt, std::max(1, x1 - x0 - 1), hgt),
                          accentColor(), cv::FILLED);
        }
        cv::line(canvas, cv::Point(0, H - PAD), cv::Point(W, H - PAD),
                 cv::Scalar(80, 88, 100), 1);
        drawTag(canvas, cv::Point(8, 20), "bins " + std::to_string(bins_),
                cv::Scalar(180, 190, 205), 0.45);
        out = canvas;

        stats["bins"] = bins_;
        stats["peak"] = mx;
    }

private:
    int bins_ = 64;
    bool cumulative_ = false;
};

// ---------- 图像统计 ----------
class StatsOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"stats", "图像统计", "分析", {}};
        return i;
    }
    void setParams(const json&) override {}

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Scalar mean, stddev;
        cv::meanStdDev(in, mean, stddev);
        cv::Mat gray = asGray(in);
        double mn = 0, mx = 0;
        cv::minMaxLoc(gray, &mn, &mx);

        stats["width"] = in.cols;
        stats["height"] = in.rows;
        stats["channels"] = in.channels();
        stats["mean"] = mean[0];
        stats["std"] = stddev[0];
        stats["min"] = mn;
        stats["max"] = mx;
        stats["nonzero"] = cv::countNonZero(gray);
        out = in.clone();
    }
};

// ---------- 颜色聚类 ----------
class KmeansOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"kmeans", "颜色聚类", "分析",
                        {mkInt("k", "簇数", 2, 12, 5, "int", "slider", true),
                         mkInt("attempts", "尝试次数", 1, 5, 2),
                         mkInt("maxSide", "处理边长", 120, 640, 320, "int", "slider", false)}};
        return i;
    }
    void setParams(const json& p) override {
        k_ = pInt(p, "k", 5, 2, 12);
        attempts_ = pInt(p, "attempts", 2, 1, 5);
        maxSide_ = pInt(p, "maxSide", 320, 120, 640);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        // 全分辨率跑 K-means 太慢，先缩到 maxSide 再回贴
        double scale = std::min(1.0, static_cast<double>(maxSide_) / std::max(in.cols, in.rows));
        cv::Mat small;
        if (scale < 1.0) cv::resize(in, small, cv::Size(), scale, scale, cv::INTER_NEAREST);
        else small = in;

        cv::Mat data = small.reshape(1, small.rows * small.cols);
        cv::Mat samples;
        data.convertTo(samples, CV_32F);

        cv::Mat labels, centers;
        cv::kmeans(samples, k_, labels,
                   cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 10, 1.0),
                   attempts_, cv::KMEANS_PP_CENTERS, centers);

        cv::Mat quantized(samples.size(), samples.type());
        for (int i = 0; i < samples.rows; ++i) {
            centers.row(labels.at<int>(i)).copyTo(quantized.row(i));
        }

        cv::Mat q8;
        quantized.convertTo(q8, CV_8U);
        cv::Mat result = q8.reshape(small.channels(), small.rows);

        if (scale < 1.0) cv::resize(result, out, in.size(), 0, 0, cv::INTER_NEAREST);
        else out = result;

        stats["k"] = k_;
        stats["scale"] = scale;
    }

private:
    int k_ = 5, attempts_ = 2, maxSide_ = 320;
};

// ---------- 傅里叶频谱 ----------
class DftOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"dft", "频谱", "分析", {mkBool("logScale", "对数刻度", true)}};
        return i;
    }
    void setParams(const json& p) override { logScale_ = pBool(p, "logScale", true); }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in);
        // 补零到 DFT 最优尺寸，避免大质因数导致变慢
        int m = cv::getOptimalDFTSize(gray.rows);
        int n = cv::getOptimalDFTSize(gray.cols);
        cv::Mat padded;
        cv::copyMakeBorder(gray, padded, 0, m - gray.rows, 0, n - gray.cols,
                           cv::BORDER_CONSTANT, cv::Scalar::all(0));

        cv::Mat f;
        padded.convertTo(f, CV_32F);
        cv::Mat planes[] = {f, cv::Mat::zeros(f.size(), CV_32F)};
        cv::Mat complex;
        cv::merge(planes, 2, complex);
        cv::dft(complex, complex);
        cv::split(complex, planes);
        cv::magnitude(planes[0], planes[1], planes[0]);

        cv::Mat mag = planes[0];
        if (logScale_) {
            mag += cv::Scalar::all(1);
            cv::log(mag, mag);
        }

        // 低频移到中心
        int cx = mag.cols / 2, cy = mag.rows / 2;
        cv::Mat q0(mag, cv::Rect(0, 0, cx, cy));
        cv::Mat q1(mag, cv::Rect(cx, 0, cx, cy));
        cv::Mat q2(mag, cv::Rect(0, cy, cx, cy));
        cv::Mat q3(mag, cv::Rect(cx, cy, cx, cy));
        cv::Mat tmp;
        q0.copyTo(tmp); q3.copyTo(q0); tmp.copyTo(q3);
        q1.copyTo(tmp); q2.copyTo(q1); tmp.copyTo(q2);

        cv::Mat norm;
        cv::normalize(mag, norm, 0, 255, cv::NORM_MINMAX, CV_8U);
        cv::resize(norm, out, in.size(), 0, 0, cv::INTER_LINEAR);
        stats["paddedWidth"] = n;
        stats["paddedHeight"] = m;
    }

private:
    bool logScale_ = true;
};

inline void registerAnalysisOps(Registry& r) {
    r.add("hist",   [] { return std::make_unique<HistOp>(); });
    r.add("stats",  [] { return std::make_unique<StatsOp>(); });
    r.add("kmeans", [] { return std::make_unique<KmeansOp>(); });
    r.add("dft",    [] { return std::make_unique<DftOp>(); });
}

} // namespace ops
