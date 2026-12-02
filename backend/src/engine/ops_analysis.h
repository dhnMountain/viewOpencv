#pragma once
#include "assets.h"
#include "param.h"

#include <algorithm>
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

// ---------- 积分图 ----------
class IntegralOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"integral", "积分图", "分析",
                        {mkBool("normalize", "归一化显示", true),
                         mkEnum("mode", "输出", {"image", "stats"}, "image", true)}};
        return i;
    }
    void setParams(const json& p) override {
        norm_ = pBool(p, "normalize", true);
        mode_ = pStr(p, "mode", "image");
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), integ;
        cv::integral(gray, integ, CV_32F);
        const double total = integ.at<float>(integ.rows - 1, integ.cols - 1);
        const double mean = total / static_cast<double>(gray.total());

        if (mode_ == "stats") {
            // 只输出统计：用一张小卡片显示总量与均值，方便串到下一级
            cv::Mat canvas(120, 420, CV_8UC3, cv::Scalar(24, 26, 32));
            drawTag(canvas, cv::Point(14, 40), "sum  " + fmtNum(total, 0),
                    cv::Scalar(200, 210, 225), 0.7);
            drawTag(canvas, cv::Point(14, 84), "mean " + fmtNum(mean, 2),
                    cv::Scalar(200, 210, 225), 0.7);
            out = canvas;
        } else {
            if (norm_) cv::normalize(integ, out, 0, 255, cv::NORM_MINMAX, CV_8U);
            else integ.convertTo(out, CV_8U);
        }
        stats["sum"] = total;
        stats["mean"] = mean;
    }
private:
    bool norm_ = true;
    std::string mode_ = "image";
};

// ---------- 直方图比较 ----------
class CompareHistOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"compare_hist", "直方图比较", "匹配",
                        {assetParam(),
                         mkEnum("method", "度量", {"corr", "chi", "intersect", "bhatt"}, "corr", true),
                         mkInt("bins", "分箱数", 8, 256, 64, "int", "slider", true),
                         mkFloat("threshold", "命中阈值", 0.0, 1.0, 0.5, 0.01, true)}};
        return i;
    }
    void setParams(const json& p) override {
        assetId_ = pStr(p, "asset", "");
        method_ = pStr(p, "method", "corr");
        bins_ = pInt(p, "bins", 64, 8, 256);
        threshold_ = pNum(p, "threshold", 0.5, 0.0, 1.0);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat ref = AssetStore::instance().image(assetId_);
        if (ref.empty()) {
            out = in;
            stats["error"] = "模板缺失: " + assetId_;
            return;
        }
        cv::Mat h1 = histOf(asGray(ref)), h2 = histOf(asGray(in));
        const int m = method_ == "chi"       ? cv::HISTCMP_CHISQR
                    : method_ == "intersect" ? cv::HISTCMP_INTERSECT
                    : method_ == "bhatt"     ? cv::HISTCMP_BHATTACHARYYA
                                             : cv::HISTCMP_CORREL;
        const double score = cv::compareHist(h1, h2, m);

        // 两条曲线叠在一张图上对比
        const int W = 512, H = 240, PAD = 16;
        cv::Mat canvas(H, W, CV_8UC3, cv::Scalar(24, 26, 32));
        double mx = 0;
        mx = std::max(mx, static_cast<double>(*std::max_element(h1.begin<float>(), h1.end<float>())));
        mx = std::max(mx, static_cast<double>(*std::max_element(h2.begin<float>(), h2.end<float>())));
        auto plot = [&](const cv::Mat& h, const cv::Scalar& c) {
            std::vector<cv::Point> pts;
            for (int i = 0; i < bins_; ++i) {
                const float v = h.at<float>(i);
                pts.emplace_back(i * W / std::max(1, bins_ - 1),
                                 H - PAD - static_cast<int>(mx > 0 ? v / mx * (H - PAD * 2) : 0));
            }
            cv::polylines(canvas, pts, false, c, 2, cv::LINE_AA);
        };
        plot(h1, cv::Scalar(120, 120, 130));
        plot(h2, accentColor());
        drawTag(canvas, cv::Point(12, 22), "score " + fmtNum(score, 4),
                cv::Scalar(210, 220, 235), 0.55);
        out = canvas;
        stats["score"] = score;
        stats["method"] = method_;
        // 命中判定按度量方向：corr 相关性越大越好、bhatt 距离越小越好；
        // chi/intersect 分数无固定界，不输出 hit（节点不显示命中状态）
        if (method_ == "corr") stats["hit"] = score >= threshold_;
        else if (method_ == "bhatt") stats["hit"] = score <= threshold_;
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
    cv::Mat histOf(const cv::Mat& gray) {
        int histSize[1] = {bins_};
        float range[2] = {0.0f, 256.0f};
        const float* ranges[1] = {range};
        int channels[1] = {0};
        cv::Mat h;
        cv::calcHist(&gray, 1, channels, cv::Mat(), h, 1, histSize, ranges);
        cv::normalize(h, h, 0, 1, cv::NORM_MINMAX);
        return h;
    }
    std::string assetId_, method_ = "corr";
    int bins_ = 64;
    double threshold_ = 0.5;
};

// ---------- 投影（行列和） ----------
class ReduceOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"projection", "投影曲线", "分析",
                        {mkEnum("mode", "投影方向", {"both", "row", "col"}, "both", true),
                         mkBool("binary", "先二值化", true)}};
        return i;
    }
    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "both");
        bin_ = pBool(p, "binary", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in);
        if (bin_) cv::threshold(gray, gray, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        cv::Mat f;
        gray.convertTo(f, CV_32F);

        cv::Mat rowSum, colSum;
        cv::reduce(f, rowSum, 1, cv::REDUCE_SUM);   // rows x 1
        cv::reduce(f, colSum, 0, cv::REDUCE_SUM);   // 1 x cols

        double rowMax = 0, colMax = 0;
        cv::Point rowPeak, colPeak;
        cv::minMaxLoc(rowSum, nullptr, &rowMax, nullptr, &rowPeak);
        cv::minMaxLoc(colSum, nullptr, &colMax, nullptr, &colPeak);

        const int W = 512, H = 256, PAD = 12;
        cv::Mat canvas(H, W, CV_8UC3, cv::Scalar(24, 26, 32));
        if (mode_ != "col") {   // 行投影：横轴为行号，纵轴为强度
            std::vector<cv::Point> pts;
            for (int y = 0; y < rowSum.rows; ++y) {
                const float v = rowSum.at<float>(y);
                pts.emplace_back(PAD + y * (W - PAD * 2) / std::max(1, rowSum.rows - 1),
                                 H - PAD - static_cast<int>(rowMax > 0 ? v / rowMax * (H - PAD * 2) : 0));
            }
            cv::polylines(canvas, pts, false, accentColor(), 2, cv::LINE_AA);
        }
        if (mode_ != "row") {   // 列投影：横轴为列号（画在靠下位置）
            std::vector<cv::Point> pts;
            const int h2 = mode_ == "col" ? H : H / 2;
            for (int x = 0; x < colSum.cols; ++x) {
                const float v = colSum.at<float>(x);
                pts.emplace_back(PAD + x * (W - PAD * 2) / std::max(1, colSum.cols - 1),
                                 h2 - PAD - static_cast<int>(colMax > 0 ? v / colMax * (h2 - PAD * 2) : 0));
            }
            cv::polylines(canvas, pts, false, cv::Scalar(0, 200, 255), 2, cv::LINE_AA);
        }
        drawTag(canvas, cv::Point(10, 18), "rowPeak " + std::to_string(rowPeak.y) +
                "  colPeak " + std::to_string(colPeak.x), cv::Scalar(190, 200, 215), 0.45);
        out = canvas;
        stats["rowMax"] = rowMax;
        stats["colMax"] = colMax;
        stats["rowPeak"] = rowPeak.y;
        stats["colPeak"] = colPeak.x;
    }
private:
    std::string mode_ = "both";
    bool bin_ = true;
};

// ---------- DCT 低频块 ----------
class DctOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"dct", "DCT 低频", "分析",
                        {mkInt("block", "低频块边长", 4, 64, 16, "int", "slider", true),
                         mkBool("heatmap", "伪彩显示", true)}};
        return i;
    }
    void setParams(const json& p) override {
        block_ = pInt(p, "block", 16, 4, 64);
        heat_ = pBool(p, "heatmap", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), f, d;
        gray.convertTo(f, CV_32F);
        cv::dct(f, d);

        const int bs = std::min({block_, d.cols, d.rows});
        cv::Mat low = d(cv::Rect(0, 0, bs, bs)).clone();
        cv::Mat absLow;
        cv::absdiff(low, cv::Scalar(0), absLow);
        cv::Mat norm;
        cv::normalize(absLow, norm, 0, 255, cv::NORM_MINMAX, CV_8U);
        cv::Mat vis;
        if (heat_) cv::applyColorMap(norm, vis, cv::COLORMAP_INFERNO);
        else vis = norm;
        cv::resize(vis, out, cv::Size(320, 320), 0, 0, cv::INTER_NEAREST);

        cv::Mat absAll;
        cv::absdiff(d, cv::Scalar(0), absAll);
        const double total = cv::sum(absAll)[0];
        const double lowE = cv::sum(absLow)[0];
        stats["block"] = bs;
        stats["lowEnergyRatio"] = total > 0 ? lowE / total : 0.0;
        stats["dc"] = d.at<float>(0, 0);
    }
private:
    int block_ = 16;
    bool heat_ = true;
};

// ==================== 频域与矩阵补充 ====================

// 频谱中心化（要求行列均为偶数，getOptimalDFTSize 已保证）
inline void fftShift(cv::Mat& m) {
    const int cx = m.cols / 2, cy = m.rows / 2;
    cv::Mat q0(m, cv::Rect(0, 0, cx, cy)), q1(m, cv::Rect(cx, 0, cx, cy));
    cv::Mat q2(m, cv::Rect(0, cy, cx, cy)), q3(m, cv::Rect(cx, cy, cx, cy));
    cv::Mat tmp;
    q0.copyTo(tmp); q3.copyTo(q0); tmp.copyTo(q3);
    q1.copyTo(tmp); q2.copyTo(q1); tmp.copyTo(q2);
}

// ---------- 频域滤波（DFT → 掩码 → IDFT） ----------
class FreqFilterOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"freq_filter", "频域滤波", "分析",
                        {mkEnum("mode", "模式", {"lowpass", "highpass", "bandpass", "bandstop"},
                                "lowpass", true),
                         mkInt("cutoff", "截止半径 %", 1, 100, 30, "int", "slider", true),
                         mkInt("width", "带宽 %", 1, 100, 10)}};
        return i;
    }
    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "lowpass");
        cutoff_ = pInt(p, "cutoff", 30, 1, 100);
        width_ = pInt(p, "width", 10, 1, 100);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat f;
        asGray(in).convertTo(f, CV_32F);
        const int m = cv::getOptimalDFTSize(f.rows), n = cv::getOptimalDFTSize(f.cols);
        cv::Mat padded;
        cv::copyMakeBorder(f, padded, 0, m - f.rows, 0, n - f.cols,
                           cv::BORDER_CONSTANT, cv::Scalar::all(0));

        cv::Mat planes[] = {padded, cv::Mat::zeros(padded.size(), CV_32F)};
        cv::Mat complex;
        cv::merge(planes, 2, complex);
        cv::dft(complex, complex);
        cv::split(complex, planes);
        fftShift(planes[0]);
        fftShift(planes[1]);

        const double cx = n / 2.0, cy = m / 2.0;
        const double maxR = std::min(cx, cy);
        const double r0 = cutoff_ / 100.0 * maxR;
        const double w = std::max(1.0, width_ / 100.0 * maxR);

        cv::Mat mask(m, n, CV_32F);
        int kept = 0;
        for (int y = 0; y < m; ++y) {
            float* row = mask.ptr<float>(y);
            for (int x = 0; x < n; ++x) {
                const double d = std::hypot(x - cx, y - cy);
                float v = 0;
                if (mode_ == "highpass") v = d >= r0 ? 1.f : 0.f;
                else if (mode_ == "bandpass") v = std::abs(d - r0) <= w ? 1.f : 0.f;
                else if (mode_ == "bandstop") v = std::abs(d - r0) > w ? 1.f : 0.f;
                else v = d <= r0 ? 1.f : 0.f;
                row[x] = v;
                kept += v > 0 ? 1 : 0;
            }
        }
        cv::multiply(planes[0], mask, planes[0]);
        cv::multiply(planes[1], mask, planes[1]);
        fftShift(planes[0]);
        fftShift(planes[1]);
        cv::merge(planes, 2, complex);
        cv::idft(complex, complex, cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);

        cv::Mat res;
        cv::normalize(complex(cv::Rect(0, 0, in.cols, in.rows)), res, 0, 255, cv::NORM_MINMAX, CV_8U);
        out = res;
        stats["mode"] = mode_;
        stats["keptRatio"] = static_cast<double>(kept) / (m * n);
    }
private:
    std::string mode_ = "lowpass";
    int cutoff_ = 30, width_ = 10;
};

// ---------- 相位谱 ----------
class PhaseSpectrumOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"phase_spectrum", "相位谱", "分析",
                        {mkBool("colorMap", "伪彩显示", true)}};
        return i;
    }
    void setParams(const json& p) override { heat_ = pBool(p, "colorMap", true); }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat f;
        asGray(in).convertTo(f, CV_32F);
        const int m = cv::getOptimalDFTSize(f.rows), n = cv::getOptimalDFTSize(f.cols);
        cv::Mat padded;
        cv::copyMakeBorder(f, padded, 0, m - f.rows, 0, n - f.cols,
                           cv::BORDER_CONSTANT, cv::Scalar::all(0));
        cv::Mat planes[] = {padded, cv::Mat::zeros(padded.size(), CV_32F)};
        cv::Mat complex;
        cv::merge(planes, 2, complex);
        cv::dft(complex, complex);
        cv::split(complex, planes);

        cv::Mat ang;
        cv::phase(planes[0], planes[1], ang, false);   // 弧度，范围 ±π
        cv::Mat norm;
        cv::normalize(ang, norm, 0, 255, cv::NORM_MINMAX, CV_8U);
        cv::Mat vis;
        if (heat_) cv::applyColorMap(norm, vis, cv::COLORMAP_TURBO);
        else cv::cvtColor(norm, vis, cv::COLOR_GRAY2BGR);
        cv::resize(vis, out, in.size(), 0, 0, cv::INTER_AREA);
        stats["paddedWidth"] = n;
        stats["paddedHeight"] = m;
    }
private:
    bool heat_ = true;
};

// ---------- DCT 压缩（DCT → 高频截断 → IDCT） ----------
class DctFilterOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"dct_filter", "DCT 压缩", "分析",
                        {mkInt("keep", "保留比例 %", 1, 100, 20, "int", "slider", true),
                         mkBool("showDiff", "只看细节", false)}};
        return i;
    }
    void setParams(const json& p) override {
        keep_ = pInt(p, "keep", 20, 1, 100);
        diff_ = pBool(p, "showDiff", false);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), f, d;
        gray.convertTo(f, CV_32F);
        cv::dct(f, d);

        const int k = std::max(1, std::min(d.rows, d.cols) * keep_ / 100);
        cv::Mat d2 = d.clone();
        if (k < d2.rows) d2.rowRange(k, d2.rows).setTo(0);
        if (k < d2.cols) d2.colRange(k, d2.cols).setTo(0);

        cv::Mat rec;
        cv::idct(d2, rec);
        if (diff_) {
            cv::Mat diff;
            cv::absdiff(gray, rec, diff);
            cv::convertScaleAbs(diff, out);
        } else {
            cv::normalize(rec, out, 0, 255, cv::NORM_MINMAX, CV_8U);
        }
        stats["keepBlock"] = k;
        stats["ratio"] = static_cast<double>(k) * k / (d.rows * d.cols);
    }
private:
    int keep_ = 20;
    bool diff_ = false;
};

// ---------- PSNR 图像质量 ----------
class PsnrOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"psnr", "PSNR 质量", "匹配",
                        {assetParam(),
                         mkFloat("threshold", "命中阈值 dB", 0.0, 60.0, 25.0, 1.0, true),
                         mkBool("overlay", "叠加数值", true)}};
        return i;
    }
    void setParams(const json& p) override {
        assetId_ = pStr(p, "asset", "");
        threshold_ = pNum(p, "threshold", 25.0, 0.0, 60.0);
        overlay_ = pBool(p, "overlay", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat ref = AssetStore::instance().image(assetId_);
        if (ref.empty()) {
            out = in;
            stats["error"] = "参考模板缺失: " + assetId_;
            return;
        }
        cv::Mat g1 = asGray(in), g2 = asGray(ref);
        if (g2.size() != g1.size()) cv::resize(g2, g2, g1.size(), 0, 0, cv::INTER_AREA);
        const double v = cv::PSNR(g1, g2);
        cv::Mat canvas = asBGR(in);
        if (overlay_) drawTag(canvas, cv::Point(14, 30), "PSNR " + fmtNum(v, 2) + " dB");
        out = canvas;
        stats["psnr"] = v;
        stats["hit"] = v >= threshold_;   // dB 越高越相似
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
    double threshold_ = 25.0;
    bool overlay_ = true;
};

// ---------- SSIM 结构相似性 ----------
// Wang 2004 标准实现：高斯窗逐像素计算局部亮度/对比/结构相似度，均值为整体
// 分数（0~1）。比 PSNR 更贴近人眼感知，是缺陷检测里"和标准件比"的主流打分。
class SsimOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"ssim", "结构相似性", "匹配",
                        {assetParam(),
                         mkInt("win", "窗口大小", 5, 21, 11, "int", "slider", true, true),
                         mkFloat("threshold", "命中阈值", 0.0, 1.0, 0.8, 0.01, true),
                         mkBool("heatmap", "差异热图", true),
                         mkBool("overlay", "叠加数值", true)}};
        return i;
    }
    void setParams(const json& p) override {
        assetId_ = pStr(p, "asset", "");
        win_ = pInt(p, "win", 11, 5, 21);
        if (win_ % 2 == 0) win_ += 1;
        threshold_ = pNum(p, "threshold", 0.8, 0.0, 1.0);
        heatmap_ = pBool(p, "heatmap", true);
        overlay_ = pBool(p, "overlay", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat ref = AssetStore::instance().image(assetId_);
        if (ref.empty()) {
            out = in;
            stats["error"] = "参考模板缺失: " + assetId_;
            return;
        }
        cv::Mat g1 = asGray(in), g2 = asGray(ref);
        if (g2.size() != g1.size()) cv::resize(g2, g2, g1.size(), 0, 0, cv::INTER_AREA);

        const double C1 = 6.5025, C2 = 58.5225;   // (0.01*255)^2 / (0.03*255)^2
        cv::Mat k1d = cv::getGaussianKernel(win_, 1.5, CV_32F);
        const cv::Mat win = k1d * k1d.t();         // 2D 高斯窗（一维外积）
        const auto filt = [&win](const cv::Mat& m) {
            cv::Mat r;
            cv::filter2D(m, r, CV_32F, win, cv::Point(-1, -1), 0, cv::BORDER_REPLICATE);
            return r;
        };

        cv::Mat g1f, g2f;
        g1.convertTo(g1f, CV_32F);
        g2.convertTo(g2f, CV_32F);
        cv::Mat mu1 = filt(g1f), mu2 = filt(g2f);
        cv::Mat mu1_sq = mu1.mul(mu1), mu2_sq = mu2.mul(mu2), mu1_mu2 = mu1.mul(mu2);
        cv::Mat s1_sq = filt(g1f.mul(g1f)) - mu1_sq;
        cv::Mat s2_sq = filt(g2f.mul(g2f)) - mu2_sq;
        cv::Mat s12 = filt(g1f.mul(g2f)) - mu1_mu2;

        cv::Mat num = (2 * mu1_mu2 + C1).mul(2 * s12 + C2);
        cv::Mat den = (mu1_sq + mu2_sq + C1).mul(s1_sq + s2_sq + C2);
        cv::Mat ssimMap;
        cv::divide(num, den, ssimMap);
        const double score = cv::mean(ssimMap)[0];
        stats["ssim"] = score;
        stats["hit"] = score >= threshold_;   // 0~1，越大越相似

        cv::Mat canvas = asBGR(in);
        if (heatmap_) {
            // 差异热图：1-ssim 归一化，差异越大越亮
            double mn = 0, mx = 0;
            cv::minMaxLoc(ssimMap, &mn, &mx);
            cv::Mat nrm;
            if (mx > mn) cv::multiply(cv::Scalar::all(1) - ssimMap / (mx - mn), 255.0, nrm);
            else nrm = cv::Mat::zeros(ssimMap.size(), CV_32F);
            nrm.convertTo(nrm, CV_8U);
            cv::Mat heat;
            cv::applyColorMap(nrm, heat, cv::COLORMAP_INFERNO);
            cv::addWeighted(heat, 0.45, canvas, 0.55, 0, canvas);
        }
        if (overlay_) drawTag(canvas, cv::Point(14, 30), "SSIM " + fmtNum(score, 4));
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
    int win_ = 11;
    double threshold_ = 0.8;
    bool heatmap_ = true, overlay_ = true;
};

// ---------- 图像哈希 ----------
// aHash 均值哈希 / pHash 感知哈希（DCT 低频）/ dHash 差值哈希，
// 64 位指纹 + 汉明距离：对尺寸、轻微压缩、亮度变化不敏感，批量检索/去重极快。
class ImgHashOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"img_hash", "图像哈希", "匹配",
                        {assetParam(),
                         mkEnum("method", "哈希算法", {"ahash", "phash", "dhash"}, "phash", true),
                         mkInt("maxDist", "最大汉明距离", 0, 64, 12, "int", "slider", true)}};
        return i;
    }
    void setParams(const json& p) override {
        assetId_ = pStr(p, "asset", "");
        method_ = pStr(p, "method", "phash");
        maxDist_ = pInt(p, "maxDist", 12, 0, 64);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat ref = AssetStore::instance().image(assetId_);
        if (ref.empty()) {
            out = in;
            stats["error"] = "参考模板缺失: " + assetId_;
            return;
        }
        const uint64_t h1 = hashOf(asGray(in));
        const uint64_t h2 = hashOf(asGray(ref));
        int ham = 0;
        for (uint64_t x = h1 ^ h2; x; x >>= 1) ham += static_cast<int>(x & 1);
        const double sim = 1.0 - ham / 64.0;
        stats["hamming"] = ham;
        stats["similarity"] = sim;
        stats["hit"] = ham <= maxDist_;   // 距离越小越相似
        char b1[19], b2[19];
        snprintf(b1, sizeof b1, "%016llx", static_cast<unsigned long long>(h1));
        snprintf(b2, sizeof b2, "%016llx", static_cast<unsigned long long>(h2));
        stats["hashCurrent"] = b1;
        stats["hashRef"] = b2;

        cv::Mat canvas = asBGR(in);
        drawTag(canvas, cv::Point(14, 30),
                method_ + " " + std::to_string(ham) + "/64  sim " + fmtNum(sim, 3));
        out = canvas;
        if (!assetId_.empty()) {
            auto meta = AssetStore::instance().meta(assetId_);
            if (meta.is_object()) stats["template"] = meta.value("name", assetId_);
        }
    }
private:
    uint64_t hashOf(const cv::Mat& gray) const {
        if (method_ == "ahash") {
            cv::Mat s;
            cv::resize(gray, s, cv::Size(8, 8), 0, 0, cv::INTER_AREA);
            const double m = cv::mean(s)[0];
            uint64_t h = 0;
            for (int r = 0; r < 8; ++r)
                for (int c = 0; c < 8; ++c)
                    if (s.at<uchar>(r, c) > m) h |= 1ull << (r * 8 + c);
            return h;
        }
        if (method_ == "dhash") {
            cv::Mat s;
            cv::resize(gray, s, cv::Size(9, 8), 0, 0, cv::INTER_AREA);
            uint64_t h = 0;
            int bit = 0;
            for (int r = 0; r < 8; ++r)
                for (int c = 0; c < 8; ++c, ++bit)
                    if (s.at<uchar>(r, c) > s.at<uchar>(r, c + 1)) h |= 1ull << bit;
            return h;
        }
        // phash：32x32 灰度 → DCT → 左上 8x8 低频 → 中值二值化
        cv::Mat s, f;
        cv::resize(gray, s, cv::Size(32, 32), 0, 0, cv::INTER_AREA);
        s.convertTo(s, CV_32F);
        cv::dct(s, f);
        double vals[64];
        for (int r = 0, i = 0; r < 8; ++r)
            for (int c = 0; c < 8; ++c) vals[i++] = f.at<float>(r, c);
        std::sort(vals, vals + 64);
        const double med = (vals[31] + vals[32]) / 2.0;
        uint64_t h = 0;
        for (int r = 0, i = 0; r < 8; ++r)
            for (int c = 0; c < 8; ++c, ++i)
                if (f.at<float>(r, c) > med) h |= 1ull << i;
        return h;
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
    std::string assetId_;
    std::string method_ = "phash";
    int maxDist_ = 12;
};

// ---------- 行列极值位置 ----------
class ArgReduceOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"arg_extreme", "极值位置", "分析",
                        {mkEnum("mode", "极值", {"max", "min"}, "max", true),
                         mkEnum("axis", "方向", {"col", "row"}, "col", true)}};
        return i;
    }
    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "max");
        axis_ = pStr(p, "axis", "col");
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat f;
        asGray(in).convertTo(f, CV_32F);
        const int axis = axis_ == "col" ? 0 : 1;      // 0: 每列找极值
        cv::Mat idx;
        if (mode_ == "min") cv::reduceArgMin(f, idx, axis, false);
        else cv::reduceArgMax(f, idx, axis, false);

        const int len = axis == 0 ? idx.cols : idx.rows;
        const double span = axis == 0 ? f.rows : f.cols;

        const int W = 512, H = 200, PAD = 12;
        cv::Mat canvas(H, W, CV_8UC3, cv::Scalar(24, 26, 32));
        std::vector<cv::Point> pts;
        for (int i = 0; i < len; ++i) {
            const int v = axis == 0 ? idx.at<int>(0, i) : idx.at<int>(i, 0);
            pts.emplace_back(PAD + i * (W - PAD * 2) / std::max(1, len - 1),
                             H - PAD - static_cast<int>((v / std::max(1.0, span)) * (H - PAD * 2)));
        }
        cv::polylines(canvas, pts, false, accentColor(), 2, cv::LINE_AA);
        drawTag(canvas, cv::Point(10, 18),
                std::string(mode_ == "min" ? "argmin " : "argmax ") + axis_, cv::Scalar(190, 200, 215), 0.45);
        out = canvas;
        stats["samples"] = len;
        stats["span"] = span;
    }
private:
    std::string mode_ = "max", axis_ = "col";
};

inline void registerAnalysisOps(Registry& r) {
    r.add("hist",   [] { return std::make_unique<HistOp>(); });
    r.add("stats",  [] { return std::make_unique<StatsOp>(); });
    r.add("kmeans", [] { return std::make_unique<KmeansOp>(); });
    r.add("dft",    [] { return std::make_unique<DftOp>(); });
    r.add("integral",     [] { return std::make_unique<IntegralOp>(); });
    r.add("compare_hist", [] { return std::make_unique<CompareHistOp>(); });
    r.add("projection",   [] { return std::make_unique<ReduceOp>(); });
    r.add("dct",          [] { return std::make_unique<DctOp>(); });
    r.add("freq_filter",    [] { return std::make_unique<FreqFilterOp>(); });
    r.add("phase_spectrum", [] { return std::make_unique<PhaseSpectrumOp>(); });
    r.add("dct_filter",     [] { return std::make_unique<DctFilterOp>(); });
    r.add("psnr",           [] { return std::make_unique<PsnrOp>(); });
    r.add("ssim",           [] { return std::make_unique<SsimOp>(); });
    r.add("img_hash",       [] { return std::make_unique<ImgHashOp>(); });
    r.add("arg_extreme",    [] { return std::make_unique<ArgReduceOp>(); });
}

} // namespace ops
