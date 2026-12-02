#pragma once
#include "param.h"

#include <filesystem>

#include <opencv2/imgproc.hpp>
#include <opencv2/video.hpp>
#include <opencv2/video/background_segm.hpp>

namespace ops {

// ==================== 视频 / 运动 ====================
// 说明：这些算子依赖跨帧状态，Node 对象在 pipeline 编译后常驻，成员变量可安全保存历史帧。

// ---------- 帧差 ----------
class FrameDiffOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"frame_diff", "帧差", "视频",
                        {mkInt("threshold", "二值阈值", 0, 255, 0, "int", "slider", true)}};
        return i;
    }
    void setParams(const json& p) override { threshold_ = pInt(p, "threshold", 0, 0, 255); }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in);
        if (prev_.empty() || prev_.size() != gray.size()) {
            out = cv::Mat::zeros(gray.size(), CV_8U);
            prev_ = gray.clone();
            stats["first"] = true;
            return;
        }
        cv::Mat diff;
        cv::absdiff(gray, prev_, diff);
        if (threshold_ > 0) cv::threshold(diff, out, threshold_, 255, cv::THRESH_BINARY);
        else out = diff;
        prev_ = gray.clone();
        stats["meanDiff"] = cv::mean(diff)[0];
        stats["changed"] = cv::countNonZero(diff);
    }

private:
    int threshold_ = 0;
    cv::Mat prev_;
};

// ---------- MOG2 背景建模 ----------
class Mog2Op : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"mog2", "背景建模 MOG2", "视频",
                        {mkInt("history", "历史帧数", 10, 5000, 500, "int", "slider", true),
                         mkFloat("varThreshold", "方差阈值", 1.0, 100.0, 16.0, 1.0, true),
                         mkBool("shadows", "检测阴影", true),
                         mkBool("overlay", "叠加原图", true)}};
        return i;
    }
    void setParams(const json& p) override {
        history_ = pInt(p, "history", 500, 10, 5000);
        varThreshold_ = pNum(p, "varThreshold", 16.0, 1.0, 100.0);
        shadows_ = pBool(p, "shadows", true);
        overlay_ = pBool(p, "overlay", true);
        model_.release();   // 参数变化后重建模型
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        if (model_.empty())
            model_ = cv::createBackgroundSubtractorMOG2(history_, varThreshold_, shadows_);

        cv::Mat fg;
        model_->apply(in, fg);

        if (overlay_) {
            cv::Mat canvas = asBGR(in);
            cv::Mat mask;
            cv::compare(fg, 200, mask, cv::CMP_GT);   // 忽略阴影（127）
            canvas.setTo(cv::Scalar(0, 0, 255), mask);
            out = canvas;
        } else {
            out = fg;
        }
        stats["foreground"] = cv::countNonZero(fg);
    }

private:
    int history_ = 500;
    double varThreshold_ = 16.0;
    bool shadows_ = true, overlay_ = true;
    cv::Ptr<cv::BackgroundSubtractorMOG2> model_;
};

// ---------- KNN 背景建模 ----------
class KnnBgOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"knn_bg", "背景建模 KNN", "视频",
                        {mkInt("history", "历史帧数", 10, 5000, 500, "int", "slider", true),
                         mkFloat("dist2Threshold", "距离阈值", 10.0, 1000.0, 400.0, 10.0, true),
                         mkBool("shadows", "检测阴影", true),
                         mkBool("overlay", "叠加原图", true)}};
        return i;
    }
    void setParams(const json& p) override {
        history_ = pInt(p, "history", 500, 10, 5000);
        dist2_ = pNum(p, "dist2Threshold", 400.0, 10.0, 1000.0);
        shadows_ = pBool(p, "shadows", true);
        overlay_ = pBool(p, "overlay", true);
        model_.release();
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        if (model_.empty())
            model_ = cv::createBackgroundSubtractorKNN(history_, dist2_, shadows_);

        cv::Mat fg;
        model_->apply(in, fg);

        if (overlay_) {
            cv::Mat canvas = asBGR(in);
            cv::Mat mask;
            cv::compare(fg, 200, mask, cv::CMP_GT);
            canvas.setTo(cv::Scalar(0, 0, 255), mask);
            out = canvas;
        } else {
            out = fg;
        }
        stats["foreground"] = cv::countNonZero(fg);
    }

private:
    int history_ = 500;
    double dist2_ = 400.0;
    bool shadows_ = true, overlay_ = true;
    cv::Ptr<cv::BackgroundSubtractorKNN> model_;
};

// ---------- 稠密光流（Farneback） ----------
class FarnebackOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"farneback", "稠密光流", "视频",
                        {mkFloat("pyrScale", "金字塔缩放", 0.1, 0.9, 0.5, 0.05, true),
                         mkInt("levels", "层数", 1, 5, 3, "int", "slider", true),
                         mkInt("winsize", "窗口", 5, 31, 15),
                         mkInt("iterations", "迭代", 1, 10, 3),
                         mkInt("polyN", "多项式邻域", 5, 11, 5),
                         mkBool("exportFlo", "导出 .flo", false)}};
        return i;
    }
    void setParams(const json& p) override {
        pyrScale_ = pNum(p, "pyrScale", 0.5, 0.1, 0.9);
        levels_ = pInt(p, "levels", 3, 1, 5);
        winsize_ = oddInt(pInt(p, "winsize", 15, 5, 31), 5, 31);
        iterations_ = pInt(p, "iterations", 3, 1, 10);
        polyN_ = pInt(p, "polyN", 5, 5, 11);
        exportFlo_ = pBool(p, "exportFlo", false);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in);
        if (prev_.empty() || prev_.size() != gray.size()) {
            out = asBGR(in);
            prev_ = gray.clone();
            stats["first"] = true;
            return;
        }

        cv::Mat flow;
        cv::calcOpticalFlowFarneback(prev_, gray, flow, pyrScale_, levels_, winsize_,
                                     iterations_, polyN_, 1.2, 0);
        prev_ = gray.clone();

        // 光流向量 → HSV 颜色编码：色相=方向，亮度=速度
        std::vector<cv::Mat> xy;
        cv::split(flow, xy);
        cv::Mat mag, ang;
        cv::cartToPolar(xy[0], xy[1], mag, ang, true);

        cv::Mat h, v, h8, v8;
        h = ang * (90.0 / CV_PI);            // 0~360° → 0~180
        cv::normalize(mag, v, 0, 255, cv::NORM_MINMAX);
        h.convertTo(h8, CV_8U);
        v.convertTo(v8, CV_8U);

        std::vector<cv::Mat> ch{h8, cv::Mat(gray.size(), CV_8U, cv::Scalar(255)), v8};
        cv::Mat hsv;
        cv::merge(ch, hsv);
        cv::cvtColor(hsv, out, cv::COLOR_HSV2BGR);

        double maxMag = 0;
        cv::minMaxLoc(mag, nullptr, &maxMag);
        stats["maxFlow"] = maxMag;

        // .flo 是 Middlebury 光流数据集的标准格式，导出后可直接喂给评测脚本。
        // 每 30 帧写一次，避免逐帧落盘拖慢处理。
        if (exportFlo_ && (++floCounter_ % 30 == 1)) {
            const auto path = std::filesystem::temp_directory_path() / "vision_node_last.flo";
            if (cv::writeOpticalFlow(path.string(), flow) && std::filesystem::exists(path)) {
                cv::Mat back = cv::readOpticalFlow(path.string());
                if (!back.empty() && back.size() == flow.size())
                    stats["floRoundTrip"] = cv::norm(flow, back, cv::NORM_INF);
                stats["floPath"] = path.filename().string();
            }
        }
    }

private:
    double pyrScale_ = 0.5;
    int levels_ = 3, winsize_ = 15, iterations_ = 3, polyN_ = 5;
    bool exportFlo_ = false;
    int floCounter_ = 0;
    cv::Mat prev_;
};

// ---------- LK 稀疏光流 ----------
class LkFlowOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"lk_flow", "LK 稀疏光流", "视频",
                        {mkInt("maxPoints", "最大点数", 10, 500, 100, "int", "slider", true),
                         mkFloat("quality", "质量系数", 0.001, 0.5, 0.01, 0.001, true),
                         mkFloat("minDist", "最小间距", 1.0, 50.0, 10.0, 1.0),
                         mkInt("winSize", "窗口", 7, 31, 15, "int", "slider", false, true),
                         mkBool("trails", "画轨迹", true),
                         mkBool("pyramid", "预建金字塔", false),
                         mkInt("levels", "金字塔层数", 1, 4, 3)}};
        return i;
    }
    void setParams(const json& p) override {
        maxPoints_ = pInt(p, "maxPoints", 100, 10, 500);
        quality_ = pNum(p, "quality", 0.01, 0.001, 0.5);
        minDist_ = pNum(p, "minDist", 10.0, 1.0, 50.0);
        winSize_ = oddInt(pInt(p, "winSize", 15, 7, 31), 7, 31);
        trails_ = pBool(p, "trails", true);
        pyramid_ = pBool(p, "pyramid", false);
        levels_ = pInt(p, "levels", 3, 1, 4);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in);
        cv::Mat canvas = asBGR(in);

        if (prev_.empty() || prev_.size() != gray.size() || pts_.empty()) {
            cv::goodFeaturesToTrack(gray, pts_, maxPoints_, quality_, minDist_);
            prev_ = gray.clone();
            out = canvas;
            stats["first"] = true;
            stats["points"] = static_cast<int>(pts_.size());
            return;
        }

        std::vector<cv::Point2f> next;
        std::vector<uchar> status;
        std::vector<float> err;
        const cv::Size win(winSize_, winSize_);
        if (pyramid_) {
            // 预建金字塔：把 build 与 calc 拆开，连续帧之间可复用同一组金字塔
            cv::Mat prevPyr, nextPyr;
            const int built = cv::buildOpticalFlowPyramid(prev_, prevPyr, win, levels_, true,
                                                          cv::BORDER_REFLECT_101,
                                                          cv::BORDER_CONSTANT, false);
            cv::buildOpticalFlowPyramid(gray, nextPyr, win, levels_, true,
                                        cv::BORDER_REFLECT_101, cv::BORDER_CONSTANT, false);
            cv::calcOpticalFlowPyrLK(prevPyr, nextPyr, pts_, next, status, err, win, levels_);
            stats["pyramidLevels"] = built;
        } else {
            cv::calcOpticalFlowPyrLK(prev_, gray, pts_, next, status, err, win, levels_);
        }

        std::vector<cv::Point2f> good;
        for (size_t i = 0; i < pts_.size(); ++i) {
            if (!status[i]) continue;
            if (trails_) cv::line(canvas, pts_[i], next[i], accentColor(), 2, cv::LINE_AA);
            cv::circle(canvas, next[i], 2, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
            good.push_back(next[i]);
        }

        out = canvas;
        stats["points"] = static_cast<int>(good.size());
        if (good.size() < 10) cv::goodFeaturesToTrack(gray, good, maxPoints_, quality_, minDist_);
        pts_ = good;
        prev_ = gray.clone();
    }

private:
    int maxPoints_ = 100, winSize_ = 15, levels_ = 3;
    double quality_ = 0.01, minDist_ = 10.0;
    bool trails_ = true, pyramid_ = false;
    std::vector<cv::Point2f> pts_;
    cv::Mat prev_;
};

// 直方图跟踪公共逻辑（CamShift / meanShift 共用）
class HistTrackerBase {
protected:
    void ensureModel(const cv::Mat& hsv) {
        // 输入尺寸变化后旧窗口/直方图失效（window_ 可能越界），重建
        if (inited_ && hist_.empty()) inited_ = false;
        if (inited_ && !hist_.empty() &&
            (window_.x + window_.width > hsv.cols || window_.y + window_.height > hsv.rows))
            inited_ = false;
        if (inited_) return;
        window_ = cv::Rect(hsv.cols * x_ / 100, hsv.rows * y_ / 100,
                           std::max(4, hsv.cols * w_ / 100), std::max(4, hsv.rows * h_ / 100));
        cv::Mat mask = cv::Mat::zeros(hsv.size(), CV_8U);
        cv::rectangle(mask, window_, 255, cv::FILLED);

        int ch[] = {0};
        int histSize[] = {32};
        float hr[] = {0, 180};
        const float* ranges[] = {hr};
        cv::calcHist(&hsv, 1, ch, mask, hist_, 1, histSize, ranges);
        cv::normalize(hist_, hist_, 0, 255, cv::NORM_MINMAX);
        inited_ = true;
    }

    cv::Mat backProject(const cv::Mat& hsv) const {
        int ch[] = {0};
        float hr[] = {0, 180};
        const float* ranges[] = {hr};
        cv::Mat bp;
        cv::calcBackProject(&hsv, 1, ch, hist_, bp, ranges);
        return bp;
    }

    cv::Mat hist_;
    cv::Rect window_;
    bool inited_ = false;
    int x_ = 35, y_ = 35, w_ = 30, h_ = 30;
};

// ---------- CamShift 跟踪 ----------
class CamShiftOp : public Node, public HistTrackerBase {
public:
    const OpInfo& info() const override {
        static OpInfo i{"camshift", "CamShift 跟踪", "视频",
                        {mkInt("x", "窗口 X %", 0, 99, 35, "int", "slider", true),
                         mkInt("y", "窗口 Y %", 0, 99, 35, "int", "slider", true),
                         mkInt("w", "窗口宽 %", 5, 90, 30),
                         mkInt("h", "窗口高 %", 5, 90, 30),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        x_ = pInt(p, "x", 35, 0, 99);
        y_ = pInt(p, "y", 35, 0, 99);
        w_ = pInt(p, "w", 30, 5, 90);
        h_ = pInt(p, "h", 30, 5, 90);
        draw_ = pBool(p, "draw", true);
        inited_ = false;   // 窗口变化后重新采样直方图
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat bgr = asBGR(in), hsv;
        cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
        ensureModel(hsv);
        cv::Mat bp = backProject(hsv);

        cv::RotatedRect rr = cv::CamShift(
            bp, window_,
            cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 10, 1));

        cv::Mat canvas = bgr.clone();
        if (draw_) cv::ellipse(canvas, rr, accentColor(), 2, cv::LINE_AA);
        out = canvas;
        stats["x"] = window_.x;
        stats["y"] = window_.y;
        stats["w"] = window_.width;
        stats["h"] = window_.height;
    }
private:
    bool draw_ = true;
};

// ---------- 均值漂移跟踪 ----------
class MeanShiftOp : public Node, public HistTrackerBase {
public:
    const OpInfo& info() const override {
        static OpInfo i{"mean_shift", "均值漂移跟踪", "视频",
                        {mkInt("x", "窗口 X %", 0, 99, 35, "int", "slider", true),
                         mkInt("y", "窗口 Y %", 0, 99, 35, "int", "slider", true),
                         mkInt("w", "窗口宽 %", 5, 90, 30),
                         mkInt("h", "窗口高 %", 5, 90, 30),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        x_ = pInt(p, "x", 35, 0, 99);
        y_ = pInt(p, "y", 35, 0, 99);
        w_ = pInt(p, "w", 30, 5, 90);
        h_ = pInt(p, "h", 30, 5, 90);
        draw_ = pBool(p, "draw", true);
        inited_ = false;
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat bgr = asBGR(in), hsv;
        cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
        ensureModel(hsv);
        cv::Mat bp = backProject(hsv);

        int iters = cv::meanShift(
            bp, window_,
            cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 10, 1));

        cv::Mat canvas = bgr.clone();
        if (draw_) cv::rectangle(canvas, window_, accentColor(), 2, cv::LINE_AA);
        out = canvas;
        stats["iterations"] = iters;
        stats["x"] = window_.x;
        stats["y"] = window_.y;
    }
private:
    bool draw_ = true;
};

// ---------- 运动平均 ----------
class AccumulateOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"accumulate", "运动平均", "视频",
                        {mkFloat("alpha", "权重 α", 0.01, 1.0, 0.1, 0.01, true)}};
        return i;
    }
    void setParams(const json& p) override { alpha_ = pNum(p, "alpha", 0.1, 0.01, 1.0); }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        if (acc_.empty() || acc_.size() != in.size() || acc_.channels() != in.channels()) {
            in.convertTo(acc_, CV_32F);
        } else {
            cv::accumulateWeighted(in, acc_, alpha_);
        }
        acc_.convertTo(out, CV_8U);
        stats["alpha"] = alpha_;
    }
private:
    double alpha_ = 0.1;
    cv::Mat acc_;
};

// ---------- 相位相关（帧间平移测量） ----------
class PhaseCorrelateOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"phase_correlate", "相位相关位移", "视频",
                        {mkInt("scale", "放大倍率", 1, 8, 4, "int", "slider", true),
                         mkBool("overlay", "叠加箭头", true),
                         mkBool("iterative", "迭代精修", false)}};
        return i;
    }
    void setParams(const json& p) override {
        scale_ = pInt(p, "scale", 4, 1, 8);
        overlay_ = pBool(p, "overlay", true);
        iterative_ = pBool(p, "iterative", false);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), f;
        gray.convertTo(f, CV_32F);

        if (prev_.empty() || prev_.size() != f.size()) {
            prev_ = f;
            out = in;
            stats["dx"] = 0.0;
            stats["dy"] = 0.0;
            stats["first"] = true;
            return;
        }
        cv::Point2d shift;
        double response = 0;
        if (iterative_) {
            // 迭代版：亚像素精修，适合微小位移（<1px）的精密测量
            shift = cv::phaseCorrelateIterative(prev_, f, 7, 10);
            response = 1.0;
            stats["iterative"] = true;
        } else {
            cv::Mat win;
            cv::createHanningWindow(win, f.size(), CV_32F);
            shift = cv::phaseCorrelate(prev_, f, win, &response);
        }
        prev_ = f;

        cv::Mat canvas = asBGR(in);
        if (overlay_) {
            const cv::Point c(in.cols / 2, in.rows / 2);
            const cv::Point e(cvRound(c.x + shift.x * scale_), cvRound(c.y + shift.y * scale_));
            cv::arrowedLine(canvas, c, e, accentColor(), 2, cv::LINE_AA, 0, 0.25);
            cv::circle(canvas, c, 3, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
            drawTag(canvas, cv::Point(12, 26),
                    "dx " + fmtNum(shift.x, 2) + "  dy " + fmtNum(shift.y, 2) +
                        "  r " + fmtNum(response, 2));
        }
        out = canvas;
        stats["dx"] = shift.x;
        stats["dy"] = shift.y;
        stats["response"] = response;
        stats["magnitude"] = std::sqrt(shift.x * shift.x + shift.y * shift.y);
    }
private:
    cv::Mat prev_;
    int scale_ = 4;
    bool overlay_ = true, iterative_ = false;
};

// ---------- ECC 配准（对齐到首帧） ----------
class EccAlignOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"ecc_align", "ECC 配准", "视频",
                        {mkEnum("motion", "运动模型", {"translation", "euclidean", "affine"},
                                "translation", true),
                         mkInt("iterations", "迭代次数", 10, 500, 60, "int", "slider", true),
                         mkEnum("method", "实现", {"classic", "multiscale", "masked"}, "classic"),
                         mkBool("draw", "绘制位移", true)}};
        return i;
    }
    void setParams(const json& p) override {
        motion_ = pStr(p, "motion", "translation");
        iterations_ = pInt(p, "iterations", 60, 10, 500);
        method_ = pStr(p, "method", "classic");
        draw_ = pBool(p, "draw", true);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat gray = asGray(in), f;
        gray.convertTo(f, CV_32F);
        if (ref_.empty() || ref_.size() != f.size()) {
            ref_ = f.clone();
            out = in;
            stats["score"] = 1.0;
            stats["first"] = true;
            return;
        }
        const int mt = motion_ == "euclidean" ? cv::MOTION_EUCLIDEAN
                     : motion_ == "affine"    ? cv::MOTION_AFFINE
                                              : cv::MOTION_TRANSLATION;
        cv::Mat warp = cv::Mat::eye(2, 3, CV_32F);
        const cv::TermCriteria crit(cv::TermCriteria::COUNT + cv::TermCriteria::EPS,
                                    iterations_, 1e-5);
        double score = 0;
        try {
            if (method_ == "multiscale") {
                // 金字塔版：大位移下比经典 ECC 稳，代价是多几层采样
                cv::ECCParameters params;
                params.motionType = mt;
                params.criteria = crit;
                params.gaussFiltSize = 5;
                params.nlevels = 4;
                score = cv::findTransformECCMultiScale(ref_, f, warp, params);
                stats["levels"] = params.nlevels;
            } else if (method_ == "masked") {
                // 带掩码：只让掩码内的像素参与配准，可屏蔽运动物体
                cv::Mat mask(ref_.size(), CV_8U, cv::Scalar(255));
                score = cv::findTransformECCWithMask(ref_, f, mask, mask, warp, mt, crit, 5);
            } else {
                score = cv::findTransformECC(ref_, f, warp, mt, crit, cv::noArray(), 5);
            }
            stats["ecc"] = cv::computeECC(ref_, f);   // 当前帧与参考帧的相关系数
        } catch (const cv::Exception&) {
            out = in;
            stats["error"] = "ECC 未收敛";
            stats["score"] = 0.0;
            return;
        }
        cv::warpAffine(in, out, warp, in.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                       cv::BORDER_REPLICATE);
        if (draw_) {
            cv::Mat canvas = asBGR(out);
            drawTag(canvas, cv::Point(12, 26),
                    "score " + fmtNum(score, 3) + "  dx " + fmtNum(warp.at<float>(0, 2), 2) +
                        "  dy " + fmtNum(warp.at<float>(1, 2), 2));
            out = canvas;
        }
        stats["score"] = score;
        stats["dx"] = warp.at<float>(0, 2);
        stats["dy"] = warp.at<float>(1, 2);
    }
private:
    cv::Mat ref_;
    std::string motion_ = "translation", method_ = "classic";
    int iterations_ = 60;
    bool draw_ = true;
};


// ---------- 多帧累积平均 ----------
class AccumulateSumOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"accumulate_sum", "多帧累积", "视频",
                        {mkEnum("mode", "累积方式", {"mean", "square"}, "mean", true),
                         mkBool("showDiff", "显示差异", false)}};
        return i;
    }
    void setParams(const json& p) override {
        const std::string newMode = pStr(p, "mode", "mean");
        // 累积语义切换后旧累积值（Σf 或 Σf²）与新语义混算会静默出错，
        // 参照 Mog2Op::setParams 的 model_.release() 惯例重置
        if (newMode != mode_) {
            acc_.release();
            frames_ = 0;
        }
        mode_ = newMode;
        diff_ = pBool(p, "showDiff", false);
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        if (acc_.empty() || acc_.size() != in.size() || acc_.channels() != in.channels()) {
            acc_ = cv::Mat::zeros(in.size(), CV_32FC(in.channels()));
            frames_ = 0;
        }
        cv::Mat f;
        in.convertTo(f, CV_32F);
        if (mode_ == "square") cv::accumulateSquare(f, acc_);
        else cv::accumulate(f, acc_);
        ++frames_;

        cv::Mat avg;
        acc_.convertTo(avg, CV_8U, 1.0 / frames_);
        if (diff_) {
            cv::Mat d;
            cv::absdiff(avg, f, d);
            cv::convertScaleAbs(d, out);
        } else {
            out = avg;
        }
        stats["frames"] = frames_;
        stats["mode"] = mode_;
    }
private:
    cv::Mat acc_;
    int frames_ = 0;
    std::string mode_ = "mean";
    bool diff_ = false;
};

inline void registerVideoOps(Registry& r) {
    r.add("frame_diff", [] { return std::make_unique<FrameDiffOp>(); });
    r.add("mog2",       [] { return std::make_unique<Mog2Op>(); });
    r.add("knn_bg",     [] { return std::make_unique<KnnBgOp>(); });
    r.add("farneback",  [] { return std::make_unique<FarnebackOp>(); });
    r.add("lk_flow",    [] { return std::make_unique<LkFlowOp>(); });
    r.add("camshift",   [] { return std::make_unique<CamShiftOp>(); });
    r.add("mean_shift", [] { return std::make_unique<MeanShiftOp>(); });
    r.add("accumulate", [] { return std::make_unique<AccumulateOp>(); });
    r.add("phase_correlate", [] { return std::make_unique<PhaseCorrelateOp>(); });
    r.add("ecc_align",       [] { return std::make_unique<EccAlignOp>(); });
    r.add("accumulate_sum",  [] { return std::make_unique<AccumulateSumOp>(); });
}

} // namespace ops
