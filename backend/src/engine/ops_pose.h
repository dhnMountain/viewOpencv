#pragma once
#include "param.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace ops {

// ==================== 位置修正（读取上游轮廓匹配位姿，输出对齐图） ====================
//
// 上游 ContourMatchOp 通过 Pipeline 的帧内上下文写入位姿：
//   ctx["poses"][nodeId] = [...items...]
//   ctx["lastPose"]      = items[0]
// 本节点把输入图按位姿逆变换到“模板坐标系”：
//   匹配点 → 输出中心，旋转/缩放/横切归零，目标被摆正。
// layout=tile 时可把多个匹配目标排成网格，便于多目标固定坐标测量。
class PoseAlignOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"pose_align", "位置修正", "匹配",
                        {mkStr("poseSource", "位姿来源节点", "", false),
                         mkInt("poseIndex", "位姿序号", 0, 99, 0),
                         mkInt("count", "修正个数", 0, 100, 0,
                               "int", "slider", true),
                         mkEnum("layout", "输出布局", {"single", "tile"}, "single"),
                         mkInt("maxTargets", "最多目标数", 1, 100, 9),
                         mkInt("columns", "网格列数", 0, 20, 0),
                         mkInt("gap", "网格间距 px", 0, 100, 8),
                         mkInt("outWidth", "单元宽 px", 0, 4096, 0),
                         mkInt("outHeight", "单元高 px", 0, 4096, 0),
                         mkInt("padding", "边距 px", 0, 500, 24, "int", "slider", true),
                         mkInt("fill", "填充灰度", 0, 255, 0),
                         mkBool("draw", "绘制", true)}};
        return i;
    }

    void setParams(const json& p) override {
        poseSource_ = pStr(p, "poseSource", "");
        poseIndex_ = pInt(p, "poseIndex", 0, 0, 99);
        count_ = pInt(p, "count", 0, 0, 100);
        layout_ = pStr(p, "layout", "single");
        maxTargets_ = pInt(p, "maxTargets", 9, 1, 100);
        columns_ = pInt(p, "columns", 0, 0, 20);
        gap_ = pInt(p, "gap", 8, 0, 100);
        outWidth_ = pInt(p, "outWidth", 0, 0, 4096);
        outHeight_ = pInt(p, "outHeight", 0, 0, 4096);
        padding_ = pInt(p, "padding", 24, 0, 500);
        fill_ = pInt(p, "fill", 0, 0, 255);
        draw_ = pBool(p, "draw", true);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        json ctx = json::object();
        applyCtx(in, out, stats, ctx);
    }

    void applyCtx(const cv::Mat& in, cv::Mat& out, json& stats, json& ctx) override {
        std::vector<json> poses;
        bool hasSourcePoses = false;
        // 未指定位姿来源时，优先用最近写入位姿的节点（可取到它的全部匹配项），
        // 这样 tile 布局才能拿到多个目标。
        std::string source = poseSource_;
        if (source.empty() && ctx.contains("lastPoseNode"))
            source = ctx.value("lastPoseNode", std::string());
        if (!source.empty() && ctx.contains("poses") && ctx["poses"].is_object() &&
            ctx["poses"].contains(source)) {
            const json& arr = ctx["poses"][source];
            if (arr.is_array()) {
                for (const auto& item : arr) poses.push_back(item);
                hasSourcePoses = !poses.empty();
            }
        }
        if (!hasSourcePoses && ctx.contains("lastPose") && ctx["lastPose"].is_object()) {
            poses.push_back(ctx["lastPose"]);
        }
        if (poses.empty()) {
            out = in;
            stats["error"] = "没有可用的上游匹配位姿";
            stats["hit"] = false;
            return;
        }

        const std::string poseNode = poseSource_.empty()
                                         ? ctx.value("lastPoseNode", std::string())
                                         : poseSource_;
        if (count_ > 0) {
            // 修正个数模式：严格按上游结果序号从 #1 开始
            const int n = std::min<int>(count_, static_cast<int>(poses.size()));
            if (n > 1) {
                alignTiles(in, poses, poseNode, ctx, out, stats, n);
            } else {
                alignSingle(in, poses[0], poseNode, out, stats);
            }
        } else if (layout_ == "tile" && poses.size() > 1) {
            alignTiles(in, poses, poseNode, ctx, out, stats);
        } else {
            const int idx = std::clamp(poseIndex_, 0, static_cast<int>(poses.size()) - 1);
            alignSingle(in, poses[idx], poseNode, out, stats);
        }
    }

private:
    struct Geom {
        int tplW = 0, tplH = 0;
        float modelX = 0.0f, modelY = 0.0f;
        int tileW = 0, tileH = 0;
    };

    bool geometry(const json& pose, const cv::Mat& in, Geom& g) const {
        g.tplW = pose.value("tplW", 0);
        g.tplH = pose.value("tplH", 0);
        const float sx = pose.value("scaleX", 1.0f);
        const float sy = pose.value("scaleY", 1.0f);
        if (g.tplW <= 0 || g.tplH <= 0) {
            g.tplW = static_cast<int>(std::lround(pose.value("w", 0.0f) /
                                                  std::max(1e-6f, std::abs(sx))));
            g.tplH = static_cast<int>(std::lround(pose.value("h", 0.0f) /
                                                  std::max(1e-6f, std::abs(sy))));
        }
        if (g.tplW <= 0) g.tplW = in.cols;
        if (g.tplH <= 0) g.tplH = in.rows;
        g.modelX = pose.value("modelX", g.tplW * 0.5f);
        g.modelY = pose.value("modelY", g.tplH * 0.5f);
        const int needW = static_cast<int>(std::ceil(
            2 * std::max(g.modelX, g.tplW - 1 - g.modelX) + 1)) + 2 * padding_;
        const int needH = static_cast<int>(std::ceil(
            2 * std::max(g.modelY, g.tplH - 1 - g.modelY) + 1)) + 2 * padding_;
        g.tileW = outWidth_ > 0 ? outWidth_ : std::max(1, needW);
        g.tileH = outHeight_ > 0 ? outHeight_ : std::max(1, needH);
        return g.tileW > 0 && g.tileH > 0;
    }

    bool warpOne(const cv::Mat& in, const json& pose, const Geom& g, cv::Mat& warped) const {
        const float x = pose.value("x", 0.0f);
        const float y = pose.value("y", 0.0f);
        const float angle = pose.value("angle", 0.0f);
        const float sx = pose.value("scaleX", 1.0f);
        const float sy = pose.value("scaleY", 1.0f);
        const float skew = pose.value("skew", 0.0f);
        if (std::abs(sx) < 1e-6f || std::abs(sy) < 1e-6f) return false;

        const float a = angle * static_cast<float>(CV_PI) / 180.0f;
        const float ca = std::cos(a), sa = std::sin(a);
        const float tk = std::tan(skew * static_cast<float>(CV_PI) / 180.0f);
        const float a00 = ca * sx;
        const float a01 = ca * tk * sy - sa * sy;
        const float a10 = sa * sx;
        const float a11 = sa * tk * sy + ca * sy;
        const float det = a00 * a11 - a01 * a10;
        if (std::abs(det) < 1e-8f) return false;

        const double i00 = a11 / det;
        const double i01 = -a01 / det;
        const double i10 = -a10 / det;
        const double i11 = a00 / det;
        const double cx = g.tileW * 0.5;
        const double cy = g.tileH * 0.5;
        cv::Mat M = cv::Mat::zeros(2, 3, CV_64F);
        M.at<double>(0, 0) = i00;
        M.at<double>(0, 1) = i01;
        M.at<double>(0, 2) = cx - (i00 * x + i01 * y);
        M.at<double>(1, 0) = i10;
        M.at<double>(1, 1) = i11;
        M.at<double>(1, 2) = cy - (i10 * x + i11 * y);
        cv::warpAffine(in, warped, M, cv::Size(g.tileW, g.tileH), cv::INTER_LINEAR,
                       cv::BORDER_CONSTANT, cv::Scalar::all(fill_));
        return !warped.empty();
    }

    void drawTile(cv::Mat& canvas, const cv::Rect& box, const json& pose, const Geom& g) const {
        const double scale = std::max(0.55, canvas.cols / 1100.0);
        cv::rectangle(canvas, box, cv::Scalar(74, 158, 255), 1, cv::LINE_AA);
        const cv::Point c(box.x + box.width / 2, box.y + box.height / 2);
        cv::line(canvas, c - cv::Point(12, 0), c + cv::Point(12, 0),
                 cv::Scalar(0, 220, 120), 2, cv::LINE_AA);
        cv::line(canvas, c - cv::Point(0, 12), c + cv::Point(0, 12),
                 cv::Scalar(0, 220, 120), 2, cv::LINE_AA);
        const cv::Rect modelBox(static_cast<int>(std::lround(c.x - g.modelX)),
                                static_cast<int>(std::lround(c.y - g.modelY)),
                                g.tplW, g.tplH);
        cv::rectangle(canvas, modelBox, cv::Scalar(0, 220, 120), 1, cv::LINE_AA);
        const int idx = pose.value("index", 0);
        // 单元画布通常只有一百多像素，标签必须紧凑，否则会串到相邻格
        const std::string label = idx > 0
            ? "#" + std::to_string(idx) + "  " + cv::format("%.1fdeg", pose.value("angle", 0.0f))
            : cv::format("%.3f  %.1fdeg", pose.value("score", 0.0f), pose.value("angle", 0.0f));
        drawTag(canvas, cv::Point(box.x + 4, box.y + 16), label, cv::Scalar(0, 220, 120), scale);
    }

    void alignSingle(const cv::Mat& in, const json& pose, const std::string& poseNode,
                     cv::Mat& out, json& stats) const {
        Geom g;
        if (!geometry(pose, in, g)) {
            out = in;
            stats["error"] = "位姿/输出尺寸非法";
            stats["hit"] = false;
            return;
        }
        cv::Mat warped;
        if (!warpOne(in, pose, g, warped)) {
            out = in;
            stats["error"] = "位姿矩阵不可逆或尺度非法";
            stats["hit"] = false;
            return;
        }
        if (draw_) {
            cv::Mat canvas = asBGR(warped);
            drawTile(canvas, cv::Rect(0, 0, g.tileW, g.tileH), pose, g);
            out = canvas;
        } else {
            out = warped;
        }
        stats["hit"] = true;
        stats["layout"] = "single";
        stats["count"] = 1;
        stats["poseNode"] = poseNode;
        stats["index"] = pose.value("index", 0);
        stats["x"] = pose.value("x", 0.0f);
        stats["y"] = pose.value("y", 0.0f);
        stats["angle"] = pose.value("angle", 0.0f);
        stats["scaleX"] = pose.value("scaleX", 1.0f);
        stats["scaleY"] = pose.value("scaleY", 1.0f);
        stats["skew"] = pose.value("skew", 0.0f);
        stats["outWidth"] = g.tileW;
        stats["outHeight"] = g.tileH;
    }

    void alignTiles(const cv::Mat& in, const std::vector<json>& poses,
                    const std::string& poseNode, json& ctx, cv::Mat& out, json& stats,
                    int limit = -1) const {
        const int n = std::min<int>(limit > 0 ? limit : maxTargets_,
                                    static_cast<int>(poses.size()));
        Geom g;
        if (n <= 0 || !geometry(poses[0], in, g)) {
            out = in;
            stats["error"] = "位姿/输出尺寸非法";
            stats["hit"] = false;
            return;
        }
        const int cols = columns_ > 0 ? std::min(columns_, n)
                                      : std::max(1, static_cast<int>(std::ceil(std::sqrt(n))));
        const int rows = static_cast<int>(std::ceil(n / static_cast<double>(cols)));
        const int totalW = cols * g.tileW + (cols - 1) * gap_;
        const int totalH = rows * g.tileH + (rows - 1) * gap_;
        cv::Mat canvas = draw_ ? cv::Mat(totalH, totalW, CV_8UC3, cv::Scalar::all(fill_))
                               : cv::Mat(totalH, totalW, in.type(), cv::Scalar::all(fill_));

        int done = 0;
        for (int i = 0; i < n; ++i) {
            Geom gi;
            if (!geometry(poses[i], in, gi)) continue;
            cv::Mat warped;
            if (!warpOne(in, poses[i], gi, warped)) continue;
            const int col = i % cols, row = i / cols;
            const int x = col * (g.tileW + gap_);
            const int y = row * (g.tileH + gap_);
            const cv::Rect box(x, y, g.tileW, g.tileH);
            cv::Mat dst = canvas(box);
            if (draw_) {
                cv::Mat bgr = asBGR(warped);
                bgr.copyTo(dst);
                drawTile(canvas, box, poses[i], gi);
            } else {
                warped.copyTo(dst);
            }
            ++done;
        }
        out = canvas;
        ctx["tileLayout"] = {{"tileW", g.tileW}, {"tileH", g.tileH},
                             {"cols", cols}, {"rows", rows},
                             {"gap", gap_}, {"count", done}};
        stats["hit"] = done > 0;
        stats["layout"] = "tile";
        stats["count"] = done;
        stats["tiles"] = done;
        stats["poseNode"] = poseNode;
        stats["outWidth"] = totalW;
        stats["outHeight"] = totalH;
        if (!stats["hit"].get<bool>()) stats["error"] = "没有可对齐的位姿";

        json items = json::array();
        for (int i = 0; i < std::min<int>(done, static_cast<int>(poses.size())); ++i) {
            const auto& p = poses[i];
            items.push_back({{"index", p.value("index", i + 1)},
                             {"x", p.value("x", 0.0f)}, {"y", p.value("y", 0.0f)},
                             {"angle", p.value("angle", 0.0f)},
                             {"scaleX", p.value("scaleX", 1.0f)},
                             {"scaleY", p.value("scaleY", 1.0f)},
                             {"score", p.value("score", 0.0f)}});
        }
        if (done) stats["items"] = items;
    }

    std::string poseSource_;
    std::string layout_ = "single";
    int poseIndex_ = 0;
    int count_ = 0;              // >0: 从序号 #1 开始修正前 count 个；0: 沿用 layout 旧行为
    int maxTargets_ = 9, columns_ = 0, gap_ = 8;
    int outWidth_ = 0, outHeight_ = 0;
    int padding_ = 24, fill_ = 0;
    bool draw_ = true;
};

// 从位置修正的 tile 输出中切出指定目标，便于多目标分别接测量/检测算子。
class TileCropOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"tile_crop", "目标切片", "匹配",
                        {mkInt("index", "目标序号", 0, 99, 0, "int", "slider", true)}};
        return i;
    }
    void setParams(const json& p) override { index_ = pInt(p, "index", 0, 0, 99); }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        json ctx = json::object();
        applyCtx(in, out, stats, ctx);
    }

    void applyCtx(const cv::Mat& in, cv::Mat& out, json& stats, json& ctx) override {
        if (!ctx.contains("tileLayout") || !ctx["tileLayout"].is_object()) {
            out = in;
            stats["error"] = "上游没有位置修正 tile 布局";
            stats["hit"] = false;
            return;
        }
        const json& L = ctx["tileLayout"];
        const int count = L.value("count", 0);
        const int tileW = L.value("tileW", 0);
        const int tileH = L.value("tileH", 0);
        const int cols = std::max(1, L.value("cols", 1));
        const int gap = L.value("gap", 0);
        if (index_ < 0 || index_ >= count || tileW <= 0 || tileH <= 0) {
            out = in;
            stats["error"] = "目标序号越界或布局无效";
            stats["hit"] = false;
            return;
        }
        const int col = index_ % cols, row = index_ / cols;
        const int x = col * (tileW + gap), y = row * (tileH + gap);
        const cv::Rect r(x, y, tileW, tileH);
        if ((r & cv::Rect(0, 0, in.cols, in.rows)) != r) {
            out = in;
            stats["error"] = "切片超出图像范围";
            stats["hit"] = false;
            return;
        }
        out = in(r).clone();
        stats["hit"] = true;
        stats["index"] = index_;
        stats["x"] = x;
        stats["y"] = y;
        stats["w"] = tileW;
        stats["h"] = tileH;
    }

private:
    int index_ = 0;
};

inline void registerPoseOps(Registry& r) {
    r.add("pose_align", [] { return std::make_unique<PoseAlignOp>(); });
    r.add("tile_crop", [] { return std::make_unique<TileCropOp>(); });
}

} // namespace ops
