#pragma once
// 平面标定转换：把上游定位节点的像素位姿映射到世界/机器人坐标。
// 不覆盖 ctx["poses"]（像素位姿），单独写 ctx["worldPoses"]，
// 避免 pose_align / ROI 跟随把 mm 当像素使用。

#include "param.h"
#include "plane_calib.h"
#include "pose_common.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

namespace ops {

class CalibTransformOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"calib_transform", "标定转换", "定位",
                        {mkStr("calibId", "平面标定", "default", true),
                         mkStr("poseSource", "位姿来源节点", ""),
                         mkInt("poseIndex", "位姿序号", 0, 99, 0),
                         mkBool("flipX", "X 轴反向", false),
                         mkBool("flipY", "Y 轴反向", false),
                         mkFloat("angleOffset", "角度补偿 °", -180.0, 180.0, 0.0, 1.0),
                         mkBool("draw", "绘制", true)}};
        return i;
    }

    void setParams(const json& p) override {
        calibId_ = pStr(p, "calibId", "default");
        poseSource_ = pStr(p, "poseSource", "");
        poseIndex_ = pInt(p, "poseIndex", 0, 0, 99);
        flipX_ = pBool(p, "flipX", false);
        flipY_ = pBool(p, "flipY", false);
        angleOffset_ = pNum(p, "angleOffset", 0.0, -180.0, 180.0);
        draw_ = pBool(p, "draw", true);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        json ctx = json::object();
        applyCtx(in, out, stats, ctx);
    }

    void applyCtx(const cv::Mat& in, cv::Mat& out, json& stats, json& ctx) override {
        json calib;
        if (!plane_calib::PlaneCalibStore::instance().get(calibId_, calib)) {
            fail(in, out, stats, "平面标定不存在: " + calibId_);
            return;
        }
        cv::Mat H;
        std::string err;
        if (!plane_calib::matrixFromJson(calib, H, err)) {
            fail(in, out, stats, err);
            return;
        }

        std::vector<json> poses;
        std::string source = poseSource_;
        if (source.empty() && ctx.contains("lastPoseNode"))
            source = ctx.value("lastPoseNode", std::string());
        if (!source.empty() && ctx.contains("poses") && ctx["poses"].is_object() &&
            ctx["poses"].contains(source) && ctx["poses"][source].is_array()) {
            for (const auto& it : ctx["poses"][source]) poses.push_back(it);
        }
        if (poses.empty() && source.empty() && ctx.contains("lastPose") &&
            ctx["lastPose"].is_object()) {
            poses.push_back(ctx["lastPose"]);
        }
        if (poses.empty()) {
            fail(in, out, stats, "没有可用的上游位姿" +
                                 (source.empty() ? std::string() : ": " + source));
            return;
        }

        const std::string unit = calib.value("unit", "mm");
        const std::string type = calib.value("type", "");
        json items = json::array();
        for (int i = 0; i < static_cast<int>(poses.size()); ++i) {
            const json& pose = poses[static_cast<size_t>(i)];
            const double u = pose.value("x", 0.0);
            const double v = pose.value("y", 0.0);
            const double anglePx = pose.value("angle", 0.0);
            double x = 0.0, y = 0.0;
            if (!plane_calib::applyH(H, u, v, x, y)) {
                fail(in, out, stats, "位姿点无法映射到世界坐标");
                return;
            }
            // 用当前位置前进 10px 的方向向量估计世界角度；对单应变换也成立。
            const double rad = anglePx * CV_PI / 180.0;
            double x2 = 0.0, y2 = 0.0;
            if (!plane_calib::applyH(H, u + 10.0 * std::cos(rad),
                                     v + 10.0 * std::sin(rad), x2, y2)) {
                fail(in, out, stats, "位姿角度无法映射");
                return;
            }
            double angle = std::atan2(y2 - y, x2 - x) * 180.0 / CV_PI;
            if (flipX_) { x = -x; angle = 180.0 - angle; }
            if (flipY_) { y = -y; angle = -angle; }
            angle = normalizePoseAngle(angle + angleOffset_);
            items.push_back({
                {"index", pose.value("index", i + 1)},
                {"xPx", u}, {"yPx", v}, {"anglePx", anglePx},
                {"xMM", x}, {"yMM", y}, {"angleWorld", angle},
                {"x", x}, {"y", y}, {"angle", angle},
                {"score", pose.value("score", 1.0)},
                {"calibId", calibId_}, {"calibType", type}, {"unit", unit}
            });
        }

        const int pick = std::clamp(poseIndex_, 0, static_cast<int>(items.size()) - 1);
        const json& top = items[static_cast<size_t>(pick)];
        stats["count"] = static_cast<int>(items.size());
        stats["index"] = top.value("index", pick + 1);
        stats["xPx"] = top.value("xPx", 0.0);
        stats["yPx"] = top.value("yPx", 0.0);
        stats["anglePx"] = top.value("anglePx", 0.0);
        stats["xMM"] = top.value("xMM", 0.0);
        stats["yMM"] = top.value("yMM", 0.0);
        stats["x"] = stats["xMM"];
        stats["y"] = stats["yMM"];
        stats["angleWorld"] = top.value("angleWorld", 0.0);
        stats["angle"] = stats["angleWorld"];
        stats["calibId"] = calibId_;
        stats["calibType"] = type;
        stats["unit"] = unit;
        stats["calibRms"] = calib.value("rms", 0.0);
        stats["hit"] = true;
        stats["ok"] = true;
        stats["items"] = items;

        // 世界位姿单独成总线；像素位姿保持原样，位置修正/ROI 跟随继续用 ctx.poses。
        ctx["worldPoses"][nodeId] = items;
        ctx["lastWorldPose"] = items[0];
        ctx["lastWorldPoseNode"] = nodeId;

        if (!draw_) { out = in; return; }
        cv::Mat canvas = asBGR(in);
        const double u = top.value("xPx", 0.0);
        const double v = top.value("yPx", 0.0);
        cv::drawMarker(canvas, cv::Point(static_cast<int>(std::lround(u)),
                                         static_cast<int>(std::lround(v))),
                       cv::Scalar(0, 255, 255), cv::MARKER_CROSS, 14, 1, cv::LINE_AA);
        const double shown = top.value("angleWorld", 0.0);
        const double rr = shown * CV_PI / 180.0;
        const cv::Point2f p0(static_cast<float>(u), static_cast<float>(v));
        const cv::Point2f p1 = p0 + cv::Point2f(
            static_cast<float>(std::cos(rr) * 44.0),
            static_cast<float>(std::sin(rr) * 44.0));
        cv::arrowedLine(canvas, p0, p1, cv::Scalar(0, 255, 255), 2,
                        cv::LINE_AA, 0, 0.25);
        std::ostringstream oss;
        oss.setf(std::ios::fixed);
        oss.precision(2);
        oss << "X " << top.value("xMM", 0.0) << " " << unit
            << "  Y " << top.value("yMM", 0.0) << " " << unit
            << "  A " << shown << "deg";
        const int tx = std::clamp(static_cast<int>(p0.x) + 10, 4,
                                  std::max(4, canvas.cols - 8));
        const int ty = std::clamp(static_cast<int>(p0.y) + 28, 18,
                                  std::max(18, canvas.rows - 6));
        drawTag(canvas, cv::Point(tx, ty), oss.str(),
                cv::Scalar(0, 230, 255), 0.55);
        out = canvas;
    }

private:
    void fail(const cv::Mat& in, cv::Mat& out, json& stats, const std::string& err) const {
        out = in;
        stats["error"] = err;
        stats["hit"] = false;
        stats["ok"] = false;
    }

    std::string calibId_ = "default";
    std::string poseSource_;
    int poseIndex_ = 0;
    bool flipX_ = false, flipY_ = false;
    double angleOffset_ = 0.0;
    bool draw_ = true;
};

inline void registerPlaneCalibOps(Registry& r) {
    r.add("calib_transform", [] { return std::make_unique<CalibTransformOp>(); });
}

} // namespace ops
