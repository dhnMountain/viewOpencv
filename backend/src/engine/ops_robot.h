#pragma once
// 模拟机器人通信输出：不建立真实网络连接，直接把机器人报文写到节点 stats，
// 前端节点卡片展示 payload，用于联调报文格式、字段和角度方向。
//
// 真实 TCP/Modbus 版可以在同一层替换 transport，不影响上游定位/标定链路。

#include "param.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace ops {

class RobotOutputOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"robot_output", "机器人输出（模拟）", "通信",
                        {mkStr("poseSource", "位姿来源节点", "", true),
                         mkInt("poseIndex", "位姿序号", 0, 99, 0),
                         mkStr("gateSource", "判定来源节点（可选）", ""),
                         mkEnum("format", "报文格式", {"json", "ascii"}, "json", true),
                         mkEnum("angleMode", "角度输出", {"360", "signed"}, "360", true),
                         mkFloat("angleOffset", "角度补偿 °", -180.0, 180.0, 0.0, 1.0),
                         mkBool("requireOk", "要求上游判定 OK", false),
                         mkBool("draw", "绘制模拟发送标记", true)}};
        return i;
    }

    void setParams(const json& p) override {
        poseSource_ = pStr(p, "poseSource", "");
        poseIndex_ = pInt(p, "poseIndex", 0, 0, 99);
        gateSource_ = pStr(p, "gateSource", "");
        format_ = pStr(p, "format", "json");
        angleMode_ = pStr(p, "angleMode", "360");
        angleOffset_ = pNum(p, "angleOffset", 0.0, -180.0, 180.0);
        requireOk_ = pBool(p, "requireOk", false);
        draw_ = pBool(p, "draw", true);
        seq_ = 0;
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        json ctx = json::object();
        applyCtx(in, out, stats, ctx);
    }

    void applyCtx(const cv::Mat& in, cv::Mat& out, json& stats, json& ctx) override {
        out = in;
        std::vector<json> poses;
        std::string source = poseSource_;
        bool world = false;

        if (!source.empty()) {
            if (ctx.contains("worldPoses") && ctx["worldPoses"].is_object() &&
                ctx["worldPoses"].contains(source) &&
                ctx["worldPoses"][source].is_array() &&
                !ctx["worldPoses"][source].empty()) {
                for (const auto& p : ctx["worldPoses"][source]) poses.push_back(p);
                world = true;
            } else if (ctx.contains("poses") && ctx["poses"].is_object() &&
                       ctx["poses"].contains(source) &&
                       ctx["poses"][source].is_array() &&
                       !ctx["poses"][source].empty()) {
                for (const auto& p : ctx["poses"][source]) poses.push_back(p);
            }
        } else {
            if (ctx.contains("lastWorldPose") && ctx["lastWorldPose"].is_object()) {
                poses.push_back(ctx["lastWorldPose"]);
                world = true;
            } else if (ctx.contains("lastPose") && ctx["lastPose"].is_object()) {
                poses.push_back(ctx["lastPose"]);
            }
        }

        if (poses.empty()) {
            fail(stats, "没有可用的位姿: " +
                        (source.empty() ? std::string("empty") : source));
            return;
        }

        const int pick = std::clamp(poseIndex_, 0, static_cast<int>(poses.size()) - 1);
        const json& p = poses[static_cast<size_t>(pick)];
        double x = world ? p.value("xMM", p.value("x", 0.0)) : p.value("x", 0.0);
        double y = world ? p.value("yMM", p.value("y", 0.0)) : p.value("y", 0.0);
        double angle = world ? p.value("angleWorld", p.value("angle", 0.0))
                             : p.value("angle", 0.0);
        double angle360 = p.value("angle360", angle < 0.0 ? angle + 360.0 : angle);
        if (angleMode_ == "360") {
            angle360 = std::fmod(angle360 + angleOffset_ + 360.0, 360.0);
            if (angle360 < 0.01 || angle360 > 359.99) angle360 = 0.0;
            angle = angle360;
        } else {
            angle = normalizeAngle(angle + angleOffset_);
            angle360 = angle < 0.0 ? angle + 360.0 : angle;
        }
        const std::string unit = world ? p.value("unit", "mm") : "px";
        const std::string frame = world ? "world" : "image";
        std::string shownSource = source;
        if (shownSource.empty()) {
            shownSource = world ? ctx.value("lastWorldPoseNode", std::string())
                                : ctx.value("lastPoseNode", std::string());
        }
        bool sourceOk = true;
        if (!source.empty() && ctx.contains("results") && ctx["results"].is_object() &&
            ctx["results"].contains(source)) {
            sourceOk = ctx["results"][source].value("ok", true);
        }
        bool gateOk = true;
        if (!gateSource_.empty() && ctx.contains("results") &&
            ctx["results"].is_object() && ctx["results"].contains(gateSource_)) {
            gateOk = ctx["results"][gateSource_].value("ok", true);
        }
        const bool valid = std::isfinite(x) && std::isfinite(y) &&
                           std::isfinite(angle) && std::isfinite(angle360);
        const bool ok = valid && gateOk && (!requireOk_ || sourceOk);
        const double score = p.value("score", 1.0);
        ++seq_;

        std::ostringstream oss;
        oss.setf(std::ios::fixed);
        oss.precision(3);
        std::string payload;
        if (format_ == "ascii") {
            oss << "RES," << seq_ << "," << (valid ? 1 : 0) << ","
                << (ok ? 1 : 0) << "," << x << "," << y << ","
                << angle << "," << unit << "," << score << "\r\n";
            payload = oss.str();
        } else {
            json j = {
                {"seq", seq_}, {"valid", valid ? 1 : 0}, {"ok", ok ? 1 : 0},
                {"x", std::round(x * 1000.0) / 1000.0},
                {"y", std::round(y * 1000.0) / 1000.0},
                {"angle", std::round(angle * 1000.0) / 1000.0},
                {"unit", unit}, {"frame", frame}, {"score", score},
                {"source", shownSource},
            };
            payload = j.dump();
        }

        stats["sent"] = true;
        stats["simulated"] = true;
        stats["seq"] = seq_;
        stats["valid"] = valid;
        stats["ok"] = ok;
        stats["hit"] = ok;
        stats["judgeEnabled"] = true;
        stats["x"] = x;
        stats["y"] = y;
        stats["angle"] = angle;
        stats["angle360"] = angle360;
        stats["unit"] = unit;
        stats["frame"] = frame;
        stats["source"] = shownSource;
        stats["gateSource"] = gateSource_;
        stats["gateOk"] = gateOk;
        stats["format"] = format_;
        stats["payload"] = payload;
        stats["bytes"] = static_cast<int>(payload.size());
        if (!ok) {
            stats["judgeReason"] = "上游位姿无效或判定 NG";
            stats["error"] = stats["judgeReason"];
        }

        ctx["robotTx"] = {{"seq", seq_}, {"valid", valid}, {"ok", ok},
                          {"payload", payload}};
        ctx["lastRobotTx"] = ctx["robotTx"];

        if (!draw_) return;
        cv::Mat canvas = asBGR(in);
        std::ostringstream badge;
        badge.setf(std::ios::fixed);
        badge.precision(2);
        badge << "MOCK TX  seq " << seq_ << "  X " << x << " " << unit
              << "  Y " << y << "  A " << angle;
        drawTag(canvas, cv::Point(8, canvas.rows >= 40 ? 20 : 14),
                badge.str(), ok ? cv::Scalar(0, 255, 0) : cv::Scalar(40, 40, 230),
                std::clamp(canvas.cols / 1400.0, 0.5, 1.0));
        out = canvas;
    }

private:
    static double normalizeAngle(double a) {
        a = std::fmod(a + 180.0, 360.0);
        if (a < 0.0) a += 360.0;
        return a - 180.0;
    }

    void fail(json& stats, const std::string& err) {
        stats["sent"] = false;
        stats["simulated"] = true;
        stats["valid"] = false;
        stats["ok"] = false;
        stats["hit"] = false;
        stats["judgeEnabled"] = true;
        stats["error"] = err;
        stats["judgeReason"] = err;
        stats["payload"] = "";
    }

    std::string poseSource_;
    int poseIndex_ = 0;
    std::string gateSource_;
    std::string format_ = "json";
    std::string angleMode_ = "360";
    double angleOffset_ = 0.0;
    bool requireOk_ = false;
    bool draw_ = true;
    long long seq_ = 0;
};

inline void registerRobotOps(Registry& r) {
    r.add("robot_output", [] { return std::make_unique<RobotOutputOp>(); });
}

} // namespace ops
