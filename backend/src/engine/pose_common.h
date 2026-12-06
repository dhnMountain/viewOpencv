#pragma once
// 位姿总线公共助手：匹配/定位类节点把结果写入管线上下文，
// 位置修正、ROI 跟随和标定转换统一从这里取值。

#include "param.h"

#include <cmath>
#include <string>

namespace ops {

// 归一化到 (-180, 180]
inline double normalizePoseAngle(double a) {
    a = std::fmod(a + 180.0, 360.0);
    if (a < 0.0) a += 360.0;
    return a - 180.0;
}

// 归一化到 [0, 180)
inline double normalizeAxisAngle(double a) {
    a = std::fmod(a, 180.0);
    if (a < 0.0) a += 180.0;
    return a;
}

// 位姿数组写入 ctx["poses"][nodeId]，并更新 lastPose/lastPoseNode，
// 与 contour_match / feature_match 原有约定保持一致。
inline void publishPose(json& ctx, const std::string& nodeId, const json& items) {
    if (!items.is_array() || items.empty()) return;
    ctx["poses"][nodeId] = items;
    ctx["lastPose"] = items[0];
    ctx["lastPoseNode"] = nodeId;
}

} // namespace ops
