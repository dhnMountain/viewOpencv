#pragma once
// 示例资产自动生成：五种 YOLO 训练类型的示例数据集 + 使用示例测试场景。
// 全部用 OpenCV 绘制合成场景（不依赖 Python / 入库示例图），同一套渲染函数同时产出
// 训练数据集标注与测试场景真值，保证训练 / 测试分布一致。
//
// 对外接口（demo::DemoGen 单例）：
//   init(dataRoot)              设置 data 根目录（需先初始化 DatasetStore）
//   catalog()                   JSON：5 个示例数据集状态 + 25 个场景列表
//   startEnsure(tasks, force)   异步生成缺失的示例数据集（后台线程 + 进度）
//   progressJson()              生成进度
//   scenePng(key, refresh, ...) 生成/读取测试场景 PNG 与真值

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <nlohmann/json.hpp>

#include "dataset_store.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace demo {

using json = nlohmann::json;
namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// 基础工具
// ---------------------------------------------------------------------------
struct Rand {
    std::mt19937 g;
    explicit Rand(uint32_t seed) : g(seed) {}
    double uni(double a, double b) {
        return std::uniform_real_distribution<double>(a, b)(g);
    }
    int ri(int a, int b) {
        if (b <= a) return a;
        return std::uniform_int_distribution<int>(a, b)(g);
    }
    bool chance(double p) { return uni(0.0, 1.0) < p; }
};

inline int clampU8(double v) {
    return static_cast<int>(std::clamp(v, 0.0, 255.0));
}

inline double normAngleDeg(double deg) {
    double d = std::fmod(deg + 90.0, 180.0);
    if (d < 0) d += 180.0;
    return d - 90.0;
}

inline uint32_t seedOf(const std::string& s, uint32_t salt = 0) {
    uint32_t h = 2166136261u ^ salt;
    for (unsigned char c : s) {
        h ^= c;
        h *= 16777619u;
    }
    return h;
}

inline cv::Point2f dirDeg(double deg) {
    const double a = deg * CV_PI / 180.0;
    return cv::Point2f(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
}

// 与 Ultralytics xywhr2xyxyxyxy 同顺序的四角
inline void obbCorners(double cx, double cy, double w, double h, double angleDeg,
                       cv::Point2f out[4]) {
    const double a = angleDeg * CV_PI / 180.0;
    const double c = std::cos(a), s = std::sin(a);
    const double dxw = w / 2.0 * c, dyw = w / 2.0 * s;
    const double dxh = -h / 2.0 * s, dyh = h / 2.0 * c;
    out[0] = cv::Point2f(static_cast<float>(cx + dxw + dxh), static_cast<float>(cy + dyw + dyh));
    out[1] = cv::Point2f(static_cast<float>(cx + dxw - dxh), static_cast<float>(cy + dyw - dyh));
    out[2] = cv::Point2f(static_cast<float>(cx - dxw - dxh), static_cast<float>(cy - dyw - dyh));
    out[3] = cv::Point2f(static_cast<float>(cx - dxw + dxh), static_cast<float>(cy - dyw + dyh));
}

inline cv::Rect clampRect(cv::Rect r, int w, int h) {
    int x1 = std::clamp(r.x, 0, w - 1);
    int y1 = std::clamp(r.y, 0, h - 1);
    int x2 = std::clamp(r.x + r.width, 1, w);
    int y2 = std::clamp(r.y + r.height, 1, h);
    if (x2 <= x1) x2 = std::min(w, x1 + 1);
    if (y2 <= y1) y2 = std::min(h, y1 + 1);
    return cv::Rect(x1, y1, x2 - x1, y2 - y1);
}

inline cv::Rect unionRects(const std::vector<cv::Rect>& rs) {
    if (rs.empty()) return cv::Rect();
    cv::Rect u = rs[0];
    for (size_t i = 1; i < rs.size(); ++i) u |= rs[i];
    return u;
}

inline cv::Rect rectAround(const std::vector<cv::Point2f>& pts, int pad) {
    float mnx = 1e9f, mny = 1e9f, mxx = -1e9f, mxy = -1e9f;
    for (const auto& p : pts) {
        mnx = std::min(mnx, p.x);
        mny = std::min(mny, p.y);
        mxx = std::max(mxx, p.x);
        mxy = std::max(mxy, p.y);
    }
    if (pts.empty()) return cv::Rect();
    return cv::Rect(static_cast<int>(std::floor(mnx)) - pad,
                    static_cast<int>(std::floor(mny)) - pad,
                    static_cast<int>(std::ceil(mxx - mnx)) + pad * 2,
                    static_cast<int>(std::ceil(mxy - mny)) + pad * 2);
}

// ---------------------------------------------------------------------------
// 背景
// ---------------------------------------------------------------------------
inline cv::Mat brushedMetal(Rand& r, int w = 640, int h = 480, int base = 160) {
    cv::Mat img(h, w, CV_8UC3);
    img.setTo(cv::Scalar(clampU8(base - 12), clampU8(base - 2), clampU8(base + 8)));
    for (int i = 0; i < w * 3; ++i) {
        const int y = r.ri(0, h - 1);
        const int x0 = r.ri(-80, w - 40);
        const int x1 = x0 + r.ri(60, 420);
        const int d = r.ri(-20, 20);
        const cv::Scalar col(clampU8(base - 12 + d), clampU8(base - 2 + d),
                             clampU8(base + 8 + d));
        cv::line(img, cv::Point(x0, y), cv::Point(x1, y + r.ri(-1, 1)), col, r.ri(1, 2),
                 cv::LINE_AA);
    }
    // 柔和反光
    cv::Mat layer = img.clone();
    cv::ellipse(layer, cv::Point(w / 3 + r.ri(-30, 30), h / 4),
                cv::Size(w / 3, h / 5), -14, 0, 360, cv::Scalar(232, 236, 240),
                cv::FILLED, cv::LINE_AA);
    cv::addWeighted(layer, 0.10, img, 0.90, 0, img);
    return img;
}

inline cv::Mat conveyorBg(Rand& r, int w = 640, int h = 480) {
    cv::Mat img(h, w, CV_8UC3, cv::Scalar(40, 42, 46));
    // 皮带横向纹理
    for (int y = 0; y < h; y += 34) {
        cv::line(img, cv::Point(0, y), cv::Point(w, y), cv::Scalar(30, 32, 36), 2, cv::LINE_AA);
        cv::line(img, cv::Point(0, y + 3), cv::Point(w, y + 3), cv::Scalar(58, 60, 66), 1,
                 cv::LINE_AA);
    }
    for (int i = 0; i < 140; ++i) {
        const int y = r.ri(30, h - 30);
        const int x0 = r.ri(-40, w - 30);
        cv::line(img, cv::Point(x0, y), cv::Point(x0 + r.ri(30, 120), y),
                 cv::Scalar(r.ri(34, 52), r.ri(36, 54), r.ri(40, 58)), 1, cv::LINE_AA);
    }
    // 上下金属护栏
    for (int rail = 0; rail < 2; ++rail) {
        const int y0 = rail == 0 ? 0 : h - 30;
        cv::rectangle(img, cv::Rect(0, y0, w, 30), cv::Scalar(118, 124, 132), cv::FILLED);
        cv::line(img, cv::Point(0, y0 + 1), cv::Point(w, y0 + 1), cv::Scalar(70, 74, 82), 2,
                 cv::LINE_AA);
        cv::line(img, cv::Point(0, y0 + 29), cv::Point(w, y0 + 29), cv::Scalar(58, 62, 70), 2,
                 cv::LINE_AA);
        for (int x = 40; x < w; x += 86) {
            cv::circle(img, cv::Point(x, y0 + 15), 5, cv::Scalar(62, 66, 74), cv::FILLED,
                       cv::LINE_AA);
            cv::circle(img, cv::Point(x - 1, y0 + 14), 2, cv::Scalar(160, 166, 174), cv::FILLED,
                       cv::LINE_AA);
        }
    }
    return img;
}

// 局部半透明椭圆叠加
inline void blendEllipse(cv::Mat& img, cv::Point c, cv::Size axes, double angle,
                         cv::Scalar col, double alpha) {
    cv::Mat layer = img.clone();
    cv::ellipse(layer, c, axes, angle, 0, 360, col, cv::FILLED, cv::LINE_AA);
    cv::addWeighted(layer, alpha, img, 1.0 - alpha, 0, img);
}

// ---------------------------------------------------------------------------
// 数据集 / 场景定义
// ---------------------------------------------------------------------------
struct DatasetSpec {
    std::string task;
    std::string name;
    std::vector<std::string> classes;
    std::vector<std::string> kptNames;
    int count = 0;
    std::string modelName;
    std::string desc;
};

inline const std::vector<DatasetSpec>& datasetSpecs() {
    static const std::vector<DatasetSpec> specs = {
        {"detect", "示例·表面缺陷", {"划痕", "污渍", "凹坑", "裂纹", "工件"}, {}, 180,
         "示例·表面缺陷 v1", "金属板划痕 / 污渍 / 凹坑 / 裂纹与传送带工件定位"},
        {"classify", "示例·外观分类", {"正面", "反面", "划伤", "污渍", "缺角"}, {}, 250,
         "示例·外观分类 v1", "工业件整图分类：正反面与三类表面不良"},
        {"segment", "示例·缺陷分割", {"划痕", "污渍", "凹坑", "裂纹", "缺口"}, {}, 150,
         "示例·缺陷分割 v1", "缺陷实例分割：轮廓、面积与主轴角度"},
        {"pose", "示例·机构姿态", {"拨杆", "指针", "旋钮", "夹爪", "连杆"},
         {"轴心", "杆端", "基准点"}, 200, "示例·机构姿态 v1",
         "关键点姿态：拨杆 / 指针 / 旋钮 / 夹爪 / 连杆角度"},
        {"obb", "示例·旋转框定位", {"长条", "板件", "标签", "连接器", "包装盒"}, {}, 200,
         "示例·旋转框定位 v1", "带角度旋转框：斜放工件定位与角度测量"}};
    return specs;
}

inline const DatasetSpec* specOfTask(const std::string& task) {
    for (const auto& s : datasetSpecs())
        if (s.task == task) return &s;
    return nullptr;
}

inline std::vector<std::string> allTasks() {
    std::vector<std::string> v;
    for (const auto& s : datasetSpecs()) v.push_back(s.task);
    return v;
}

struct SceneSpec {
    std::string key;
    std::string task;
    std::string name;
    int classIdx = -1;   // -1 = 混合场景（全部类别）
};

inline const std::vector<SceneSpec>& sceneSpecs() {
    static const std::vector<SceneSpec> scenes = {
        {"det-scratch", "detect", "划痕检测", 0},
        {"det-stain", "detect", "污渍检测", 1},
        {"det-dent", "detect", "凹坑检测", 2},
        {"det-crack", "detect", "裂纹检测", 3},
        {"det-workpiece", "detect", "工件定位", 4},
        {"cls-front", "classify", "正反面·正面", 0},
        {"cls-back", "classify", "正反面·反面", 1},
        {"cls-scratch", "classify", "表面划伤分类", 2},
        {"cls-stain", "classify", "表面污渍分类", 3},
        {"cls-chip", "classify", "缺角不良分类", 4},
        {"seg-scratch", "segment", "划痕分割", 0},
        {"seg-stain", "segment", "污渍分割", 1},
        {"seg-dent", "segment", "凹坑分割", 2},
        {"seg-crack", "segment", "裂纹分割", 3},
        {"seg-chip", "segment", "缺口分割", 4},
        {"pose-lever", "pose", "拨杆角度", 0},
        {"pose-gauge", "pose", "指针角度", 1},
        {"pose-knob", "pose", "旋钮档位", 2},
        {"pose-gripper", "pose", "夹爪开合", 3},
        {"pose-link", "pose", "连杆摆角", 4},
        {"obb-bar", "obb", "斜放长条", 0},
        {"obb-plate", "obb", "斜放板件", 1},
        {"obb-label", "obb", "斜放标签", 2},
        {"obb-connector", "obb", "斜放连接器", 3},
        {"obb-mixed", "obb", "斜放工件混检", -1},
        {"gray-match", "classic", "灰度匹配·旋转工件", -1},
        {"gray-match-mask", "classic", "灰度匹配·抗遮挡（掩膜）", -1}};
    return scenes;
}

inline const SceneSpec* sceneSpecOf(const std::string& key) {
    for (const auto& s : sceneSpecs())
        if (s.key == key) return &s;
    return nullptr;
}

// ---------------------------------------------------------------------------
// 目标检测场景绘制
// ---------------------------------------------------------------------------
inline cv::Rect drawScratch(cv::Mat& img, Rand& r) {
    const int W = img.cols, H = img.rows;
    const int cx = r.ri(120, W - 120), cy = r.ri(95, H - 95);
    const double ang = r.uni(-28, 28) * CV_PI / 180.0;
    const int len = r.ri(90, 220);
    const int n = 4;
    std::vector<cv::Point> pts;
    for (int i = 0; i <= n; ++i) {
        const double t = i / static_cast<double>(n);
        const double off = r.uni(-9, 9);
        const double x = cx + (t - 0.5) * len * std::cos(ang) - off * std::sin(ang);
        const double y = cy + (t - 0.5) * len * std::sin(ang) + off * std::cos(ang);
        pts.emplace_back(static_cast<int>(std::lround(x)), static_cast<int>(std::lround(y)));
    }
    const int th = r.ri(2, 4);
    for (size_t i = 0; i + 1 < pts.size(); ++i)
        cv::line(img, pts[i], pts[i + 1], cv::Scalar(26, 28, 34), th, cv::LINE_AA);
    for (size_t i = 0; i + 1 < pts.size(); ++i)
        cv::line(img, pts[i] + cv::Point(1, -1), pts[i + 1] + cv::Point(1, -1),
                 cv::Scalar(212, 216, 222), 1, cv::LINE_AA);
    cv::Rect bb = cv::boundingRect(pts);
    bb.x -= th + 6;
    bb.y -= th + 6;
    bb.width += 2 * (th + 6);
    bb.height += 2 * (th + 6);
    return clampRect(bb, W, H);
}

inline cv::Rect drawStain(cv::Mat& img, Rand& r) {
    const int W = img.cols, H = img.rows;
    const int cx = r.ri(90, W - 90), cy = r.ri(80, H - 80);
    const int n = r.ri(4, 7);
    cv::Rect bb(cx - 46, cy - 46, 92, 92);
    cv::Mat layer = img.clone();
    for (int i = 0; i < n; ++i) {
        const int ox = r.ri(-24, 24), oy = r.ri(-20, 20);
        const int rx = r.ri(13, 32), ry = r.ri(10, 25);
        const double ang = r.uni(0, 180);
        cv::ellipse(layer, cv::Point(cx + ox, cy + oy), cv::Size(rx, ry), ang, 0, 360,
                    cv::Scalar(28, 40, 62), cv::FILLED, cv::LINE_AA);
        cv::Rect b(cx + ox - rx - 4, cy + oy - rx - 4, 2 * rx + 8, 2 * rx + 8);
        bb |= b;
    }
    for (int i = 0; i < n / 2; ++i) {
        const int ox = r.ri(-14, 14), oy = r.ri(-12, 12);
        cv::ellipse(layer, cv::Point(cx + ox, cy + oy), cv::Size(r.ri(8, 16), r.ri(6, 13)),
                    r.uni(0, 180), 0, 360, cv::Scalar(18, 24, 36), cv::FILLED, cv::LINE_AA);
    }
    const cv::Rect roi = clampRect(bb, W, H);
    cv::Mat blended = img.clone();
    cv::addWeighted(layer, 0.78, img, 0.22, 0, blended);
    blended(roi).copyTo(img(roi));
    return roi;
}

inline cv::Rect drawDent(cv::Mat& img, Rand& r) {
    const int W = img.cols, H = img.rows;
    const int rad = r.ri(14, 26);
    const int cx = r.ri(rad + 10, W - rad - 10), cy = r.ri(rad + 10, H - rad - 10);
    cv::circle(img, cv::Point(cx, cy), rad, cv::Scalar(46, 50, 56), cv::FILLED, cv::LINE_AA);
    cv::circle(img, cv::Point(cx, cy), rad, cv::Scalar(20, 22, 26), 2, cv::LINE_AA);
    cv::circle(img, cv::Point(cx - rad / 4, cy - rad / 4),
               std::max(2, static_cast<int>(rad * 0.5)), cv::Scalar(96, 102, 110),
               cv::FILLED, cv::LINE_AA);
    cv::circle(img, cv::Point(cx + rad / 5, cy + rad / 5),
               std::max(1, static_cast<int>(rad * 0.24)), cv::Scalar(24, 26, 30),
               cv::FILLED, cv::LINE_AA);
    cv::Rect bb(cx - rad - 6, cy - rad - 6, 2 * rad + 12, 2 * rad + 12);
    return clampRect(bb, W, H);
}

inline cv::Rect drawCrack(cv::Mat& img, Rand& r) {
    const int W = img.cols, H = img.rows;
    const int cx = r.ri(130, W - 130), cy = r.ri(100, H - 100);
    const double ang = r.uni(-35, 35) * CV_PI / 180.0;
    const int len = r.ri(110, 250);
    const int seg = r.ri(6, 9);
    std::vector<cv::Point> pts;
    for (int i = 0; i <= seg; ++i) {
        const double t = i / static_cast<double>(seg);
        const double off = (i == 0 || i == seg) ? 0.0 : r.uni(-15, 15);
        const double x = cx + (t - 0.5) * len * std::cos(ang) - off * std::sin(ang);
        const double y = cy + (t - 0.5) * len * std::sin(ang) + off * std::cos(ang);
        pts.emplace_back(static_cast<int>(std::lround(x)), static_cast<int>(std::lround(y)));
    }
    for (size_t i = 0; i + 1 < pts.size(); ++i)
        cv::line(img, pts[i], pts[i + 1], cv::Scalar(22, 24, 28), r.ri(2, 3), cv::LINE_AA);
    // 分叉
    const size_t bi = pts.size() / 2;
    const double ba = r.uni(-90, 90);
    cv::line(img, pts[bi],
             cv::Point(static_cast<int>(pts[bi].x + 45 * std::cos(ang + ba)),
                       static_cast<int>(pts[bi].y + 45 * std::sin(ang + ba))),
             cv::Scalar(24, 26, 30), 2, cv::LINE_AA);
    cv::Rect bb = cv::boundingRect(pts);
    bb.x -= 18;
    bb.y -= 18;
    bb.width += 36;
    bb.height += 36;
    return clampRect(bb, W, H);
}

// 工件：旋转矩形 + 孔 + 槽，返回外接框；outAngle 回传长边方向角（(-90,90]）
inline cv::Rect drawWorkpiece(cv::Mat& img, Rand& r, int cx, int cy, double* outAngle = nullptr) {
    const double w = r.uni(48, 74), h = r.uni(34, 54), ang = r.uni(-18, 18);
    if (outAngle)
        *outAngle = normAngleDeg(w >= h ? ang : ang + 90.0);
    cv::Point2f cs[4];
    obbCorners(cx, cy, w, h, ang, cs);
    std::vector<cv::Point> poly;
    for (int i = 0; i < 4; ++i) poly.emplace_back(static_cast<int>(std::lround(cs[i].x)),
                                                  static_cast<int>(std::lround(cs[i].y)));
    const int tone = r.ri(140, 168);
    cv::fillConvexPoly(img, poly, cv::Scalar(tone - 8, tone, tone + 8), cv::LINE_AA);
    cv::polylines(img, poly, true, cv::Scalar(58, 62, 70), 2, cv::LINE_AA);
    const double c = std::cos(ang * CV_PI / 180.0), s = std::sin(ang * CV_PI / 180.0);
    auto L = [&](double lx, double ly) {
        return cv::Point(static_cast<int>(std::lround(cx + lx * c - ly * s)),
                         static_cast<int>(std::lround(cy + lx * s + ly * c)));
    };
    // 中心孔与亮边
    cv::circle(img, L(0, 0), static_cast<int>(std::min(w, h) * 0.16),
               cv::Scalar(42, 46, 54), cv::FILLED, cv::LINE_AA);
    cv::circle(img, L(-1, -1), static_cast<int>(std::min(w, h) * 0.16) + 1,
               cv::Scalar(210, 214, 220), 1, cv::LINE_AA);
    // 两端小槽
    cv::line(img, L(-w * 0.33, h * 0.18), L(-w * 0.18, h * 0.18), cv::Scalar(70, 74, 82), 2,
             cv::LINE_AA);
    cv::line(img, L(w * 0.18, -h * 0.18), L(w * 0.33, -h * 0.18), cv::Scalar(70, 74, 82), 2,
             cv::LINE_AA);
    // 高光
    cv::line(img, L(-w * 0.3, -h * 0.32), L(w * 0.25, -h * 0.32),
             cv::Scalar(225, 228, 232), 1, cv::LINE_AA);
    cv::Rect bb = rectAround(std::vector<cv::Point2f>(cs, cs + 4), 6);
    return clampRect(bb, img.cols, img.rows);
}

// 组合检测场景：defects 类别 0..3 画在金属板上；classIdx=4 画传送带工件
struct DetSample {
    cv::Mat img;
    std::vector<cv::Rect> boxes;
    std::vector<int> classes;
    std::vector<double> angles;  // 可选：与 boxes 对齐的真值角度（工件类），缺陷类不使用
};

inline void addDetectDefect(DetSample& s, Rand& r, int cls) {
    cv::Rect bb;
    if (cls == 0) bb = drawScratch(s.img, r);
    else if (cls == 1) bb = drawStain(s.img, r);
    else if (cls == 2) bb = drawDent(s.img, r);
    else bb = drawCrack(s.img, r);
    if (bb.width < 6 || bb.height < 6) return;
    s.boxes.push_back(bb);
    s.classes.push_back(cls);
}

inline DetSample renderDetectDataset(int primaryCls, Rand& r) {
    DetSample s;
    if (primaryCls == 4) {
        s.img = conveyorBg(r, 640, 480);
        const int n = r.ri(3, 6);
        std::vector<cv::Point> placed;
        for (int i = 0; i < n; ++i) {
            for (int t = 0; t < 80; ++t) {
                const int cx = r.ri(70, 570), cy = r.ri(75, 405);
                bool ok = true;
                for (const auto& p : placed) {
                    if (std::hypot(p.x - cx, p.y - cy) < 86) { ok = false; break; }
                }
                if (!ok) continue;
                placed.emplace_back(cx, cy);
                double ang = 0.0;
                const cv::Rect bb = drawWorkpiece(s.img, r, cx, cy, &ang);
                if (bb.width >= 10 && bb.height >= 10) {
                    s.boxes.push_back(bb);
                    s.classes.push_back(4);
                    s.angles.push_back(ang);
                }
                break;
            }
        }
    } else {
        s.img = brushedMetal(r, 640, 480);
        const int n = r.ri(1, 3);
        for (int i = 0; i < n; ++i) addDetectDefect(s, r, primaryCls);
        if (r.chance(0.30)) {
            int extra = r.ri(0, 3);
            if (extra == primaryCls) extra = (extra + 1) % 4;
            addDetectDefect(s, r, extra);
        }
    }
    return s;
}

inline DetSample renderDetectScene(int classIdx, uint32_t seed) {
    Rand r(seed);
    DetSample s;
    if (classIdx == 4) {
        s.img = conveyorBg(r, 640, 480);
        const std::vector<cv::Point> centers = {{150, 140}, {470, 130}, {190, 345}, {440, 350}};
        for (const auto& c : centers) {
            double ang = 0.0;
            const cv::Rect bb = drawWorkpiece(s.img, r, c.x, c.y, &ang);
            s.boxes.push_back(bb);
            s.classes.push_back(4);
            s.angles.push_back(ang);
        }
    } else {
        s.img = brushedMetal(r, 640, 480);
        const int n = classIdx == 0 ? 3 : (classIdx == 3 ? 2 : 3);
        for (int i = 0; i < n; ++i) addDetectDefect(s, r, classIdx);
    }
    return s;
}

// ---------------------------------------------------------------------------
// 整图分类场景绘制
// ---------------------------------------------------------------------------
inline cv::Mat renderClassify(int cls, Rand& r, int S = 448) {
    cv::Mat img = brushedMetal(r, S, S, 122);
    const double cx = S / 2.0 + r.uni(-8, 8), cy = S / 2.0 + r.uni(-8, 8);
    const double R = r.uni(128, 142);
    const double rotDeg = r.uni(-14, 14);
    const double rot = rotDeg * CV_PI / 180.0;
    auto L = [&](double lx, double ly) {
        return cv::Point(static_cast<int>(std::lround(cx + lx * std::cos(rot) - ly * std::sin(rot))),
                         static_cast<int>(std::lround(cy + lx * std::sin(rot) + ly * std::cos(rot))));
    };
    const cv::Point c(static_cast<int>(std::lround(cx)), static_cast<int>(std::lround(cy)));

    blendEllipse(img, cv::Point(c.x + 10, c.y + 12), cv::Size(static_cast<int>(R), static_cast<int>(R)),
                 0, cv::Scalar(16, 18, 22), 0.42);
    const int tone = r.ri(-8, 10);
    cv::circle(img, c, static_cast<int>(R), cv::Scalar(120 + tone, 128 + tone, 138 + tone),
               cv::FILLED, cv::LINE_AA);
    cv::circle(img, c, static_cast<int>(R), cv::Scalar(42, 46, 54), 4, cv::LINE_AA);
    const int innerTone = cls == 1 ? 176 : 200;
    cv::circle(img, c, static_cast<int>(R - 11),
               cv::Scalar(innerTone - 10 + tone, innerTone + tone, innerTone + 10 + tone),
               cv::FILLED, cv::LINE_AA);
    cv::circle(img, c, static_cast<int>(R - 11), cv::Scalar(86, 92, 100), 2, cv::LINE_AA);

    if (cls == 1) {
        // 反面：同心沟槽 + 边缘缺口标识，无螺栓孔
        for (double k : {0.42, 0.68, 0.86}) {
            cv::circle(img, c, static_cast<int>(R * k), cv::Scalar(94, 100, 110), 2, cv::LINE_AA);
            cv::circle(img, c, static_cast<int>(R * k) + 1, cv::Scalar(214, 218, 224), 1,
                       cv::LINE_AA);
        }
        std::vector<cv::Point> notch = {L(R * 0.72, -R * 0.16), L(R * 0.98, -R * 0.13),
                                        L(R * 0.98, R * 0.13), L(R * 0.72, R * 0.16)};
        cv::fillConvexPoly(img, notch, cv::Scalar(44, 48, 56), cv::LINE_AA);
    } else {
        // 正面：中心孔 + 三螺栓孔 + 弧刻线
        cv::circle(img, c, static_cast<int>(R * 0.16), cv::Scalar(38, 42, 50), cv::FILLED,
                   cv::LINE_AA);
        cv::circle(img, c, static_cast<int>(R * 0.16), cv::Scalar(92, 98, 106), 2, cv::LINE_AA);
        for (int k = 0; k < 3; ++k) {
            const double a = rot + k * 2.0 * CV_PI / 3.0 + 0.35;
            const cv::Point hp = L(R * 0.56 * std::cos(a), R * 0.56 * std::sin(a));
            const int hr = static_cast<int>(R * 0.105);
            cv::circle(img, hp, hr, cv::Scalar(40, 44, 52), cv::FILLED, cv::LINE_AA);
            cv::circle(img, hp, hr, cv::Scalar(228, 232, 236), 1, cv::LINE_AA);
            cv::circle(img, hp + cv::Point(-hr / 3, -hr / 3), std::max(1, hr / 3),
                       cv::Scalar(90, 96, 104), cv::FILLED, cv::LINE_AA);
        }
        cv::ellipse(img, c, cv::Size(static_cast<int>(R * 0.76), static_cast<int>(R * 0.76)),
                    rotDeg + 25, 0, 110, cv::Scalar(80, 86, 94), 2, cv::LINE_AA);
    }

    if (cls == 2) {
        // 划伤：多条长划痕
        const int n = r.ri(3, 5);
        for (int i = 0; i < n; ++i) {
            const double a = r.uni(0, CV_PI);
            const double off = r.uni(-0.35, 0.35) * R;
            const cv::Point p0 = L(-std::cos(a) * R * 0.78 - std::sin(a) * off,
                                   -std::sin(a) * R * 0.78 + std::cos(a) * off);
            const cv::Point p1 = L(std::cos(a) * R * 0.78 - std::sin(a) * off,
                                   std::sin(a) * R * 0.78 + std::cos(a) * off);
            cv::line(img, p0, p1, cv::Scalar(34, 38, 44), r.ri(2, 4), cv::LINE_AA);
            cv::line(img, p0 + cv::Point(1, -1), p1 + cv::Point(1, -1),
                     cv::Scalar(232, 236, 240), 1, cv::LINE_AA);
        }
    } else if (cls == 3) {
        // 污渍：不透明深色油污斑块
        const int n = r.ri(3, 6);
        cv::Mat layer = img.clone();
        for (int i = 0; i < n; ++i) {
            const double a = r.uni(0, 2 * CV_PI), rr = r.uni(0, R * 0.58);
            const cv::Point p = L(rr * std::cos(a), rr * std::sin(a));
            cv::ellipse(layer, p, cv::Size(r.ri(18, 42), r.ri(12, 30)), r.uni(0, 180), 0, 360,
                        cv::Scalar(26, 38, 64), cv::FILLED, cv::LINE_AA);
        }
        for (int i = 0; i < n / 2; ++i) {
            const double a = r.uni(0, 2 * CV_PI), rr = r.uni(0, R * 0.42);
            cv::ellipse(layer, L(rr * std::cos(a), rr * std::sin(a)),
                        cv::Size(r.ri(8, 18), r.ri(6, 14)), r.uni(0, 180), 0, 360,
                        cv::Scalar(16, 22, 34), cv::FILLED, cv::LINE_AA);
        }
        cv::addWeighted(layer, 0.86, img, 0.14, 0, img);
    } else if (cls == 4) {
        // 缺角：沿圆周切掉一块扇形
        const double th = rot + r.uni(0, 2 * CV_PI);
        const double half = 0.34;
        std::vector<cv::Point> wedge;
        for (int k = 0; k <= 8; ++k) {
            const double a = th - half + 2 * half * k / 8.0;
            wedge.push_back(L(std::cos(a) * (R - 2), std::sin(a) * (R - 2)));
        }
        for (int k = 8; k >= 0; --k) {
            const double a = th - half + 2 * half * k / 8.0;
            const double rr = R * 0.60 + r.uni(-6, 6);
            wedge.push_back(L(std::cos(a) * rr, std::sin(a) * rr));
        }
        cv::fillPoly(img, std::vector<std::vector<cv::Point>>{wedge}, cv::Scalar(116, 120, 128),
                     cv::LINE_AA);
        for (int k = 0; k < 8; ++k) {
            const double a = th - half + 2 * half * k / 8.0;
            const double a2 = th - half + 2 * half * (k + 1) / 8.0;
            const double r1 = R * 0.60 + r.uni(-5, 5), r2 = R * 0.60 + r.uni(-5, 5);
            cv::line(img, L(std::cos(a) * r1, std::sin(a) * r1),
                     L(std::cos(a2) * r2, std::sin(a2) * r2), cv::Scalar(34, 38, 44), 2,
                     cv::LINE_AA);
        }
    }
    // 轻微模糊，消除锯齿
    cv::GaussianBlur(img, img, cv::Size(3, 3), 0.6);
    return img;
}

inline cv::Mat renderClassifyScene(int cls, uint32_t seed) {
    Rand r(seed);
    return renderClassify(cls, r, 448);
}

// ---------------------------------------------------------------------------
// 实例分割场景绘制
// ---------------------------------------------------------------------------
struct SegOut {
    cv::Mat img;
    std::vector<std::vector<cv::Point>> polys;
    std::vector<int> classes;
};

inline std::vector<cv::Point> polyFromMask(const cv::Mat& mask) {
    std::vector<std::vector<cv::Point>> cs;
    cv::findContours(mask.clone(), cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (cs.empty()) return {};
    size_t best = 0;
    for (size_t i = 1; i < cs.size(); ++i)
        if (cv::contourArea(cs[i]) > cv::contourArea(cs[best])) best = i;
    std::vector<cv::Point> approx;
    const double eps = std::max(1.2, cv::arcLength(cs[best], true) * 0.012);
    cv::approxPolyDP(cs[best], approx, eps, true);
    if (approx.size() < 3) approx = cs[best];
    // 至少 3 个点；若仍不足则用外接矩形补齐
    if (approx.size() < 3) {
        const cv::Rect r = cv::boundingRect(cs[best]);
        return {{r.x, r.y}, {r.x + r.width, r.y}, {r.x + r.width, r.y + r.height},
                {r.x, r.y + r.height}};
    }
    return approx;
}

inline bool addSegDefect(SegOut& s, Rand& r, int cls) {
    const int W = s.img.cols, H = s.img.rows;
    if (cls == 0 || cls == 3) {
        // 划痕 / 裂纹：粗折线 → 掩膜轮廓 → 多边形
        const int cx = r.ri(120, W - 120), cy = r.ri(95, H - 95);
        const double ang = r.uni(-32, 32) * CV_PI / 180.0;
        const int len = cls == 0 ? r.ri(100, 200) : r.ri(130, 250);
        const int seg = cls == 0 ? 4 : r.ri(6, 8);
        const int th = cls == 0 ? r.ri(6, 9) : r.ri(5, 7);
        std::vector<cv::Point> pts;
        for (int i = 0; i <= seg; ++i) {
            const double t = i / static_cast<double>(seg);
            const double off = (cls == 3 && i > 0 && i < seg) ? r.uni(-16, 16) : r.uni(-5, 5);
            pts.emplace_back(static_cast<int>(std::lround(
                                 cx + (t - 0.5) * len * std::cos(ang) - off * std::sin(ang))),
                             static_cast<int>(std::lround(
                                 cy + (t - 0.5) * len * std::sin(ang) + off * std::cos(ang))));
        }
        cv::Mat mask = cv::Mat::zeros(H, W, CV_8UC1);
        for (size_t i = 0; i + 1 < pts.size(); ++i)
            cv::line(mask, pts[i], pts[i + 1], cv::Scalar(255), th, cv::LINE_AA);
        std::vector<cv::Point> poly = polyFromMask(mask);
        if (poly.size() < 3) return false;
        for (size_t i = 0; i + 1 < pts.size(); ++i) {
            cv::line(s.img, pts[i], pts[i + 1], cv::Scalar(30, 32, 38), th, cv::LINE_AA);
            cv::line(s.img, pts[i] + cv::Point(1, -1), pts[i + 1] + cv::Point(1, -1),
                     cv::Scalar(210, 214, 220), 1, cv::LINE_AA);
        }
        s.polys.push_back(std::move(poly));
        s.classes.push_back(cls);
        return true;
    }
    if (cls == 1) {
        // 污渍：不规则多边形
        const int cx = r.ri(90, W - 90), cy = r.ri(80, H - 80);
        const int n = r.ri(9, 13);
        const double baseR = r.uni(20, 40);
        std::vector<cv::Point> poly;
        const double a0 = r.uni(0, 2 * CV_PI);
        for (int i = 0; i < n; ++i) {
            const double a = a0 + 2 * CV_PI * i / n;
            const double rr = baseR * r.uni(0.72, 1.28);
            poly.emplace_back(static_cast<int>(std::lround(cx + rr * std::cos(a))),
                              static_cast<int>(std::lround(cy + rr * std::sin(a))));
        }
        cv::fillPoly(s.img, std::vector<std::vector<cv::Point>>{poly},
                     cv::Scalar(28, 40, 62), cv::LINE_AA);
        const double ra = r.uni(0, 2 * CV_PI), rr = baseR * 0.35;
        cv::ellipse(s.img, cv::Point(static_cast<int>(cx + rr * std::cos(ra)),
                                     static_cast<int>(cy + rr * std::sin(ra))),
                    cv::Size(static_cast<int>(baseR * 0.5), static_cast<int>(baseR * 0.35)),
                    r.uni(0, 180), 0, 360, cv::Scalar(18, 24, 36), cv::FILLED, cv::LINE_AA);
        s.polys.push_back(std::move(poly));
        s.classes.push_back(1);
        return true;
    }
    if (cls == 2) {
        // 凹坑：椭圆 → 多边形
        const int rx = r.ri(13, 24), ry = r.ri(11, 21);
        const int cx = r.ri(rx + 10, W - rx - 10), cy = r.ri(ry + 10, H - ry - 10);
        const double ang = r.ri(0, 179);
        std::vector<cv::Point> poly;
        cv::ellipse2Poly(cv::Point(cx, cy), cv::Size(rx, ry), static_cast<int>(ang), 0, 360, 16,
                         poly);
        cv::fillPoly(s.img, std::vector<std::vector<cv::Point>>{poly},
                     cv::Scalar(46, 50, 56), cv::LINE_AA);
        cv::polylines(s.img, poly, true, cv::Scalar(20, 22, 26), 2, cv::LINE_AA);
        cv::circle(s.img, cv::Point(cx - rx / 3, cy - ry / 3), std::max(2, rx / 3),
                   cv::Scalar(96, 102, 110), cv::FILLED, cv::LINE_AA);
        s.polys.push_back(std::move(poly));
        s.classes.push_back(2);
        return true;
    }
    // 缺口：在零件边缘切一块四边形缺口
    {
        const int plateCx = r.ri(220, 420), plateCy = r.ri(150, 330);
        const int pw = r.ri(190, 240), ph = r.ri(120, 160);
        const cv::Rect plate(plateCx - pw / 2, plateCy - ph / 2, pw, ph);
        cv::rectangle(s.img, plate, cv::Scalar(148, 154, 164), cv::FILLED);
        cv::rectangle(s.img, plate, cv::Scalar(62, 66, 74), 2, cv::LINE_AA);
        const int nw = r.ri(26, 42), nh = r.ri(22, 36);
        // 在底边随机位置切缺口
        const int nx = r.ri(plate.x + 24, plate.x + plate.width - nw - 24);
        const int ny = plate.y + plate.height;
        std::vector<cv::Point> poly = {{nx, ny}, {nx + nw, ny},
                                       {nx + nw - r.ri(4, 12), ny - nh + 6},
                                       {nx + r.ri(4, 12), ny - nh}};
        cv::fillPoly(s.img, std::vector<std::vector<cv::Point>>{poly},
                     cv::Scalar(44, 48, 56), cv::LINE_AA);
        cv::line(s.img, poly[3], poly[2], cv::Scalar(120, 126, 134), 1, cv::LINE_AA);
        s.polys.push_back(std::move(poly));
        s.classes.push_back(4);
        return true;
    }
}

inline SegOut renderSegDataset(int primaryCls, Rand& r) {
    SegOut s;
    s.img = brushedMetal(r, 640, 480);
    const int n = r.ri(1, 2);
    for (int i = 0; i < n; ++i) {
        for (int t = 0; t < 10; ++t) {
            SegOut one;
            one.img = s.img.clone();
            if (addSegDefect(one, r, primaryCls)) {
                s = std::move(one);
                break;
            }
        }
    }
    if (s.polys.empty()) addSegDefect(s, r, primaryCls);
    if (r.chance(0.25)) {
        int extra = r.ri(0, 4);
        if (extra == primaryCls) extra = (extra + 1) % 5;
        addSegDefect(s, r, extra);
    }
    cv::GaussianBlur(s.img, s.img, cv::Size(3, 3), 0.5);
    return s;
}

inline SegOut renderSegScene(int classIdx, uint32_t seed) {
    Rand r(seed);
    SegOut s;
    s.img = brushedMetal(r, 640, 480);
    const int n = classIdx == 0 ? 2 : (classIdx == 3 ? 2 : 2);
    for (int i = 0; i < n; ++i) {
        for (int t = 0; t < 10; ++t) {
            SegOut one = s;
            if (addSegDefect(one, r, classIdx)) {
                s = std::move(one);
                break;
            }
        }
    }
    cv::GaussianBlur(s.img, s.img, cv::Size(3, 3), 0.5);
    return s;
}

// ---------------------------------------------------------------------------
// 姿态关键点场景绘制
// ---------------------------------------------------------------------------
struct PoseOut {
    cv::Mat img;
    cv::Rect box;
    cv::Point2f kpts[3];   // 轴心 / 杆端 / 基准点
    double angle = 0.0;
};

inline double kptAngleDeg(const cv::Point2f& p0, const cv::Point2f& p1, const cv::Point2f& p2) {
    const double vx1 = p1.x - p0.x, vy1 = p1.y - p0.y;
    const double vx2 = p2.x - p0.x, vy2 = p2.y - p0.y;
    const double cross = vx1 * vy2 - vy1 * vx2;
    const double dot = vx1 * vx2 + vy1 * vy2;
    return std::fabs(std::atan2(cross, dot)) * 180.0 / CV_PI;
}

inline std::vector<cv::Point> toIntPoly(const std::vector<cv::Point2f>& pts) {
    std::vector<cv::Point> out;
    for (const auto& p : pts)
        out.emplace_back(static_cast<int>(std::lround(p.x)), static_cast<int>(std::lround(p.y)));
    return out;
}

inline void drawDashLine(cv::Mat& img, cv::Point a, cv::Point b, cv::Scalar col, int th = 1) {
    const double dx = b.x - a.x, dy = b.y - a.y;
    const double len = std::hypot(dx, dy);
    if (len < 1) return;
    const int n = std::max(1, static_cast<int>(len / 12));
    for (int i = 0; i < n; i += 2) {
        const double t0 = i / static_cast<double>(n), t1 = std::min(1.0, (i + 1) / static_cast<double>(n));
        cv::line(img,
                 cv::Point(static_cast<int>(a.x + dx * t0), static_cast<int>(a.y + dy * t0)),
                 cv::Point(static_cast<int>(a.x + dx * t1), static_cast<int>(a.y + dy * t1)), col, th,
                 cv::LINE_AA);
    }
}

inline void drawAngleArc(cv::Mat& img, cv::Point2f p, cv::Point2f q, cv::Point2f t,
                         cv::Scalar col) {
    const double a1 = std::atan2(q.y - p.y, q.x - p.x) * 180.0 / CV_PI;
    const double a2 = std::atan2(t.y - p.y, t.x - p.x) * 180.0 / CV_PI;
    double diff = a2 - a1;
    while (diff > 180) diff -= 360;
    while (diff < -180) diff += 360;
    const int rad = 38;
    const int start = static_cast<int>(std::lround(a1));
    const int end = static_cast<int>(std::lround(a1 + diff));
    cv::ellipse(img, cv::Point(static_cast<int>(p.x), static_cast<int>(p.y)),
                cv::Size(rad, rad), 0, start, end, col, 2, cv::LINE_AA);
}

// cls: 0 拨杆, 1 指针, 2 旋钮, 3 夹爪, 4 连杆；forcedAngle>0 用固定角度（场景用）
inline PoseOut renderPose(int cls, Rand& r, int W = 640, int H = 480, double forcedAngle = -1.0) {
    PoseOut o;
    o.img = brushedMetal(r, W, H, 116);
    const double cx = (forcedAngle > 0) ? (W / 2.0) : static_cast<double>(r.ri(190, W - 190));
    const double cy = (forcedAngle > 0) ? (H / 2.0) : static_cast<double>(r.ri(170, H - 170));
    double aDeg = forcedAngle > 0 ? forcedAngle : r.uni(16, 54);
    if (forcedAngle > 0) {
        // 场景固定角度：仅位置微调，角度保持真值稳定
    } else if (r.ri(0, 1) == 0) {
        aDeg = -aDeg;
    }
    const double aRad = aDeg * CV_PI / 180.0;

    if (cls == 0) {
        // 拨杆：轴心 P，基准向右，杆端 T
        const cv::Point2f P(static_cast<float>(cx - 30), static_cast<float>(cy + 40));
        const double len = 112;
        const cv::Point2f T(P.x + static_cast<float>(len * std::cos(aRad)),
                            P.y + static_cast<float>(len * std::sin(aRad)));
        const cv::Point2f Q(P.x + 92, P.y);
        // 底座
        cv::rectangle(o.img, cv::Rect(static_cast<int>(P.x - 34), static_cast<int>(P.y - 18), 68, 36),
                      cv::Scalar(56, 62, 72), cv::FILLED);
        cv::rectangle(o.img, cv::Rect(static_cast<int>(P.x - 34), static_cast<int>(P.y - 18), 68, 36),
                      cv::Scalar(20, 22, 28), 2, cv::LINE_AA);
        drawDashLine(o.img, cv::Point(static_cast<int>(P.x), static_cast<int>(P.y)),
                     cv::Point(static_cast<int>(Q.x), static_cast<int>(Q.y)),
                     cv::Scalar(210, 214, 222), 2);
        cv::circle(o.img, cv::Point(static_cast<int>(Q.x), static_cast<int>(Q.y)), 5,
                   cv::Scalar(60, 190, 230), cv::FILLED, cv::LINE_AA);
        // 杆
        cv::line(o.img, cv::Point(static_cast<int>(P.x), static_cast<int>(P.y)),
                 cv::Point(static_cast<int>(T.x), static_cast<int>(T.y)),
                 cv::Scalar(48, 54, 64), 14, cv::LINE_AA);
        cv::line(o.img, cv::Point(static_cast<int>(P.x), static_cast<int>(P.y)),
                 cv::Point(static_cast<int>(T.x), static_cast<int>(T.y)),
                 cv::Scalar(176, 184, 194), 8, cv::LINE_AA);
        cv::circle(o.img, cv::Point(static_cast<int>(T.x), static_cast<int>(T.y)), 11,
                   cv::Scalar(58, 86, 222), cv::FILLED, cv::LINE_AA);
        cv::circle(o.img, cv::Point(static_cast<int>(P.x), static_cast<int>(P.y)), 10,
                   cv::Scalar(210, 214, 220), cv::FILLED, cv::LINE_AA);
        cv::circle(o.img, cv::Point(static_cast<int>(P.x), static_cast<int>(P.y)), 10,
                   cv::Scalar(30, 34, 40), 2, cv::LINE_AA);
        drawAngleArc(o.img, P, Q, T, cv::Scalar(58, 86, 222));
        o.kpts[0] = P;
        o.kpts[1] = T;
        o.kpts[2] = Q;
    } else if (cls == 1) {
        // 指针：表盘 + 指针（基准向右）
        const cv::Point2f O(static_cast<float>(cx), static_cast<float>(cy));
        const double R = 104;
        const cv::Point c(static_cast<int>(O.x), static_cast<int>(O.y));
        cv::circle(o.img, c, static_cast<int>(R), cv::Scalar(38, 42, 50), cv::FILLED, cv::LINE_AA);
        cv::circle(o.img, c, static_cast<int>(R - 7), cv::Scalar(214, 218, 224), cv::FILLED,
                   cv::LINE_AA);
        for (int k = 0; k < 12; ++k) {
            const double ta = k * 30.0;
            const cv::Point2f d = dirDeg(ta);
            cv::line(o.img,
                     cv::Point(static_cast<int>(O.x + d.x * (R - 16)), static_cast<int>(O.y + d.y * (R - 16))),
                     cv::Point(static_cast<int>(O.x + d.x * (R - 6)), static_cast<int>(O.y + d.y * (R - 6))),
                     cv::Scalar(60, 66, 74), k == 0 ? 3 : 1, cv::LINE_AA);
        }
        const cv::Point2f T(O.x + static_cast<float>(R * 0.82 * std::cos(aRad)),
                            O.y + static_cast<float>(R * 0.82 * std::sin(aRad)));
        // 基准点放在表盘外侧右侧的支架上，与盘内刻度明确区分
        const cv::Point2f Q(O.x + static_cast<float>(R + 26), O.y);
        cv::line(o.img, cv::Point(static_cast<int>(O.x), static_cast<int>(O.y)),
                 cv::Point(static_cast<int>(T.x), static_cast<int>(T.y)),
                 cv::Scalar(48, 54, 210), 6, cv::LINE_AA);
        // 杆端：红色圆点 + 白圈，突出关键点 2
        cv::circle(o.img, cv::Point(static_cast<int>(T.x), static_cast<int>(T.y)), 7,
                   cv::Scalar(48, 54, 210), cv::FILLED, cv::LINE_AA);
        cv::circle(o.img, cv::Point(static_cast<int>(T.x), static_cast<int>(T.y)), 8,
                   cv::Scalar(240, 244, 248), 2, cv::LINE_AA);
        cv::circle(o.img, c, 10, cv::Scalar(40, 44, 52), cv::FILLED, cv::LINE_AA);
        cv::circle(o.img, c, 4, cv::Scalar(220, 224, 230), cv::FILLED, cv::LINE_AA);
        cv::rectangle(o.img,
                      cv::Rect(static_cast<int>(Q.x) - 10, static_cast<int>(Q.y) - 16, 20, 32),
                      cv::Scalar(70, 76, 86), cv::FILLED);
        cv::rectangle(o.img,
                      cv::Rect(static_cast<int>(Q.x) - 10, static_cast<int>(Q.y) - 16, 20, 32),
                      cv::Scalar(30, 34, 40), 2, cv::LINE_AA);
        // 基准点：青色圆点 + 白圈
        cv::circle(o.img, cv::Point(static_cast<int>(Q.x), static_cast<int>(Q.y)), 8,
                   cv::Scalar(60, 190, 230), cv::FILLED, cv::LINE_AA);
        cv::circle(o.img, cv::Point(static_cast<int>(Q.x), static_cast<int>(Q.y)), 9,
                   cv::Scalar(240, 244, 248), 2, cv::LINE_AA);
        o.kpts[0] = O;
        o.kpts[1] = T;
        o.kpts[2] = Q;
    } else if (cls == 2) {
        // 旋钮：基准朝上，指示线偏转
        const cv::Point2f O(static_cast<float>(cx), static_cast<float>(cy));
        const cv::Point c(static_cast<int>(O.x), static_cast<int>(O.y));
        cv::circle(o.img, c, 76, cv::Scalar(50, 56, 66), cv::FILLED, cv::LINE_AA);
        cv::circle(o.img, c, 76, cv::Scalar(24, 26, 32), 2, cv::LINE_AA);
        for (int k = 0; k < 16; ++k) {
            const double ta = k * 22.5;
            const cv::Point2f d = dirDeg(ta);
            cv::line(o.img,
                     cv::Point(static_cast<int>(O.x + d.x * 66), static_cast<int>(O.y + d.y * 66)),
                     cv::Point(static_cast<int>(O.x + d.x * 74), static_cast<int>(O.y + d.y * 74)),
                     cv::Scalar(170, 178, 188), 2, cv::LINE_AA);
        }
        cv::circle(o.img, c, 56, cv::Scalar(112, 120, 132), cv::FILLED, cv::LINE_AA);
        cv::circle(o.img, c, 56, cv::Scalar(34, 38, 46), 2, cv::LINE_AA);
        const double dirDeg2 = -90.0 + aDeg;
        const cv::Point2f d = dirDeg(dirDeg2);
        // 指示线加长加粗并伸出旋钮帽，杆端加白圈圆点，关键点更显著
        const cv::Point2f T(O.x + d.x * 62, O.y + d.y * 62);
        const cv::Point2f Q(O.x, O.y - 80);
        cv::line(o.img, cv::Point(static_cast<int>(O.x), static_cast<int>(O.y)),
                 cv::Point(static_cast<int>(T.x), static_cast<int>(T.y)),
                 cv::Scalar(40, 140, 240), 9, cv::LINE_AA);
        cv::circle(o.img, cv::Point(static_cast<int>(T.x), static_cast<int>(T.y)), 8,
                   cv::Scalar(40, 140, 240), cv::FILLED, cv::LINE_AA);
        cv::circle(o.img, cv::Point(static_cast<int>(T.x), static_cast<int>(T.y)), 9,
                   cv::Scalar(240, 244, 248), 2, cv::LINE_AA);
        cv::circle(o.img, c, 8, cv::Scalar(230, 234, 238), cv::FILLED, cv::LINE_AA);
        // 基准点：青色圆点 + 白圈（替代小矩形，关键点更易学习）
        cv::circle(o.img, cv::Point(static_cast<int>(Q.x), static_cast<int>(Q.y)), 9,
                   cv::Scalar(60, 190, 230), cv::FILLED, cv::LINE_AA);
        cv::circle(o.img, cv::Point(static_cast<int>(Q.x), static_cast<int>(Q.y)), 10,
                   cv::Scalar(240, 244, 248), 2, cv::LINE_AA);
        drawAngleArc(o.img, O, Q, T, cv::Scalar(58, 86, 222));
        o.kpts[0] = O;
        o.kpts[1] = T;
        o.kpts[2] = Q;
    } else if (cls == 3) {
        // 夹爪：基准朝右，上颚与基准夹角 = 单边张角
        const cv::Point2f P(static_cast<float>(cx - 70), static_cast<float>(cy));
        const double half = std::fabs(aDeg);
        const double L = 116;
        const cv::Point2f Q(P.x + 86, P.y);
        const cv::Point2f Tup(P.x + static_cast<float>(L * std::cos(-half * CV_PI / 180.0)),
                              P.y + static_cast<float>(L * std::sin(-half * CV_PI / 180.0)));
        const cv::Point2f Tdn(P.x + static_cast<float>(L * std::cos(half * CV_PI / 180.0)),
                              P.y + static_cast<float>(L * std::sin(half * CV_PI / 180.0)));
        cv::rectangle(o.img, cv::Rect(static_cast<int>(P.x - 34), static_cast<int>(P.y - 26), 54, 52),
                      cv::Scalar(56, 62, 72), cv::FILLED);
        cv::rectangle(o.img, cv::Rect(static_cast<int>(P.x - 34), static_cast<int>(P.y - 26), 54, 52),
                      cv::Scalar(20, 22, 28), 2, cv::LINE_AA);
        drawDashLine(o.img, cv::Point(static_cast<int>(P.x), static_cast<int>(P.y)),
                     cv::Point(static_cast<int>(Q.x), static_cast<int>(Q.y)),
                     cv::Scalar(210, 214, 222), 2);
        cv::circle(o.img, cv::Point(static_cast<int>(Q.x), static_cast<int>(Q.y)), 5,
                   cv::Scalar(60, 190, 230), cv::FILLED, cv::LINE_AA);
        for (const cv::Point2f& tip : {Tup, Tdn}) {
            cv::line(o.img, cv::Point(static_cast<int>(P.x), static_cast<int>(P.y)),
                     cv::Point(static_cast<int>(tip.x), static_cast<int>(tip.y)),
                     cv::Scalar(40, 46, 56), 13, cv::LINE_AA);
            cv::line(o.img, cv::Point(static_cast<int>(P.x), static_cast<int>(P.y)),
                     cv::Point(static_cast<int>(tip.x), static_cast<int>(tip.y)),
                     cv::Scalar(168, 176, 186), 8, cv::LINE_AA);
            cv::circle(o.img, cv::Point(static_cast<int>(tip.x), static_cast<int>(tip.y)), 8,
                       cv::Scalar(70, 76, 86), cv::FILLED, cv::LINE_AA);
        }
        cv::circle(o.img, cv::Point(static_cast<int>(P.x), static_cast<int>(P.y)), 11,
                   cv::Scalar(214, 218, 224), cv::FILLED, cv::LINE_AA);
        cv::circle(o.img, cv::Point(static_cast<int>(P.x), static_cast<int>(P.y)), 11,
                   cv::Scalar(30, 34, 40), 2, cv::LINE_AA);
        drawAngleArc(o.img, P, Q, Tup, cv::Scalar(58, 86, 222));
        o.kpts[0] = P;
        o.kpts[1] = Tup;
        o.kpts[2] = Q;
    } else {
        // 连杆：轴心 P，杆端 T，基准向右
        const cv::Point2f P(static_cast<float>(cx - 85), static_cast<float>(cy + 35));
        const double L = 156;
        const cv::Point2f T(P.x + static_cast<float>(L * std::cos(aRad)),
                            P.y + static_cast<float>(L * std::sin(aRad)));
        const cv::Point2f Q(P.x + static_cast<float>(L * 0.86), P.y);
        cv::rectangle(o.img, cv::Rect(static_cast<int>(P.x - 28), static_cast<int>(P.y - 22), 56, 44),
                      cv::Scalar(56, 62, 72), cv::FILLED);
        cv::rectangle(o.img, cv::Rect(static_cast<int>(P.x - 28), static_cast<int>(P.y - 22), 56, 44),
                      cv::Scalar(20, 22, 28), 2, cv::LINE_AA);
        drawDashLine(o.img, cv::Point(static_cast<int>(P.x), static_cast<int>(P.y)),
                     cv::Point(static_cast<int>(Q.x), static_cast<int>(Q.y)),
                     cv::Scalar(210, 214, 222), 2);
        cv::circle(o.img, cv::Point(static_cast<int>(Q.x), static_cast<int>(Q.y)), 5,
                   cv::Scalar(60, 190, 230), cv::FILLED, cv::LINE_AA);
        cv::line(o.img, cv::Point(static_cast<int>(P.x), static_cast<int>(P.y)),
                 cv::Point(static_cast<int>(T.x), static_cast<int>(T.y)),
                 cv::Scalar(38, 44, 54), 17, cv::LINE_AA);
        cv::line(o.img, cv::Point(static_cast<int>(P.x), static_cast<int>(P.y)),
                 cv::Point(static_cast<int>(T.x), static_cast<int>(T.y)),
                 cv::Scalar(66, 134, 206), 12, cv::LINE_AA);
        cv::circle(o.img, cv::Point(static_cast<int>(T.x), static_cast<int>(T.y)), 10,
                   cv::Scalar(214, 218, 224), cv::FILLED, cv::LINE_AA);
        cv::circle(o.img, cv::Point(static_cast<int>(T.x), static_cast<int>(T.y)), 10,
                   cv::Scalar(30, 34, 40), 2, cv::LINE_AA);
        cv::circle(o.img, cv::Point(static_cast<int>(P.x), static_cast<int>(P.y)), 10,
                   cv::Scalar(214, 218, 224), cv::FILLED, cv::LINE_AA);
        cv::circle(o.img, cv::Point(static_cast<int>(P.x), static_cast<int>(P.y)), 10,
                   cv::Scalar(30, 34, 40), 2, cv::LINE_AA);
        drawAngleArc(o.img, P, Q, T, cv::Scalar(58, 86, 222));
        o.kpts[0] = P;
        o.kpts[1] = T;
        o.kpts[2] = Q;
    }

    // 关键点/几何外接框
    std::vector<cv::Point2f> pts = {o.kpts[0], o.kpts[1], o.kpts[2]};
    const int pad = (cls == 1) ? 116 : (cls == 2 ? 86 : 46);
    cv::Rect bb = rectAround(pts, pad);
    if (cls == 2) {
        cv::Point2f c = o.kpts[0];
        bb = cv::Rect(static_cast<int>(c.x - 86), static_cast<int>(c.y - 92), 172, 180);
    }
    o.box = clampRect(bb, W, H);
    o.angle = kptAngleDeg(o.kpts[0], o.kpts[1], o.kpts[2]);
    cv::GaussianBlur(o.img, o.img, cv::Size(3, 3), 0.5);
    return o;
}

inline double scenePoseAngle(int cls) {
    switch (cls) {
        case 0: return 28.0;
        case 1: return 35.0;
        case 2: return 45.0;
        case 3: return 30.0;
        default: return 42.0;
    }
}

// ---------------------------------------------------------------------------
// 旋转框 OBB 场景绘制
// ---------------------------------------------------------------------------
inline void drawObbObject(cv::Mat& img, int cls, double cx, double cy, double w, double h,
                          double angleDeg, Rand& r) {
    cv::Point2f cs[4];
    obbCorners(cx, cy, w, h, angleDeg, cs);
    std::vector<cv::Point> poly;
    for (int i = 0; i < 4; ++i)
        poly.emplace_back(static_cast<int>(std::lround(cs[i].x)),
                          static_cast<int>(std::lround(cs[i].y)));
    const double a = angleDeg * CV_PI / 180.0;
    const double c = std::cos(a), s = std::sin(a);
    auto L = [&](double lx, double ly) {
        return cv::Point(static_cast<int>(std::lround(cx + lx * c - ly * s)),
                         static_cast<int>(std::lround(cy + lx * s + ly * c)));
    };
    if (cls == 0) {
        // 长条
        cv::fillConvexPoly(img, poly, cv::Scalar(128, 138, 148), cv::LINE_AA);
        cv::polylines(img, poly, true, cv::Scalar(44, 48, 56), 2, cv::LINE_AA);
        cv::line(img, L(-w * 0.36, -h * 0.18), L(w * 0.34, -h * 0.18),
                 cv::Scalar(206, 212, 220), 3, cv::LINE_AA);
        cv::line(img, L(-w * 0.40, 0), L(w * 0.40, 0), cv::Scalar(90, 96, 106), 1, cv::LINE_AA);
        cv::rectangle(img, cv::Rect(L(-w * 0.44, -h * 0.28), L(-w * 0.36, h * 0.28)),
                      cv::Scalar(80, 86, 96), cv::FILLED);
    } else if (cls == 1) {
        // 板件
        cv::fillConvexPoly(img, poly, cv::Scalar(156, 164, 174), cv::LINE_AA);
        cv::polylines(img, poly, true, cv::Scalar(52, 56, 64), 2, cv::LINE_AA);
        for (double sx : {-0.28, 0.28}) {
            const cv::Point hp = L(w * sx, 0);
            cv::circle(img, hp, static_cast<int>(h * 0.15), cv::Scalar(40, 44, 52),
                       cv::FILLED, cv::LINE_AA);
            cv::circle(img, hp, static_cast<int>(h * 0.15), cv::Scalar(220, 224, 228), 1,
                       cv::LINE_AA);
        }
        cv::line(img, L(-w * 0.36, -h * 0.36), L(w * 0.34, -h * 0.36),
                 cv::Scalar(226, 230, 234), 2, cv::LINE_AA);
    } else if (cls == 2) {
        // 标签
        cv::fillConvexPoly(img, poly, cv::Scalar(218, 222, 220), cv::LINE_AA);
        cv::polylines(img, poly, true, cv::Scalar(52, 56, 64), 2, cv::LINE_AA);
        cv::line(img, L(-w * 0.36, -h * 0.24), L(w * 0.16, -h * 0.24), cv::Scalar(46, 50, 58),
                 4, cv::LINE_AA);
        cv::line(img, L(-w * 0.36, 0), L(w * 0.06, 0), cv::Scalar(76, 82, 92), 3, cv::LINE_AA);
        cv::line(img, L(-w * 0.36, h * 0.24), L(-w * 0.10, h * 0.24), cv::Scalar(76, 82, 92),
                 3, cv::LINE_AA);
        cv::rectangle(img, cv::Rect(L(w * 0.22, -h * 0.30), L(w * 0.40, h * 0.02)),
                      cv::Scalar(42, 46, 54), cv::FILLED);
    } else if (cls == 3) {
        // 连接器
        cv::fillConvexPoly(img, poly, cv::Scalar(52, 58, 68), cv::LINE_AA);
        cv::polylines(img, poly, true, cv::Scalar(20, 22, 28), 2, cv::LINE_AA);
        for (int k = -2; k <= 2; ++k) {
            const double ly = k * h * 0.16;
            cv::line(img, L(w * 0.22, ly), L(w * 0.46, ly), cv::Scalar(60, 190, 226), 4,
                     cv::LINE_AA);
        }
        cv::line(img, L(-w * 0.34, 0), L(w * 0.08, 0), cv::Scalar(96, 104, 116), 2, cv::LINE_AA);
    } else {
        // 包装盒
        cv::fillConvexPoly(img, poly, cv::Scalar(86, 116, 160), cv::LINE_AA);
        cv::polylines(img, poly, true, cv::Scalar(40, 52, 74), 2, cv::LINE_AA);
        cv::line(img, L(-w * 0.44, 0), L(w * 0.44, 0), cv::Scalar(168, 190, 214), 5,
                 cv::LINE_AA);
        cv::line(img, L(0, -h * 0.44), L(0, h * 0.44), cv::Scalar(168, 190, 214), 5,
                 cv::LINE_AA);
        cv::rectangle(img, cv::Rect(L(w * 0.16, h * 0.10), L(w * 0.40, h * 0.38)),
                      cv::Scalar(220, 224, 228), cv::FILLED);
    }
    cv::GaussianBlur(img, img, cv::Size(3, 3), 0.5);
}

struct ObbItem {
    int cls;
    double cx, cy, w, h, angle;
};

inline bool placeObb(Rand& r, int cls, double w, double h, std::vector<ObbItem>& placed,
                     ObbItem& out) {
    const double bound = std::hypot(w / 2.0, h / 2.0) + 6;
    for (int t = 0; t < 80; ++t) {
        const double cx = r.uni(bound, 640 - bound);
        const double cy = r.uni(bound, 480 - bound);
        double minD = 1e9;
        for (const auto& p : placed) {
            const double pb = std::hypot(p.w / 2.0, p.h / 2.0);
            minD = std::min(minD, std::hypot(cx - p.cx, cy - p.cy) - bound - pb);
        }
        if (!placed.empty() && minD < 12) continue;
        out = {cls, cx, cy, w, h, normAngleDeg(r.uni(-78, 78))};
        return true;
    }
    return false;
}

inline std::pair<double, double> obbSizeOf(int cls, Rand& r) {
    switch (cls) {
        case 0: return {r.uni(132, 156), r.uni(30, 40)};
        case 1: return {r.uni(104, 124), r.uni(68, 84)};
        case 2: return {r.uni(96, 112), r.uni(46, 58)};
        case 3: return {r.uni(82, 98), r.uni(38, 48)};
        default: return {r.uni(86, 102), r.uni(58, 72)};
    }
}

struct ObbRender {
    cv::Mat img;
    std::vector<ObbItem> items;
};

inline ObbRender renderObbDataset(int primaryCls, uint32_t seed) {
    Rand r(seed);
    ObbRender out;
    out.img = brushedMetal(r, 640, 480, 150);
    auto& items = out.items;
    const int n = r.ri(1, 3);
    for (int i = 0; i < n; ++i) {
        const auto [w, h] = obbSizeOf(primaryCls, r);
        ObbItem it;
        if (placeObb(r, primaryCls, w, h, items, it)) {
            drawObbObject(out.img, it.cls, it.cx, it.cy, it.w, it.h, it.angle, r);
            items.push_back(it);
        }
    }
    if (r.chance(0.25)) {
        int extra = r.ri(0, 4);
        if (extra == primaryCls) extra = (extra + 1) % 5;
        const auto [w, h] = obbSizeOf(extra, r);
        ObbItem it;
        if (placeObb(r, extra, w, h, items, it)) {
            drawObbObject(out.img, it.cls, it.cx, it.cy, it.w, it.h, it.angle, r);
            items.push_back(it);
        }
    }
    if (items.empty()) {
        const auto [w, h] = obbSizeOf(primaryCls, r);
        ObbItem it{primaryCls, 320, 240, w, h, 15.0};
        drawObbObject(out.img, it.cls, it.cx, it.cy, it.w, it.h, it.angle, r);
        items.push_back(it);
    }
    return out;
}

inline ObbRender renderObbScene(int clsIdx, uint32_t seed) {
    Rand r(seed);
    ObbRender out;
    out.img = brushedMetal(r, 640, 480, 150);
    auto& items = out.items;
    if (clsIdx < 0) {
        // 混检固定布局
        const std::vector<ObbItem> fixed = {
            {0, 160, 120, 148, 34, 28.0},
            {1, 452, 128, 118, 74, -22.0},
            {2, 178, 356, 104, 52, 16.0},
            {3, 462, 352, 92, 44, 42.0},
            {4, 322, 242, 96, 66, -34.0}};
        for (const auto& it : fixed) {
            drawObbObject(out.img, it.cls, it.cx, it.cy, it.w, it.h, it.angle, r);
            items.push_back(it);
        }
        return out;
    }
    const int n = (clsIdx == 3) ? 5 : (clsIdx == 0 ? 4 : 3);
    for (int i = 0; i < n; ++i) {
        auto [w, h] = obbSizeOf(clsIdx, r);
        ObbItem it;
        if (placeObb(r, clsIdx, w, h, items, it)) {
            drawObbObject(out.img, it.cls, it.cx, it.cy, it.w, it.h, it.angle, r);
            items.push_back(it);
        }
    }
    return out;
}

// 场景图：所有 task 统一返回 640x480（分类为 448x448）
struct SceneRender {
    cv::Mat img;
    json truth;
};

inline void drawGrayWorkpiece(cv::Mat& img, double cx, double cy, double angleDeg, int tone) {
    const double a = angleDeg * CV_PI / 180.0;
    const double c = std::cos(a), s = std::sin(a);
    auto L = [&](double lx, double ly) {
        return cv::Point(static_cast<int>(std::lround(cx + lx * c - ly * s)),
                         static_cast<int>(std::lround(cy + lx * s + ly * c)));
    };
    // 圆形凸台 + 双环
    cv::circle(img, L(0, 0), 40, cv::Scalar(clampU8(tone - 14), clampU8(tone - 6), clampU8(tone + 4)),
               cv::FILLED, cv::LINE_AA);
    cv::circle(img, L(0, 0), 40, cv::Scalar(38, 42, 50), 3, cv::LINE_AA);
    cv::circle(img, L(0, 0), 30, cv::Scalar(clampU8(tone + 14), clampU8(tone + 20), clampU8(tone + 26)),
               cv::FILLED, cv::LINE_AA);
    cv::circle(img, L(0, 0), 30, cv::Scalar(96, 102, 110), 1, cv::LINE_AA);
    // 十字刻线
    cv::line(img, L(-36, 0), L(36, 0), cv::Scalar(46, 50, 58), 3, cv::LINE_AA);
    cv::line(img, L(0, -26), L(0, 26), cv::Scalar(46, 50, 58), 3, cv::LINE_AA);
    // 3×3 点阵纹理
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            cv::circle(img, L(dx * 14, dy * 14), 3, cv::Scalar(66, 72, 82), cv::FILLED,
                       cv::LINE_AA);
        }
    }
    // 轮缘四个亮点
    for (double k : {-45.0, 45.0, 135.0, 225.0}) {
        const cv::Point2f d = dirDeg(angleDeg + k);
        cv::circle(img, cv::Point(static_cast<int>(std::lround(cx + d.x * 38)),
                                  static_cast<int>(std::lround(cy + d.y * 38))),
                   3, cv::Scalar(224, 228, 232), cv::FILLED, cv::LINE_AA);
    }
}

// 可变标签/反光区（局部坐标 lx0..lx1 × ly0..ly1）：模板为固定竖条纹，场景实例为随机斜条纹
inline void drawGrayLabelPatch(cv::Mat& img, double cx, double cy, double angleDeg,
                               bool templateStyle, int variantSeed,
                               double lx0, double ly0, double lx1, double ly1) {
    const double a = angleDeg * CV_PI / 180.0;
    const double c = std::cos(a), s = std::sin(a);
    auto P = [&](double lx, double ly) {
        return cv::Point(static_cast<int>(std::lround(cx + lx * c - ly * s)),
                         static_cast<int>(std::lround(cy + lx * s + ly * c)));
    };
    std::vector<cv::Point> quad = {P(lx0, ly0), P(lx1, ly0), P(lx1, ly1), P(lx0, ly1)};
    if (templateStyle) {
        cv::fillConvexPoly(img, quad, cv::Scalar(236, 236, 236), cv::LINE_AA);
        for (double x = lx0 + 3; x < lx1 - 1; x += 7.0)
            cv::line(img, P(x, ly0 + 2), P(x, ly1 - 2), cv::Scalar(45, 45, 45), 3, cv::LINE_AA);
    } else {
        cv::fillConvexPoly(img, quad, cv::Scalar(32, 36, 42), cv::LINE_AA);
        const double h = ly1 - ly0;
        const double step = 6.0 + variantSeed % 3;
        const int col = std::clamp(225 - (variantSeed % 4) * 28, 90, 235);
        for (double x = lx0 - h; x < lx1 + h; x += step) {
            double t0 = 0.0, t1 = 1.0;
            if (h > 1e-9) {
                t0 = std::max(0.0, (lx0 - x) / h);
                t1 = std::min(1.0, (lx1 - x) / h);
            }
            if (t1 <= t0) continue;
            const double ax = x + t0 * h, ay = ly0 + t0 * (ly1 - ly0);
            const double bx = x + t1 * h, by = ly0 + t1 * (ly1 - ly0);
            cv::line(img, P(ax, ay), P(bx, by), cv::Scalar(col, col, col), 2, cv::LINE_AA);
        }
    }
    cv::polylines(img, quad, true, cv::Scalar(24, 28, 34), 2, cv::LINE_AA);
}

inline SceneRender renderClassicScene(const std::string& key, uint32_t seed) {
    SceneRender out;
    if (key == "gray-match") {
        Rand r(seed);
        out.img = brushedMetal(r, 640, 480, 150);
        struct GW { double cx, cy, ang; int tone; };
        const std::vector<GW> fixed = {
            {150, 140, -28.0, 158}, {465, 135, 12.0, 172},
            {185, 352, 47.0, 150}, {455, 350, -65.0, 164}};
        json angles = json::array();
        int idx = 0;
        for (const auto& g : fixed) {
            drawGrayWorkpiece(out.img, g.cx, g.cy, g.ang, g.tone);
            angles.push_back(json::object({{"index", ++idx}, {"cx", g.cx}, {"cy", g.cy},
                                           {"angle", g.ang}}));
        }
        cv::GaussianBlur(out.img, out.img, cv::Size(3, 3), 0.5);
        out.truth = {{"count", 4}, {"classes", json::object({{"工件", 4}})}, {"angles", angles}};
    } else if (key == "gray-match-mask") {
        Rand r(seed);
        out.img = brushedMetal(r, 640, 480, 150);
        struct GW { double cx, cy, ang; int tone; int variant; };
        const std::vector<GW> fixed = {
            {190, 148, 24.0, 162, 11}, {455, 150, -37.0, 166, 12}, {320, 350, 58.0, 154, 13}};
        json angles = json::array();
        int idx = 0;
        for (const auto& g : fixed) {
            drawGrayWorkpiece(out.img, g.cx, g.cy, g.ang, g.tone);
            drawGrayLabelPatch(out.img, g.cx, g.cy, g.ang, false, g.variant, -8, -34, 48, 8);
            angles.push_back(json::object({{"index", ++idx}, {"cx", g.cx}, {"cy", g.cy},
                                           {"angle", g.ang}}));
        }
        cv::GaussianBlur(out.img, out.img, cv::Size(3, 3), 0.5);
        out.truth = {{"count", 3}, {"classes", json::object({{"工件", 3}})}, {"angles", angles}};
    }
    return out;
}

inline cv::Mat renderGrayMatchTemplate() {
    Rand r(seedOf("gray-match-tpl", 777u));
    cv::Mat img = brushedMetal(r, 120, 96, 150);
    drawGrayWorkpiece(img, 60, 48, 0.0, 158);
    cv::GaussianBlur(img, img, cv::Size(3, 3), 0.5);
    return img;
}

inline cv::Mat renderGrayMatchMaskTemplate() {
    Rand r(seedOf("gray-match-mask-tpl", 778u));
    cv::Mat img = brushedMetal(r, 120, 96, 150);
    drawGrayWorkpiece(img, 60, 48, 0.0, 158);
    drawGrayLabelPatch(img, 60, 48, 0.0, true, 0, -8, -34, 48, 8);
    cv::GaussianBlur(img, img, cv::Size(3, 3), 0.5);
    return img;
}

inline cv::Mat renderGrayMatchMaskMask() {
    // 白=有效参与匹配，黑=屏蔽（标签区外扩 3px 覆盖模糊过渡）
    cv::Mat m(96, 120, CV_8U, cv::Scalar(255));
    cv::rectangle(m, cv::Rect(52 - 3, 14 - 3, (108 - 52) + 7, (56 - 14) + 7),
                  cv::Scalar(0), cv::FILLED);
    return m;
}

// ---------------------------------------------------------------------------
inline SceneRender renderScene(const SceneSpec& sc) {
    SceneRender out;
    const uint32_t seed = seedOf(sc.key, 0x5eed1234u);
    const DatasetSpec* spec = specOfTask(sc.task);
    out.truth = {{"key", sc.key}, {"task", sc.task}, {"name", sc.name},
                 {"dataset", spec ? spec->name : ""}, {"classIndex", sc.classIdx}};
    if (sc.task == "detect") {
        DetSample s = renderDetectScene(sc.classIdx, seed);
        out.img = s.img;
        json counts = json::object();
        json boxes = json::array();
        for (size_t i = 0; i < s.boxes.size(); ++i) {
            const std::string& cn = spec->classes[s.classes[i]];
            counts[cn] = counts.value(cn, 0) + 1;
            json jb = {{"cls", cn},
                       {"cx", s.boxes[i].x + s.boxes[i].width / 2.0},
                       {"cy", s.boxes[i].y + s.boxes[i].height / 2.0},
                       {"w", s.boxes[i].width},
                       {"h", s.boxes[i].height}};
            if (i < s.angles.size() && std::isfinite(s.angles[i])) jb["angle"] = s.angles[i];
            boxes.push_back(jb);
        }
        out.truth["count"] = static_cast<int>(s.boxes.size());
        out.truth["classes"] = counts;
        out.truth["boxes"] = boxes;
    } else if (sc.task == "classify") {
        out.img = renderClassifyScene(sc.classIdx, seed);
        out.truth["expected"] = spec->classes[sc.classIdx];
        out.truth["className"] = spec->classes[sc.classIdx];
    } else if (sc.task == "segment") {
        SegOut s = renderSegScene(sc.classIdx, seed);
        out.img = s.img;
        json counts = json::object();
        for (int c : s.classes) {
            const std::string& cn = spec->classes[c];
            counts[cn] = counts.value(cn, 0) + 1;
        }
        out.truth["count"] = static_cast<int>(s.classes.size());
        out.truth["classes"] = counts;
    } else if (sc.task == "pose") {
        const double ang = scenePoseAngle(sc.classIdx);
        Rand pr(seed);
        PoseOut p = renderPose(sc.classIdx, pr, 640, 480, ang);
        out.img = p.img;
        out.truth["count"] = 1;
        out.truth["className"] = spec->classes[sc.classIdx];
        out.truth["angle"] = p.angle;
        out.truth["kpts"] = json::array({json::array({p.kpts[0].x, p.kpts[0].y}),
                                         json::array({p.kpts[1].x, p.kpts[1].y}),
                                         json::array({p.kpts[2].x, p.kpts[2].y})});
        out.truth["classes"] = json::object({{spec->classes[sc.classIdx], 1}});
    } else if (sc.task == "obb") {
        ObbRender ro = renderObbScene(sc.classIdx, seed);
        out.img = ro.img;
        json counts = json::object();
        json angles = json::array();
        for (const auto& it : ro.items) {
            const std::string& cn = spec->classes[it.cls];
            counts[cn] = counts.value(cn, 0) + 1;
            angles.push_back(json::object({{"cls", cn}, {"angle", it.angle},
                                           {"cx", it.cx}, {"cy", it.cy}}));
        }
        out.truth["count"] = static_cast<int>(ro.items.size());
        out.truth["classes"] = counts;
        out.truth["angles"] = angles;
    } else if (sc.task == "classic") {
        SceneRender cr = renderClassicScene(sc.key, seed);
        out.img = cr.img;
        out.truth = cr.truth;
        if (out.truth.is_null()) out.truth = json::object();
        out.truth["key"] = sc.key;
        out.truth["task"] = sc.task;
        out.truth["name"] = sc.name;
    }
    return out;
}

// DemoGen 单例
// ---------------------------------------------------------------------------
class DemoGen {
public:
    static DemoGen& instance() {
        static DemoGen g;
        return g;
    }

    void init(const std::string& dataRoot) {
        std::lock_guard<std::mutex> lk(mu_);
        dataRoot_ = dataRoot;
        scenesDir_ = (fs::u8path(dataRoot) / "demo" / "scenes").string();
        std::error_code ec;
        fs::create_directories(fs::u8path(scenesDir_), ec);
    }

    json catalog() {
        json datasets = json::array();
        json existing = ops::DatasetStore::instance().list();
        for (const auto& spec : datasetSpecs()) {
            json item = {{"key", spec.task}, {"task", spec.task}, {"name", spec.name},
                         {"classes", spec.classes}, {"count", spec.count},
                         {"kptNames", spec.kptNames}, {"modelName", spec.modelName},
                         {"desc", spec.desc}, {"exists", false}, {"complete", false},
                         {"imageCount", 0}, {"labeledCount", 0}};
            for (const auto& d : existing) {
                if (d.value("name", "") != spec.name) continue;
                item["exists"] = true;
                item["datasetId"] = d.value("id", "");
                const int ic = d.value("imageCount", 0), lc = d.value("labeledCount", 0);
                item["imageCount"] = ic;
                item["labeledCount"] = lc;
                item["complete"] = (ic == spec.count && lc == spec.count);
                break;
            }
            datasets.push_back(item);
        }
        json scenes = json::array();
        for (const auto& sc : sceneSpecs()) {
            const DatasetSpec* spec = specOfTask(sc.task);
            const std::string cf = (spec && sc.classIdx >= 0 && sc.classIdx < (int)spec->classes.size())
                                       ? spec->classes[sc.classIdx] : "";
            std::error_code ec;
            const bool generated = fs::exists(fs::u8path(scenesDir_ + "/" + sc.key + ".png"), ec);
            scenes.push_back({{"key", sc.key}, {"task", sc.task}, {"name", sc.name},
                              {"dataset", spec ? spec->name : ""}, {"classIndex", sc.classIdx},
                              {"classFilter", cf}, {"generated", generated}});
        }
        return {{"ok", true}, {"version", 1}, {"datasets", datasets}, {"scenes", scenes}};
    }

    bool startEnsure(const std::vector<std::string>& tasksIn, bool force, std::string& err) {
        std::vector<std::string> tasks;
        if (tasksIn.empty()) {
            tasks = allTasks();
        } else {
            for (const auto& t : tasksIn) {
                if (!specOfTask(t)) {
                    err = "未知训练类型: " + t;
                    return false;
                }
                if (std::find(tasks.begin(), tasks.end(), t) == tasks.end()) tasks.push_back(t);
            }
        }
        int total = 0;
        for (const auto& t : tasks) total += specOfTask(t)->count;
        {
            std::lock_guard<std::mutex> lk(stMu_);
            if (st_.running) {
                err = "示例数据正在生成中，请稍候";
                return false;
            }
            st_.running = true;
            st_.error.clear();
            st_.done = 0;
            st_.total = total;
            st_.percent = 0;
            st_.task = tasks.empty() ? "" : tasks.front();
            st_.stage = "准备生成示例数据…";
        }
        std::thread([this, tasks, force]() { runEnsure(tasks, force); }).detach();
        return true;
    }

    json progressJson() {
        std::lock_guard<std::mutex> lk(stMu_);
        return {{"running", st_.running}, {"stage", st_.stage}, {"task", st_.task},
                {"done", st_.done}, {"total", st_.total}, {"percent", st_.percent},
                {"error", st_.error}};
    }

    bool isRunning() {
        std::lock_guard<std::mutex> lk(stMu_);
        return st_.running;
    }

    // 生成（并缓存）场景 PNG
    bool scenePng(const std::string& key, bool refresh, std::string& bytes, json& truth,
                  std::string& err) {
        const SceneSpec* sc = sceneSpecOf(key);
        if (!sc) {
            err = "未知示例场景: " + key;
            return false;
        }
        std::string dir;
        {
            std::lock_guard<std::mutex> lk(mu_);
            dir = scenesDir_;
        }
        if (dir.empty()) {
            err = "示例生成器未初始化";
            return false;
        }
        SceneRender sr;
        try {
            sr = renderScene(*sc);
        } catch (const std::exception& e) {
            err = std::string("场景绘制失败: ") + e.what();
            return false;
        }
        if (sr.img.empty()) {
            err = "场景绘制失败";
            return false;
        }
        std::vector<uchar> buf;
        cv::imencode(".png", sr.img, buf);
        if (buf.empty()) {
            err = "场景编码失败";
            return false;
        }
        std::error_code ec;
        fs::create_directories(fs::u8path(dir), ec);
        const std::string path = dir + "/" + key + ".png";
        if (refresh || !fs::exists(fs::u8path(path), ec)) {
            std::ofstream ofs(fs::u8path(path), std::ios::binary);
            if (ofs) ofs.write(reinterpret_cast<const char*>(buf.data()),
                               static_cast<std::streamsize>(buf.size()));
        }
        bytes.assign(reinterpret_cast<const char*>(buf.data()), buf.size());
        truth = sr.truth;
        return true;
    }

    bool sceneTruth(const std::string& key, json& truth, std::string& err) {
        std::string bytes;
        return scenePng(key, false, bytes, truth, err);
    }

    // classic 场景的附属图（如 gray-match 的 0° 模板、gray-match-mask 的模板/掩膜）
    bool sceneTemplatePng(const std::string& key, const std::string& suffix,
                          std::string& bytes, std::string& err) {
        cv::Mat img;
        if (suffix == "template") {
            if (key == "gray-match") img = renderGrayMatchTemplate();
            else if (key == "gray-match-mask") img = renderGrayMatchMaskTemplate();
            else {
                err = "该场景没有模板图: " + key;
                return false;
            }
        } else if (suffix == "mask") {
            if (key == "gray-match-mask") img = renderGrayMatchMaskMask();
            else {
                err = "该场景没有掩膜图: " + key;
                return false;
            }
        } else {
            err = "不支持的场景附属图: " + suffix;
            return false;
        }
        if (img.empty()) {
            err = "模板绘制失败";
            return false;
        }
        std::vector<uchar> buf;
        cv::imencode(".png", img, buf);
        bytes.assign(reinterpret_cast<const char*>(buf.data()), buf.size());
        return true;
    }

private:
    DemoGen() = default;

    struct State {
        bool running = false;
        std::string stage, task, error;
        int done = 0, total = 0, percent = 0;
    };

    void setStage(const std::string& stage, const std::string& task = "") {
        std::lock_guard<std::mutex> lk(stMu_);
        st_.stage = stage;
        if (!task.empty()) st_.task = task;
    }

    void addDone(int n) {
        std::lock_guard<std::mutex> lk(stMu_);
        st_.done += n;
        st_.percent = st_.total > 0 ? std::min(99, st_.done * 100 / st_.total) : 0;
    }

    void fail(const std::string& err) {
        std::lock_guard<std::mutex> lk(stMu_);
        st_.error = err;
        st_.running = false;
        st_.stage = "生成失败";
    }

    void finishOk() {
        std::lock_guard<std::mutex> lk(stMu_);
        st_.running = false;
        st_.percent = 100;
        st_.stage = "生成完成";
        st_.task = "";
    }

    void runEnsure(std::vector<std::string> tasks, bool force) {
        for (const auto& task : tasks) {
            const DatasetSpec* spec = specOfTask(task);
            if (!spec) {
                fail("未知任务: " + task);
                return;
            }
            setStage("检查示例数据集 " + spec->name + "…", task);
            // 查询已存在的数据集
            std::string existingId;
            bool exists = false, complete = false;
            try {
                json list = ops::DatasetStore::instance().list();
                for (const auto& d : list) {
                    if (d.value("name", "") != spec->name) continue;
                    exists = true;
                    existingId = d.value("id", "");
                    complete = d.value("imageCount", 0) == spec->count &&
                               d.value("labeledCount", 0) == spec->count;
                    break;
                }
            } catch (const std::exception& e) {
                fail(std::string("读取数据集列表失败: ") + e.what());
                return;
            }
            if (exists && complete && !force) {
                addDone(spec->count);
                continue;
            }
            if (exists) {
                std::string rerr;
                if (!ops::DatasetStore::instance().remove(existingId, rerr)) {
                    fail("清理旧示例数据集失败: " + rerr);
                    return;
                }
            }
            // 创建并写入类别
            std::string id, err;
            std::string kptsCsv;
            for (size_t k = 0; k < spec->kptNames.size(); ++k) {
                if (k) kptsCsv += ",";
                kptsCsv += spec->kptNames[k];
            }
            if (!ops::DatasetStore::instance().create(spec->name, spec->task, kptsCsv, err, id)) {
                fail("创建数据集失败: " + err);
                return;
            }
            json clsJson = json::array();
            for (const auto& c : spec->classes) clsJson.push_back(c);
            if (!ops::DatasetStore::instance().setClasses(id, clsJson, err)) {
                fail("写入类别失败: " + err);
                return;
            }
            for (int i = 0; i < spec->count; ++i) {
                cv::Mat img;
                json body;
                try {
                    genSample(*spec, i, img, body);
                } catch (const std::exception& e) {
                    fail("生成样本异常: " + std::string(e.what()));
                    return;
                }
                if (img.empty()) {
                    fail("生成样本为空: " + spec->task + " #" + std::to_string(i));
                    return;
                }
                std::vector<uchar> jpg;
                cv::imencode(".jpg", img, jpg, {cv::IMWRITE_JPEG_QUALITY, 92});
                const std::string bytes(reinterpret_cast<const char*>(jpg.data()), jpg.size());
                char nameBuf[64];
                std::snprintf(nameBuf, sizeof(nameBuf), "demo_%s_%03d.jpg", spec->task.c_str(), i);
                json imgOut;
                if (!ops::DatasetStore::instance().addImage(id, nameBuf, bytes, err, imgOut)) {
                    fail("写入图片失败: " + err);
                    return;
                }
                if (!ops::DatasetStore::instance().setLabel(id, imgOut.value("id", ""), body, err)) {
                    fail("写入标注失败: " + err);
                    return;
                }
                addDone(1);
                if (i % 10 == 0) {
                    setStage("正在生成 " + spec->name + " (" + std::to_string(i + 1) + "/" +
                                 std::to_string(spec->count) + ")",
                             task);
                }
            }
        }
        finishOk();
    }

    void genSample(const DatasetSpec& spec, int i, cv::Mat& img, json& body) {
        const uint32_t seed = seedOf(spec.task, 1000u) + static_cast<uint32_t>(i) * 2654435761u;
        Rand r(seed);
        if (spec.task == "detect") {
            const int primary = i % 5;
            DetSample s = renderDetectDataset(primary, r);
            img = s.img;
            json boxes = json::array();
            for (size_t k = 0; k < s.boxes.size(); ++k) {
                boxes.push_back({{"cls", s.classes[k]}, {"x", s.boxes[k].x}, {"y", s.boxes[k].y},
                                 {"w", s.boxes[k].width}, {"h", s.boxes[k].height}});
            }
            body = {{"boxes", boxes}};
        } else if (spec.task == "classify") {
            const int cls = i / 50;
            img = renderClassify(cls, r, 448);
            body = {{"classId", cls}};
        } else if (spec.task == "segment") {
            const int primary = i / 30;
            SegOut s = renderSegDataset(primary, r);
            img = s.img;
            json polys = json::array();
            for (size_t k = 0; k < s.polys.size(); ++k) {
                json pts = json::array();
                for (const auto& p : s.polys[k]) pts.push_back(json::array({p.x, p.y}));
                polys.push_back({{"cls", s.classes[k]}, {"points", pts}});
            }
            body = {{"polygons", polys}};
        } else if (spec.task == "pose") {
            const int cls = i / 40;  // 200 张（40/类）
            PoseOut p = renderPose(cls, r, 640, 480, -1.0);
            img = p.img;
            json kpts = json::array();
            for (int k = 0; k < 3; ++k)
                kpts.push_back(json::array({p.kpts[k].x, p.kpts[k].y, 2}));
            json boxes = json::array();
            boxes.push_back({{"cls", cls}, {"x", p.box.x}, {"y", p.box.y},
                             {"w", p.box.width}, {"h", p.box.height}, {"kpts", kpts}});
            body = {{"boxes", boxes}};
        } else if (spec.task == "obb") {
            const int primary = i / 40;
            ObbRender ro = renderObbDataset(primary, seed);
            img = ro.img;
            json obbs = json::array();
            for (const auto& it : ro.items) {
                obbs.push_back({{"cls", it.cls}, {"cx", it.cx}, {"cy", it.cy}, {"w", it.w},
                                {"h", it.h}, {"angle", normAngleDeg(it.angle)}});
            }
            body = {{"obbs", obbs}};
        }
    }

    std::mutex mu_;
    std::string dataRoot_;
    std::string scenesDir_;
    std::mutex stMu_;
    State st_;
};

}  // namespace demo
