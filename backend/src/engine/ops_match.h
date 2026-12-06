#pragma once
#include "assets.h"
#include "calibration_store.h"
#include "param.h"

#include <opencv2/calib3d.hpp>       // undistortPoints（相机标定坐标校正）
#include <opencv2/core/ocl.hpp>      // 可选 OpenCL 顶层粗搜
#include <opencv2/geometry/2d.hpp>   // OpenCV 5: arcLength 等轮廓几何在 geometry 模块
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace ops {

// 训练好的轮廓模型落盘目录：data/models/contour/<key>.json。
// key 是训练参数与模板的稳定哈希，节点启动时按同一 key 自动加载，避免重复训练。
class ContourModelStore {
public:
    static ContourModelStore& instance() {
        static ContourModelStore s;
        return s;
    }

    void init(const std::string& dir) {
        std::lock_guard<std::mutex> lk(m_);
        dir_ = dir;
        std::error_code ec;
        fs::create_directories(fs::u8path(dir_), ec);
    }

    bool exists(const std::string& key) const {
        if (!validId(key)) return false;
        std::lock_guard<std::mutex> lk(m_);
        if (dir_.empty()) return false;
        std::error_code ec;
        return fs::exists(fs::u8path(pathOf(key)), ec);
    }

    bool save(const std::string& key, const json& model) const {
        if (!validId(key)) return false;
        std::lock_guard<std::mutex> lk(m_);
        if (dir_.empty()) return false;
        std::error_code ec;
        fs::create_directories(fs::u8path(dir_), ec);
        std::ofstream ofs(fs::u8path(pathOf(key)), std::ios::binary);
        if (!ofs) return false;
        ofs << model.dump(2);
        return static_cast<bool>(ofs);
    }

    json load(const std::string& key) const {
        if (!validId(key)) return nullptr;
        std::lock_guard<std::mutex> lk(m_);
        if (dir_.empty()) return nullptr;
        std::ifstream ifs(fs::u8path(pathOf(key)), std::ios::binary);
        if (!ifs) return nullptr;
        try {
            json j;
            ifs >> j;
            return j;
        } catch (...) {
            return nullptr;
        }
    }

    bool remove(const std::string& id) const {
        if (!validId(id)) return false;
        std::lock_guard<std::mutex> lk(m_);
        if (dir_.empty()) return false;
        std::error_code ec;
        return fs::remove(fs::u8path(pathOf(id)), ec);
    }

    bool rename(const std::string& id, const std::string& name) {
        json model = load(id);
        if (model.is_null() || !model.is_object()) return false;
        model["name"] = name;
        return save(id, model);
    }

    json list() const {
        std::lock_guard<std::mutex> lk(m_);
        json arr = json::array();
        if (dir_.empty()) return arr;
        std::error_code ec;
        for (const auto& e : fs::directory_iterator(fs::u8path(dir_), ec)) {
            if (ec) break;
            if (!e.is_regular_file() || e.path().extension() != ".json") continue;
            std::ifstream ifs(e.path(), std::ios::binary);
            if (!ifs) continue;
            try {
                json j;
                ifs >> j;
                if (!j.contains("id") || !j.contains("name")) continue;
                const auto hasB64 = [&](const char* k) {
                    return j.contains(k) && j[k].is_string() && !j[k].get<std::string>().empty();
                };
                arr.push_back({{"id", j.value("id", "")},
                               {"name", j.value("name", "")},
                               {"assetId", j.value("assetId", "")},
                               {"points", j.value("pointCount", 0)},
                               {"levels", j.value("levelCount", 0)},
                               {"maskId", j.value("maskId", "")},
                               {"maskApplied", j.value("maskApplied", false)},
                               {"hasThumb", hasB64("thumb")},
                               {"hasMaskThumb", hasB64("maskThumb")},
                               {"createdAt", j.value("createdAt", 0LL)}});
            } catch (...) {
            }
        }
        std::sort(arr.begin(), arr.end(), [](const json& a, const json& b) {
            return a.value("createdAt", 0LL) > b.value("createdAt", 0LL);
        });
        return arr;
    }

private:
    static bool validId(const std::string& id) {
        if (id.empty() || id.size() > 128) return false;
        for (unsigned char c : id) {
            if (!std::isalnum(c) && c != '-' && c != '_') return false;
        }
        return true;
    }

    std::string pathOf(const std::string& key) const { return dir_ + "/" + key + ".json"; }

    mutable std::mutex m_;
    std::string dir_;
};

inline std::string contourKeyHash(const std::string& s) {
    // FNV-1a 64：稳定、短，适合做模型文件名
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    std::ostringstream oss;
    oss << std::hex << h;
    return oss.str();
}

// ==================== 轮廓匹配（边缘点 + 梯度方向 + 金字塔） ====================
//
// 参考海康机器人 VisionMaster「轮廓匹配」的流程实现：
//   1. 建模板：ROI 图像 → Canny 边缘 → 按对比度/链长筛选 → 每个边缘点记录
//      (相对匹配点的位置, 梯度方向, 幅值) → 按速度/特征尺度建立模板金字塔。
//   2. 搜索：输入图建金字塔 → 顶层按 (x, y, θ, scaleX, scaleY, 横切角) 粗搜
//      → 用模板边缘点梯度方向与图像梯度方向的余弦相似度打分 → 候选逐层下传、
//      局部爬山、步长减半 → 底层亚像素 → 重叠率 NMS → 排序输出。
//
// 参数语义对齐 VM：最小匹配分数、最大匹配个数、角度范围、尺度范围/XY 尺度、
// 横切角度、速度尺度、特征尺度、对比度/边缘阈值、最小链长、匹配极性、
// 最大重叠率、排序类型、超时、亚像素。
class ContourMatchOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"contour_match", "轮廓匹配", "匹配",
                        {assetParam("asset", "参考模板", true),
                         mkFloat("angleMin", "起始角度", -180.0, 180.0, -45.0, 1.0, true),
                         mkFloat("angleMax", "结束角度", -180.0, 180.0, 45.0, 1.0, true),
                         mkFloat("angleStep", "角度步长", 0.2, 20.0, 1.0, 0.1),
                         mkEnum("matchMode", "匹配模式", {"precise", "fast"}, "precise"),
                         mkEnum("scaleMode", "尺度模式", {"uniform", "xy"}, "uniform"),
                         mkFloat("scaleMin", "最小尺度", 0.1, 10.0, 1.0, 0.01, true),
                         mkFloat("scaleMax", "最大尺度", 0.1, 10.0, 1.0, 0.01, true),
                         mkInt("scaleSteps", "尺度档数", 1, 64, 1),
                         mkFloat("scaleXMin", "最小 X 尺度", 0.1, 10.0, 1.0, 0.01),
                         mkFloat("scaleXMax", "最大 X 尺度", 0.1, 10.0, 1.0, 0.01),
                         mkInt("scaleXSteps", "X 尺度档数", 1, 32, 1),
                         mkFloat("scaleYMin", "最小 Y 尺度", 0.1, 10.0, 1.0, 0.01),
                         mkFloat("scaleYMax", "最大 Y 尺度", 0.1, 10.0, 1.0, 0.01),
                         mkInt("scaleYSteps", "Y 尺度档数", 1, 32, 1),
                         mkFloat("skewMin", "最小横切角", -45.0, 45.0, 0.0, 0.5),
                         mkFloat("skewMax", "最大横切角", -45.0, 45.0, 0.0, 0.5),
                         mkFloat("skewStep", "横切角步长", 0.5, 15.0, 1.0, 0.5),
                         mkFloat("minScore", "最小匹配分数", 0.1, 1.0, 0.5, 0.01, true),
                         mkFloat("minCoverage", "最小覆盖率（二次校验）", 0.0, 1.0, 0.0, 0.01),
                         mkFloat("extendThreshold", "延拓阈值 %（边缘截断）", 0.0, 100.0, 0.0, 1.0),
                         mkFloat("mmPerPixel", "像素尺寸 mm/px", 0.0, 1000.0, 0.0, 0.01),
                         mkInt("maxCount", "最大匹配个数", 1, 1000, 1, "int", "slider", true),
                         mkInt("expectedCount", "期望个数（0=不判定）", 0, 1000, 0),
                         mkInt("overlap", "最大重叠率", 0, 100, 80),
                         mkInt("contrast", "边缘对比度", 1, 255, 30),
                         mkEnum("thresholdMode", "阈值类型", {"manual", "auto", "template"}, "manual"),
                         mkInt("minChain", "最小链长", 0, 200, 0),
                         mkEnum("chainMode", "链长模式", {"min", "ratio"}, "min"),
                         mkEnum("polarity", "匹配极性", {"ignore", "consider"}, "ignore"),
                         mkBool("noise", "考虑噪点", false),
                         mkEnum("searchMode", "搜索模式", {"roi", "full"}, "roi"),
                         mkInt("speed", "速度尺度", 1, 20, 4),
                         mkInt("feature", "特征尺度", 1, 20, 1),
                         mkBool("autoScale", "自动尺度模式", false),
                         mkFloat("modelX", "匹配点 X %", 0.0, 100.0, 50.0, 1.0),
                         mkFloat("modelY", "匹配点 Y %", 0.0, 100.0, 50.0, 1.0),
                         assetParam("mask", "模板掩膜（可选）", false, "mask"),
                         assetParam("roiMask", "搜索区掩膜（可选）", false, "roiMask"),
                         hiddenStrParam("roiShapes", "搜索区图形"),
                         mkStr("model", "训练模型", "", false),
                         mkBool("calib", "使用相机标定", false),
                         mkInt("roiX", "搜索区 X %", 0, 99, 0),
                         mkInt("roiY", "搜索区 Y %", 0, 99, 0),
                         mkInt("roiW", "搜索区宽 %", 1, 100, 100),
                         mkInt("roiH", "搜索区高 %", 1, 100, 100),
                         mkEnum("sort", "排序", {"score", "angle", "x", "y", "xy"}, "score"),
                         mkInt("timeout", "超时 ms", 0, 10000, 0),
                         mkInt("modelRev", "模型版本", 0, 2000000000, 0, "int", "number"),
                         mkBool("subpixel", "亚像素", true),
                         mkInt("lineWidth", "轮廓线宽", 0, 30, 0, "int", "number"),
                         mkInt("pointsWidth", "匹配点线宽", 1, 30, 2, "int", "number"),
                         mkBool("drawPoints", "轮廓使能（绘制匹配轮廓）", false),
                         mkBool("drawCenter", "绘制中心点", true),
                         mkBool("drawAngle", "绘制角度", true),
                         mkBool("drawIndex", "绘制序号", true),
                         mkBool("draw", "绘制", true)}};
        return i;
    }

    void setParams(const json& p) override {
        assetId_ = pStr(p, "asset", "");
        maskId_ = pStr(p, "mask", "");
        roiMaskId_ = pStr(p, "roiMask", "");
        modelId_ = pStr(p, "model", "");
        matchMode_ = pStr(p, "matchMode", "precise");
        calib_ = pBool(p, "calib", false);
        angleMin_ = pNum(p, "angleMin", -45.0, -180.0, 180.0);
        angleMax_ = pNum(p, "angleMax", 45.0, -180.0, 180.0);
        angleStep_ = pNum(p, "angleStep", 1.0, 0.2, 20.0);
        scaleMode_ = pStr(p, "scaleMode", "uniform");
        scaleMin_ = pNum(p, "scaleMin", 1.0, 0.1, 10.0);
        scaleMax_ = pNum(p, "scaleMax", 1.0, 0.1, 10.0);
        scaleSteps_ = pInt(p, "scaleSteps", 1, 1, 64);
        scaleXMin_ = pNum(p, "scaleXMin", 1.0, 0.1, 10.0);
        scaleXMax_ = pNum(p, "scaleXMax", 1.0, 0.1, 10.0);
        scaleXSteps_ = pInt(p, "scaleXSteps", 1, 1, 32);
        scaleYMin_ = pNum(p, "scaleYMin", 1.0, 0.1, 10.0);
        scaleYMax_ = pNum(p, "scaleYMax", 1.0, 0.1, 10.0);
        scaleYSteps_ = pInt(p, "scaleYSteps", 1, 1, 32);
        skewMin_ = pNum(p, "skewMin", 0.0, -45.0, 45.0);
        skewMax_ = pNum(p, "skewMax", 0.0, -45.0, 45.0);
        skewStep_ = pNum(p, "skewStep", 1.0, 0.5, 15.0);
        minScore_ = pNum(p, "minScore", 0.5, 0.1, 1.0);
        minCoverage_ = pNum(p, "minCoverage", 0.0, 0.0, 1.0);
        extendThreshold_ = pNum(p, "extendThreshold", 0.0, 0.0, 100.0);
        mmPerPixel_ = pNum(p, "mmPerPixel", 0.0, 0.0, 1000.0);
        maxCount_ = pInt(p, "maxCount", 1, 1, 1000);
        expectedCount_ = pInt(p, "expectedCount", 0, 0, 1000);
        overlap_ = pInt(p, "overlap", 80, 0, 100);
        contrast_ = pInt(p, "contrast", 30, 1, 255);
        thresholdMode_ = pStr(p, "thresholdMode", "manual");
        minChain_ = pInt(p, "minChain", 0, 0, 200);
        chainMode_ = pStr(p, "chainMode", "min");
        polarity_ = pStr(p, "polarity", "ignore");
        noise_ = pBool(p, "noise", false);
        searchMode_ = pStr(p, "searchMode", "roi");
        speed_ = pInt(p, "speed", 4, 1, 20);
        feature_ = pInt(p, "feature", 1, 1, 20);
        autoScale_ = pBool(p, "autoScale", false);
        modelX_ = pNum(p, "modelX", 50.0, 0.0, 100.0);
        modelY_ = pNum(p, "modelY", 50.0, 0.0, 100.0);
        roiX_ = pInt(p, "roiX", 0, 0, 99);
        roiY_ = pInt(p, "roiY", 0, 0, 99);
        roiW_ = pInt(p, "roiW", 100, 1, 100);
        roiH_ = pInt(p, "roiH", 100, 1, 100);
        roiShapesRaw_ = pStr(p, "roiShapes", "");
        parseRoiShapes(roiShapesRaw_);
        runtimeRoiMaskKey_.clear();
        sort_ = pStr(p, "sort", "score");
        timeout_ = pInt(p, "timeout", 0, 0, 10000);
        modelRev_ = pInt(p, "modelRev", 0, 0, 2000000000);
        subpixel_ = pBool(p, "subpixel", true);
        lineWidth_ = pInt(p, "lineWidth", 0, 0, 30);
        pointsWidth_ = pInt(p, "pointsWidth", 2, 1, 30);
        drawPoints_ = pBool(p, "drawPoints", false);
        draw_ = pBool(p, "draw", true);
        drawCenter_ = pBool(p, "drawCenter", true);
        drawAngle_ = pBool(p, "drawAngle", true);
        drawIndex_ = pBool(p, "drawIndex", true);

        if (angleMin_ > angleMax_) std::swap(angleMin_, angleMax_);
        if (scaleMin_ > scaleMax_) std::swap(scaleMin_, scaleMax_);
        if (scaleXMin_ > scaleXMax_) std::swap(scaleXMin_, scaleXMax_);
        if (scaleYMin_ > scaleYMax_) std::swap(scaleYMin_, scaleYMax_);
        if (skewMin_ > skewMax_) std::swap(skewMin_, skewMax_);
        if (roiX_ + roiW_ > 100) roiW_ = 100 - roiX_;
        if (roiY_ + roiH_ > 100) roiH_ = 100 - roiY_;
        if (roiW_ < 1) roiW_ = 1;
        if (roiH_ < 1) roiH_ = 1;
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        cv::Mat tpl = AssetStore::instance().image(assetId_);
        const std::string key = tpl.empty() ? std::string() : modelKey(tpl);
        // modelRev 只影响节点缓存失效（训练保存后强制重新读盘），不参与持久化 key。
        // model 非空时优先加载指定的命名模型；否则按参数 hash 自动查找。
        const std::string cacheKey = modelId_.empty()
                                         ? key + "|rev" + std::to_string(modelRev_)
                                         : "model:" + modelId_ + "|rev" + std::to_string(modelRev_);
        const bool needReload = cacheKey != modelKey_ || model_.levels.empty();
        // 模型自包含：模板资产缺失时，只要选中的命名模型仍在，就能继续匹配。
        json fallbackModel = nullptr;
        if (tpl.empty() && needReload && !modelId_.empty())
            fallbackModel = ContourModelStore::instance().load(modelId_);
        if (tpl.empty() && needReload &&
            (fallbackModel.is_null() || !fallbackModel.contains("levels"))) {
            out = in;
            stats["error"] = assetId_.empty() ? "模板缺失且未选择命名模型"
                                              : "模板缺失: " + assetId_;
            return;
        }

        if (needReload) {
            bool loaded = false;
            if (!modelId_.empty()) {
                const json saved = fallbackModel.is_null()
                                       ? ContourModelStore::instance().load(modelId_)
                                       : fallbackModel;
                if (!saved.is_null() && modelFromJson(saved, model_)) {
                    loaded = true;
                    stats["modelLoaded"] = true;
                    if (!saved.value("thumb", std::string()).empty()) stats["modelSelfContained"] = true;
                } else {
                    stats["modelMissing"] = true;
                }
            } else {
                const std::string storeKey = contourKeyHash(key);
                if (ContourModelStore::instance().exists(storeKey)) {
                    const json saved = ContourModelStore::instance().load(storeKey);
                    if (!saved.is_null() && modelFromJson(saved, model_)) {
                        loaded = true;
                        stats["modelLoaded"] = true;
                    }
                }
            }
            if (!loaded) {
                if (tpl.empty()) {
                    out = in;
                    stats["error"] = "模型加载失败: " + modelId_;
                    return;
                }
                CmModel m;
                std::string err;
                if (!buildModel(tpl, cv::Mat(), m, err)) {
                    out = in;
                    stats["error"] = err;
                    return;
                }
                model_ = std::move(m);
            }
            modelKey_ = cacheKey;
        }

        const cv::Mat gray = asGray(in);

        // 图形搜索区/搜索区掩膜统一栅格化成全图掩膜（白色=允许匹配点位置）。
        // 缓存 key 含图形串、输入尺寸和掩膜资产，参数变化或换图时自动重建。
        const std::string roiKey = roiShapesRaw_ + "|" + std::to_string(in.cols) + "x" +
                                   std::to_string(in.rows) + "|" + roiMaskId_;
        if (roiKey != runtimeRoiMaskKey_) {
            runtimeRoiMask_.release();
            if (!roiShapes_.empty()) {
                runtimeRoiMask_ = buildRoiShapeMask(in.size());
            } else if (!roiMaskId_.empty()) {
                cv::Mat m = AssetStore::instance().image(roiMaskId_);
                if (!m.empty()) {
                    cv::Mat g = asGray(m);
                    cv::resize(g, runtimeRoiMask_, in.size(), 0, 0, cv::INTER_NEAREST);
                    cv::threshold(runtimeRoiMask_, runtimeRoiMask_, 127, 255,
                                  cv::THRESH_BINARY);
                }
            }
            runtimeRoiMaskKey_ = roiKey;
        }

        std::vector<RuntimeLevel> levels;
        std::string err;
        if (!buildImageLevels(gray, levels, err)) {
            out = in;
            stats["error"] = err;
            return;
        }

        using Clock = std::chrono::steady_clock;
        const Clock::time_point deadline =
            timeout_ > 0 ? Clock::now() + std::chrono::milliseconds(timeout_)
                         : Clock::time_point::max();
        bool timedOut = false;

        // 顶层粗搜
        const auto tSearch0 = Clock::now();
        std::vector<Candidate> cands;
        searchTop(levels, deadline, timedOut, cands);
        const auto tSearch1 = Clock::now();

        // 逐层下传 + 局部精修；topScore 记录即使没过阈值的最高分
        float topScore = cands.empty() ? 0.0f : cands.front().score;
        refine(levels, deadline, timedOut, topScore, cands);
        const auto tRefine1 = Clock::now();

        // 二次校验：覆盖率 + 边缘截断允许比例（延拓阈值）
        if (minCoverage_ > 0.0 || extendThreshold_ > 0.0) {
            std::vector<Candidate> verified;
            verified.reserve(cands.size());
            for (auto& c : cands) {
                int m = 0, t = 0, outside = 0;
                float cov = 0.0f, outRatio = 0.0f;
                matchStats(levels.front(), c, m, t, cov, outside, outRatio);
                if (outRatio * 100.0f <= static_cast<float>(extendThreshold_) &&
                    cov >= static_cast<float>(minCoverage_)) {
                    c.matched = m;
                    c.total = t;
                    c.coverage = cov;
                    c.outside = outside;
                    c.outsideRatio = outRatio;
                    verified.push_back(c);
                }
            }
            cands.swap(verified);
        }

        // 最终候选按分数排序（用于 NMS 选最高分）
        std::sort(cands.begin(), cands.end(),
                  [](const Candidate& a, const Candidate& b) { return a.score > b.score; });

        // 重叠率 NMS + 最大个数
        const CmLevel& bottom = *levels.front().model;
        const auto tNms0 = Clock::now();
        std::vector<Candidate> kept = nms(cands, bottom);
        const auto tNms1 = Clock::now();

        // 最终结果必须落在搜索区内：顶层粗搜只约束候选中心，
        // 逐层精修可能漂出 ROI，这里按匹配点再做一次硬校验。
        int rejectedOutsideRoi = 0;
        {
            std::vector<Candidate> inside;
            inside.reserve(kept.size());
            const float W = static_cast<float>(in.cols);
            const float H = static_cast<float>(in.rows);
            const float rx = roiX_ * 0.01f * W, ry = roiY_ * 0.01f * H;
            const float rw = roiW_ * 0.01f * W, rh = roiH_ * 0.01f * H;
            for (const auto& c : kept) {
                bool ok = true;
                const bool outOfImage = c.x < 0.0f || c.y < 0.0f ||
                                        c.x >= W || c.y >= H;
                // 延拓模式允许匹配点落在图像外；缺失比例已在二次校验中限制。
                if (outOfImage && extendThreshold_ > 0.0) {
                    inside.push_back(c);
                    continue;
                }
                if (!runtimeRoiMask_.empty()) {
                    const int x = cvRound(c.x), y = cvRound(c.y);
                    ok = x >= 0 && y >= 0 && x < runtimeRoiMask_.cols &&
                         y < runtimeRoiMask_.rows &&
                         runtimeRoiMask_.at<uchar>(y, x) != 0;
                } else if (searchMode_ != "full") {
                    ok = c.x >= rx && c.x <= rx + rw && c.y >= ry && c.y <= ry + rh;
                }
                if (ok) inside.push_back(c);
                else ++rejectedOutsideRoi;
            }
            kept.swap(inside);
        }

        // 输出前按指定字段排序
        if (sort_ == "angle") {
            std::sort(kept.begin(), kept.end(),
                      [](const Candidate& a, const Candidate& b) { return a.angle < b.angle; });
        } else if (sort_ == "x") {
            std::sort(kept.begin(), kept.end(),
                      [](const Candidate& a, const Candidate& b) { return a.x < b.x; });
        } else if (sort_ == "y") {
            std::sort(kept.begin(), kept.end(),
                      [](const Candidate& a, const Candidate& b) { return a.y < b.y; });
        } else if (sort_ == "xy") {
            // 先按行、再按列，适合多目标场景按空间顺序观察/编号。
            // 同一行目标的 y 有抖动，不能简单取整分桶；按相邻 y 间距聚类成行。
            const float rowGap = std::max(8.0f, model_.tplSize.height * 0.6f);
            std::sort(kept.begin(), kept.end(),
                      [](const Candidate& a, const Candidate& b) { return a.y < b.y; });
            size_t rowStart = 0;
            while (rowStart < kept.size()) {
                size_t rowEnd = rowStart + 1;
                while (rowEnd < kept.size() &&
                       kept[rowEnd].y - kept[rowEnd - 1].y <= rowGap)
                    ++rowEnd;
                std::sort(kept.begin() + rowStart, kept.begin() + rowEnd,
                          [](const Candidate& a, const Candidate& b) { return a.x < b.x; });
                rowStart = rowEnd;
            }
        } else {
            std::sort(kept.begin(), kept.end(),
                      [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
        }

        // 绘制：目标很多时只标编号，避免几十个“分数+角度+尺度”互相压字。
        cv::Mat canvas = asBGR(in);
        const bool dense = static_cast<int>(kept.size()) > 20;
        const bool showLabels = static_cast<int>(kept.size()) <= 160;
        const int lineTh = dense
            ? std::clamp(canvas.cols / 1000, 2, 5)
            : std::max(2, static_cast<int>(canvas.cols / 460.0));
        const double labelScale = dense
            ? std::clamp(canvas.cols / 2400.0, 0.5, 1.3)
            : std::clamp(canvas.cols / 900.0, 0.55, 1.8);
        const double angleLabelScale = std::clamp(canvas.cols / 1600.0, 0.42, 0.9);
        const int labelTh = std::max(1, static_cast<int>(labelScale * (dense ? 1.0 : 2.0)));
        const int centerR = dense ? std::max(3, lineTh + 1) : 3;

        const CalibrationSnapshot calib = calib_ ? CalibrationStore::instance().get()
                                                  : CalibrationSnapshot{};
        if (calib_ && !calib.ok()) stats["calibError"] = "尚未完成相机标定";
        if (calib_ && calib.ok()) stats["calibApplied"] = true;

        json items = json::array();
        int drawIndex = 0;
        for (const auto& c : kept) {
            ++drawIndex;
            int matched = 0, totalPts = 0, outside = 0;
            float coverage = 0.0f, outsideRatio = 0.0f;
            matchStats(levels.front(), c, matched, totalPts, coverage, outside, outsideRatio);
            const std::vector<cv::Point2f> poly = makePolygon(c, bottom, model_);
            if (draw_) {
                // 小目标用更细的框，避免绿色框把目标本体遮住
                const float tplPx = std::min(model_.tplSize.width * c.sx,
                                             model_.tplSize.height * c.sy);
                const bool tiny = tplPx < 36.0f;
                const bool small = tplPx < 160.0f;
                // 用户指定了轮廓线宽时直接采用；0 = 按目标大小自适应（小目标细线）
                const int lw = lineWidth_ > 0 ? lineWidth_
                                              : (tiny ? 1 : (small ? 2 : lineTh));
                const int cr = tiny ? 1 : centerR;
                std::vector<cv::Point> ipoly;
                ipoly.reserve(poly.size());
                for (const auto& p : poly) ipoly.emplace_back(cvRound(p.x), cvRound(p.y));
                cv::polylines(canvas, ipoly, true, accentColor(), lw, cv::LINE_AA);

                const cv::Point2f center = toOriginal(c, bottom);
                // 小目标不画红点；示例可通过 drawCenter=false 保留白色中心圆
                if (!tiny && drawCenter_)
                    cv::circle(canvas, center, cr, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);

                float minX = poly[0].x, minY = poly[0].y;
                for (const auto& p : poly) {
                    minX = std::min(minX, p.x);
                    minY = std::min(minY, p.y);
                }
                if (showLabels && !small) {
                    std::ostringstream oss;
                    if (dense) {
                        if (drawIndex_) oss << "#" << drawIndex;
                        if (drawAngle_) {
                            if (!oss.str().empty()) oss << "  ";
                            oss << fmtNum(c.angle, 1) << "deg";
                        }
                    } else {
                        if (drawIndex_) oss << "#" << drawIndex << "  ";
                        oss.setf(std::ios::fixed);
                        oss.precision(3);
                        oss << c.score;
                        if (drawAngle_) oss << "  " << fmtNum(c.angle, 1) << "deg";
                        oss << "  x" << fmtNum(c.sx, 2);
                        if (std::abs(c.sx - c.sy) > 1e-3f) oss << "/" << fmtNum(c.sy, 2);
                    }
                    if (!oss.str().empty()) {
                        drawTag(canvas, cv::Point(static_cast<int>(minX),
                                                  static_cast<int>(minY) - 8),
                                oss.str(), accentColor(), labelScale);
                    }
                } else if (showLabels && small && (drawIndex_ || drawAngle_)) {
                    // 小目标只标序号和相对模板的旋转角，避免完整标签压住目标本体
                    std::ostringstream oss;
                    if (drawIndex_) oss << "#" << drawIndex;
                    if (drawAngle_) {
                        if (!oss.str().empty()) oss << "  ";
                        oss << fmtNum(c.angle, 1) << "deg";
                    }
                    const double scale = tiny ? std::min(angleLabelScale, 0.45)
                                              : angleLabelScale;
                    drawTag(canvas, cv::Point(static_cast<int>(minX),
                                              static_cast<int>(minY) - 6),
                            oss.str(), accentColor(), scale);
                }
            }

            const cv::Point2f center = toOriginal(c, bottom);
            items.push_back({{"index", drawIndex},
                             {"score", c.score},
                             {"x", center.x}, {"y", center.y},
                             {"angle", c.angle},
                             {"scale", (c.sx + c.sy) * 0.5f},
                             {"scaleX", c.sx}, {"scaleY", c.sy},
                             {"skew", c.skew},
                             {"w", model_.tplSize.width * c.sx},
                             {"h", model_.tplSize.height * c.sy},
                             {"tplW", model_.tplSize.width},
                             {"tplH", model_.tplSize.height},
                             {"modelX", model_.modelX},
                             {"modelY", model_.modelY},
                             {"matched", matched},
                             {"total", totalPts},
                             {"outside", outside},
                             {"outsideRatio", outsideRatio},
                             {"truncated", outside > 0},
                             {"coverage", coverage}});
            double px = center.x, py = center.y;
            if (calib_ && calib.ok()) {
                cv::Mat K = calib.K.clone();
                if (calib.size.width > 0 && calib.size.height > 0) {
                    const double kx = in.cols / static_cast<double>(calib.size.width);
                    const double ky = in.rows / static_cast<double>(calib.size.height);
                    K.at<double>(0, 0) *= kx;
                    K.at<double>(1, 1) *= ky;
                    K.at<double>(0, 2) *= kx;
                    K.at<double>(1, 2) *= ky;
                }
                std::vector<cv::Point2f> src{{static_cast<float>(center.x),
                                              static_cast<float>(center.y)}};
                std::vector<cv::Point2f> dst;
                cv::undistortPoints(src, dst, K, calib.dist, cv::noArray(), K);
                if (!dst.empty()) {
                    px = dst[0].x;
                    py = dst[0].y;
                    auto& item = items.back();
                    item["xU"] = px;
                    item["yU"] = py;
                }
            }
            if (mmPerPixel_ > 0.0) {
                auto& item = items.back();
                item["mmPerPixel"] = mmPerPixel_;
                item["xMM"] = px * mmPerPixel_;
                item["yMM"] = py * mmPerPixel_;
                item["wMM"] = model_.tplSize.width * c.sx * mmPerPixel_;
                item["hMM"] = model_.tplSize.height * c.sy * mmPerPixel_;
            }
            if (drawPoints_) {
                std::vector<MatchedPoint> mp;
                collectMatchedPoints(levels.front(), c, mp);
                json pts = json::array();
                const int step = std::max(1, static_cast<int>(mp.size()) / 200);
                for (int i = 0; i < static_cast<int>(mp.size()); i += step)
                    pts.push_back({mp[i].p.x, mp[i].p.y});
                items.back()["points"] = std::move(pts);
                if (draw_) {
                    // 匹配点按模板轮廓顺序排列：同一轮廓内连成折线，显示出目标轮廓。
                    // 同一条轮廓上间距过大（抽稀或该段没匹配上）就断开，避免画跨目标的直线。
                    const float tplPx = std::min(model_.tplSize.width * c.sx,
                                                 model_.tplSize.height * c.sy);
                    const float breakDist = std::max(6.0f, tplPx * 0.06f);
                    const int pw = std::max(1, pointsWidth_);
                    bool grouped = true;
                    for (const auto& m : mp) {
                        if (m.cid < 0) { grouped = false; break; }
                    }
                    if (grouped) {
                        std::vector<cv::Point> poly;
                        int curCid = -2;
                        cv::Point2f prev;
                        auto flush = [&]() {
                            if (poly.size() >= 2)
                                cv::polylines(canvas, poly, false, accentColor(), pw,
                                              cv::LINE_AA);
                            poly.clear();
                        };
                        for (const auto& m : mp) {
                            bool newRun = poly.empty() || m.cid != curCid;
                            if (!newRun) {
                                const float dx = m.p.x - prev.x, dy = m.p.y - prev.y;
                                newRun = dx * dx + dy * dy > breakDist * breakDist;
                            }
                            if (newRun) {
                                flush();
                                curCid = m.cid;
                            }
                            poly.emplace_back(cvRound(m.p.x), cvRound(m.p.y));
                            prev = m.p;
                        }
                        flush();
                    } else {
                        // v1 旧模型没有轮廓编号，按离散小十字显示，避免按错误顺序连线
                        const int markStep =
                            std::max(1, (static_cast<int>(mp.size()) + 79) / 80);
                        for (int i = 0; i < static_cast<int>(mp.size()); i += markStep)
                            cv::drawMarker(canvas, mp[i].p, accentColor(),
                                           cv::MARKER_CROSS, 3, 1, cv::LINE_AA);
                    }
                }
            }
        }

        if (draw_ && kept.empty()) {
            const cv::Scalar red(64, 64, 235);
            cv::rectangle(canvas, cv::Rect(0, 0, canvas.cols - 1, canvas.rows - 1), red,
                          lineTh + 2);
            std::ostringstream oss;
            oss.setf(std::ios::fixed);
            oss.precision(2);
            oss << "NO MATCH  " << topScore << " < " << minScore_;
            int baseline = 0;
            const cv::Size ts = cv::getTextSize(oss.str(), cv::FONT_HERSHEY_SIMPLEX,
                                                labelScale, labelTh, &baseline);
            const cv::Rect band(10, 10, ts.width + 20, ts.height + 20);
            cv::Mat roi = canvas(cv::Rect(band.x, band.y,
                                          std::min(band.width, canvas.cols - band.x),
                                          std::min(band.height, canvas.rows - band.y)));
            roi.convertTo(roi, -1, 0.35, 0);
            cv::putText(canvas, oss.str(), cv::Point(band.x + 10, band.y + ts.height + 8),
                        cv::FONT_HERSHEY_SIMPLEX, labelScale, red, labelTh, cv::LINE_AA);
        }

        out = draw_ ? canvas : in;
        const int matchCount = static_cast<int>(kept.size());
        const bool judgeEnabled = expectedCount_ > 0;
        const bool ok = judgeEnabled ? matchCount >= expectedCount_ : matchCount > 0;
        stats["count"] = matchCount;
        stats["best"] = kept.empty() ? 0.0f : bestScore(kept);
        stats["topScore"] = topScore;
        stats["ok"] = ok;
        stats["judgeEnabled"] = judgeEnabled;
        stats["judgeValue"] = matchCount;
        stats["judgeField"] = "count";
        stats["judgeOp"] = "ge";
        stats["judgeLow"] = expectedCount_;
        stats["judgeReason"] = "count " + std::to_string(matchCount) +
                               (judgeEnabled ? " / 期望 ≥ " + std::to_string(expectedCount_)
                                             : "");
        stats["expectedCount"] = expectedCount_;
        stats["hit"] = judgeEnabled ? ok : !kept.empty();
        stats["extendThreshold"] = extendThreshold_;
        stats["rejectedOutsideRoi"] = rejectedOutsideRoi;
        stats["roiShapeCount"] = static_cast<int>(roiShapes_.size());
        stats["roiMaskApplied"] = !runtimeRoiMask_.empty();
        stats["timedOut"] = timedOut;
        stats["levels"] = static_cast<int>(levels.size());
        if (model_.threshold > 0) stats["templateThreshold"] = model_.threshold;
        auto msBetween = [](const auto& a, const auto& b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        stats["searchMs"] = msBetween(tSearch0, tSearch1);
        stats["refineMs"] = msBetween(tSearch1, tRefine1);
        stats["nmsMs"] = msBetween(tNms0, tNms1);
        stats["oclUsed"] = oclUsed_;
        int modelPts = 0;
        for (const auto& L : model_.levels) modelPts += static_cast<int>(L.pts.size());
        stats["modelPoints"] = modelPts;
        if (mmPerPixel_ > 0.0) stats["mmPerPixel"] = mmPerPixel_;
        if (minCoverage_ > 0.0) stats["minCoverage"] = minCoverage_;
        if (!kept.empty()) stats["items"] = items;
        if (!assetId_.empty()) {
            auto meta = AssetStore::instance().meta(assetId_);
            if (meta.is_object()) stats["template"] = meta.value("name", assetId_);
        }
    }

    // 训练接口：供 HTTP /api/contour/train 调用。save=true 时落盘，
    // 节点下次按同一 modelKey 自动加载，避免重复建模。
    bool train(const cv::Mat& tpl, const cv::Mat& extraMask, bool save, json& outModel,
               json& stats, std::string& err) {
        CmModel m;
        if (!buildModel(tpl, extraMask, m, err)) return false;

        const std::string key = modelKey(tpl);
        json model = modelToJson(m, key);
        // 模型自包含：内嵌模板缩略图与掩膜预览，模板资产删除后仍可在模型列表中预览
        model["thumb"] = pngBase64(tpl, 256);
        if (!extraMask.empty()) model["maskThumb"] = pngBase64(extraMask, 256);
        if (save) {
            const std::string storeKey = contourKeyHash(key);
            if (!ContourModelStore::instance().save(storeKey, model)) {
                err = "模型保存失败（检查 data/models/contour 目录权限）";
                return false;
            }
            stats["saved"] = true;
            stats["storeKey"] = storeKey;
        } else {
            stats["saved"] = false;
        }
        int total = 0;
        for (const auto& L : m.levels) total += static_cast<int>(L.pts.size());
        stats["key"] = key;
        stats["levels"] = static_cast<int>(m.levels.size());
        stats["points"] = total;
        stats["tplW"] = m.tplSize.width;
        stats["tplH"] = m.tplSize.height;
        stats["threshold"] = m.threshold;

        // 前端训练预览：最细层的特征点，转回模板原图像素坐标
        json preview = json::array();
        if (!m.levels.empty()) {
            const CmLevel& L = m.levels.front();
            const int step = std::max(1, static_cast<int>(L.pts.size()) / 2000);
            for (int i = 0; i < static_cast<int>(L.pts.size()); i += step) {
                preview.push_back({L.pts[i].x / L.scaleX + m.modelX,
                                   L.pts[i].y / L.scaleY + m.modelY});
            }
        }
        stats["preview"] = std::move(preview);

        outModel = std::move(model);
        return true;
    }

    // 位姿总线：匹配结果写入管线上下文，供位置修正等下游节点使用
    void applyCtx(const cv::Mat& in, cv::Mat& out, json& stats, json& ctx) override {
        apply(in, out, stats);
        if (stats.contains("items") && stats["items"].is_array() && !stats["items"].empty()) {
            ctx["poses"][nodeId] = stats["items"];
            ctx["lastPose"] = stats["items"][0];
            ctx["lastPoseNode"] = nodeId;
        }
    }

private:
    // ---------------- 数据结构 ----------------
    struct CmPoint {
        float x = 0.0f, y = 0.0f;   // 相对匹配点，单位：当前金字塔层像素
        float nx = 0.0f, ny = 0.0f; // 单位梯度方向（带正负极性）
        float w = 1.0f;             // 模板梯度幅值，抽稀时用于选强点
        int cid = -1;               // 所属 Canny 轮廓编号，用于把匹配点连成线
    };

    struct CmLevel {
        int factor = 1;             // 名义下采样倍数
        float scaleX = 1.0f, scaleY = 1.0f; // 实际缩放（模板尺寸取整后）
        cv::Size size;              // 当前层模板尺寸
        std::vector<CmPoint> pts;   // 完整特征点集
        std::vector<CmPoint> coarse;// 顶层粗搜用的稀疏子集
    };

    struct CmModel {
        cv::Size tplSize;           // 原模板尺寸
        float modelX = 0.0f, modelY = 0.0f; // 匹配点在原模板中的坐标
        int threshold = 0;          // 模板阈值模式训练时固定的梯度阈值
        std::vector<CmLevel> levels; // 按 factor 从小到大（细 → 粗）
    };

    struct RuntimeLevel {
        const CmLevel* model = nullptr;
        int factor = 1;
        float scaleX = 1.0f, scaleY = 1.0f;
        // CV_32FC2，已按 max(梯度幅值, 弱梯度门限) 归一化：
        // 模长 = min(1, mag/gate)，方向保留；评分时只需点乘，无需逐点开方/除法。
        // 交错存储让评分循环一次读取 x/y 两个分量，减少一半内存访问。
        cv::Mat field;
    };

    struct TopShape { float angle, sx, sy, skew; };

    struct Candidate {
        float x = 0.0f, y = 0.0f;   // 匹配点，单位：所在金字塔层像素
        float angle = 0.0f;         // 度
        float sx = 1.0f, sy = 1.0f; // 尺度
        float skew = 0.0f;          // 横切角，度
        float score = 0.0f;
        int matched = 0, total = 0; // 二次校验结果
        int outside = 0;            // 投影到图像外的模型点数
        float coverage = 0.0f;
        float outsideRatio = 0.0f;  // outside / total
    };

    struct PoseShape {
        std::vector<cv::Point2f> offs;    // 模板点相对匹配点，已做旋转/尺度/横切
        std::vector<cv::Point2f> normals; // 对应单位梯度方向（已做逆变换转置）
        cv::Rect2f bbox;                  // offs 的包围盒
    };

    struct MatchedPoint {
        cv::Point2f p;      // 原图像素坐标
        int cid = -1;       // 所属模板轮廓编号；-1 = 旧模型没有分组信息
    };

    // 搜索区图形：坐标全部归一化到 0~1，圆形半径相对图像短边。
    // 多个图形取并集，白色=允许匹配点落在该位置。
    struct RoiShape {
        enum Kind { Rect, Circle, Polygon } kind = Rect;
        cv::Rect2f rect;                 // 归一化矩形
        cv::Point2f center;              // 归一化圆心
        float radius = 0.0f;             // 相对短边
        std::vector<cv::Point2f> poly;   // 归一化多边形顶点
    };

    // ---------------- 搜索区图形 ----------------
    static float clamp01(float v) { return std::max(0.0f, std::min(1.0f, v)); }

    void parseRoiShapes(const std::string& raw) {
        roiShapes_.clear();
        if (raw.empty()) return;
        try {
            const json arr = json::parse(raw);
            if (!arr.is_array()) return;
            auto num = [](const json& o, const char* k, float def) {
                return o.contains(k) && o[k].is_number() ? o[k].get<float>() : def;
            };
            for (const auto& o : arr) {
                if (!o.is_object()) continue;
                const std::string t = o.value("type", "");
                RoiShape s;
                if (t == "rect") {
                    s.kind = RoiShape::Rect;
                    const float x = clamp01(num(o, "x", 0.0f));
                    const float y = clamp01(num(o, "y", 0.0f));
                    const float w = std::min(clamp01(num(o, "w", 0.0f)), 1.0f - x);
                    const float h = std::min(clamp01(num(o, "h", 0.0f)), 1.0f - y);
                    if (w <= 0.0f || h <= 0.0f) continue;
                    s.rect = cv::Rect2f(x, y, w, h);
                } else if (t == "circle") {
                    s.kind = RoiShape::Circle;
                    s.center = {clamp01(num(o, "cx", 0.0f)), clamp01(num(o, "cy", 0.0f))};
                    s.radius = clamp01(num(o, "r", 0.0f));
                    if (s.radius <= 0.0f) continue;
                } else if (t == "polygon") {
                    if (!o.contains("points") || !o["points"].is_array()) continue;
                    s.kind = RoiShape::Polygon;
                    for (const auto& p : o["points"]) {
                        if (!p.is_array() || p.size() < 2) continue;
                        s.poly.emplace_back(clamp01(p[0].get<float>()),
                                            clamp01(p[1].get<float>()));
                    }
                    if (s.poly.size() < 3) continue;
                } else {
                    continue;
                }
                roiShapes_.push_back(std::move(s));
            }
        } catch (...) {
            roiShapes_.clear();
        }
    }

    // 白色=允许匹配点落在该位置；全图尺寸，供顶层粗搜缩放和最终结果校验共用。
    cv::Mat buildRoiShapeMask(cv::Size sz) const {
        cv::Mat m(sz, CV_8U, cv::Scalar(0));
        if (sz.width <= 0 || sz.height <= 0) return m;
        const float W = static_cast<float>(sz.width);
        const float H = static_cast<float>(sz.height);
        const float S = std::min(W, H);
        for (const auto& s : roiShapes_) {
            if (s.kind == RoiShape::Rect) {
                cv::Rect r(cvRound(s.rect.x * W), cvRound(s.rect.y * H),
                           cvRound(s.rect.width * W), cvRound(s.rect.height * H));
                r &= cv::Rect(0, 0, sz.width, sz.height);
                if (r.area() > 0) cv::rectangle(m, r, cv::Scalar(255), cv::FILLED);
            } else if (s.kind == RoiShape::Circle) {
                const cv::Point c(cvRound(s.center.x * W), cvRound(s.center.y * H));
                const int r = std::max(1, cvRound(s.radius * S));
                cv::circle(m, c, r, cv::Scalar(255), cv::FILLED, cv::LINE_AA);
            } else if (s.kind == RoiShape::Polygon && s.poly.size() >= 3) {
                std::vector<cv::Point> pts;
                pts.reserve(s.poly.size());
                for (const auto& p : s.poly)
                    pts.emplace_back(cvRound(p.x * W), cvRound(p.y * H));
                cv::fillPoly(m, std::vector<std::vector<cv::Point>>{pts},
                             cv::Scalar(255), cv::LINE_AA);
            }
        }
        return m;
    }

    // ---------------- 模型构建 ----------------
    std::string modelKey(const cv::Mat& tpl) const {
        std::ostringstream oss;
        oss << assetId_ << '|' << maskId_ << '|' << contrast_ << '|' << thresholdMode_
            << '|' << minChain_ << '|' << chainMode_ << '|' << polarity_ << '|'
            << speed_ << '|' << feature_ << '|' << autoScale_ << '|' << modelX_ << '|' << modelY_
            << '|' << tpl.cols << 'x' << tpl.rows;
        return oss.str();
    }

    json modelToJson(const CmModel& m, const std::string& key) const {
        json j;
        j["version"] = 3;   // v3: 训练参数快照 + 模板掩膜元数据
        j["key"] = key;
        j["assetId"] = assetId_;
        j["maskId"] = maskId_;
        j["maskApplied"] = !maskId_.empty();
        j["tplW"] = m.tplSize.width;
        j["tplH"] = m.tplSize.height;
        j["modelX"] = m.modelX;
        j["modelY"] = m.modelY;
        j["threshold"] = m.threshold;
        j["training"] = {
            {"thresholdMode", thresholdMode_}, {"contrast", contrast_},
            {"threshold", m.threshold},
            {"chainMode", chainMode_}, {"minChain", minChain_},
            {"polarity", polarity_}, {"speed", speed_}, {"feature", feature_},
            {"autoScale", autoScale_},
            {"modelX", modelX_}, {"modelY", modelY_}
        };
        int totalPoints = 0;
        for (const auto& L : m.levels) totalPoints += static_cast<int>(L.pts.size());
        j["pointCount"] = totalPoints;
        j["levelCount"] = static_cast<int>(m.levels.size());
        json levels = json::array();
        for (const auto& L : m.levels) {
            json lj;
            lj["factor"] = L.factor;
            lj["scaleX"] = L.scaleX;
            lj["scaleY"] = L.scaleY;
            lj["w"] = L.size.width;
            lj["h"] = L.size.height;
            json pts = json::array();
            pts.get_ref<json::array_t&>().reserve(L.pts.size());
            for (const auto& p : L.pts) {
                pts.push_back(json::array({p.x, p.y, p.nx, p.ny, p.w, p.cid}));
            }
            lj["pts"] = std::move(pts);
            levels.push_back(std::move(lj));
        }
        j["levels"] = std::move(levels);
        return j;
    }

    bool modelFromJson(const json& j, CmModel& m) const {
        try {
            if (!j.is_object() || !j.contains("levels")) return false;
            m.tplSize = cv::Size(j.value("tplW", 0), j.value("tplH", 0));
            m.modelX = j.value("modelX", 0.0f);
            m.modelY = j.value("modelY", 0.0f);
            m.threshold = j.value("threshold", 0);
            m.levels.clear();
            for (const auto& lj : j["levels"]) {
                CmLevel L;
                L.factor = lj.value("factor", 1);
                L.scaleX = lj.value("scaleX", 1.0f);
                L.scaleY = lj.value("scaleY", 1.0f);
                L.size = cv::Size(lj.value("w", 0), lj.value("h", 0));
                if (!lj.contains("pts") || !lj["pts"].is_array()) continue;
                L.pts.reserve(lj["pts"].size());
                for (const auto& a : lj["pts"]) {
                    if (!a.is_array() || a.size() < 5) continue;
                    CmPoint p;
                    p.x = a[0].get<float>();
                    p.y = a[1].get<float>();
                    p.nx = a[2].get<float>();
                    p.ny = a[3].get<float>();
                    p.w = a[4].get<float>();
                    // v1 旧模型没有 cid：保持 -1，绘制时退回离散点标记
                    p.cid = a.size() >= 6 ? a[5].get<int>() : -1;
                    L.pts.push_back(p);
                }
                if (L.pts.size() < 8) continue;
                L.coarse = sparsify(L.pts, 32);
                m.levels.push_back(std::move(L));
            }
            if (m.levels.empty() || m.tplSize.width <= 0 || m.tplSize.height <= 0) return false;
            std::sort(m.levels.begin(), m.levels.end(),
                      [](const CmLevel& a, const CmLevel& b) { return a.factor < b.factor; });
            return true;
        } catch (...) {
            return false;
        }
    }

    bool buildModel(const cv::Mat& tpl, const cv::Mat& extraMask, CmModel& m,
                    std::string& err) const {
        const cv::Mat tplGray = asGray(tpl);
        m.tplSize = tplGray.size();
        m.modelX = static_cast<float>(modelX_ * 0.01 * std::max(0, tplGray.cols - 1));
        m.modelY = static_cast<float>(modelY_ * 0.01 * std::max(0, tplGray.rows - 1));

        // 可选模板掩膜：白色区域参与建模，黑色区域忽略
        cv::Mat maskFull;
        if (!maskId_.empty()) {
            cv::Mat mask = AssetStore::instance().image(maskId_);
            if (mask.empty()) {
                err = "模板掩膜缺失: " + maskId_;
                return false;
            }
            cv::Mat mg = asGray(mask);
            cv::resize(mg, maskFull, tplGray.size(), 0, 0, cv::INTER_NEAREST);
            cv::threshold(maskFull, maskFull, 127, 255, cv::THRESH_BINARY);
        }
        // 训练对话框画的排除矩形掩膜（白色=保留）
        if (!extraMask.empty()) {
            cv::Mat em = asGray(extraMask);
            cv::resize(em, em, tplGray.size(), 0, 0, cv::INTER_NEAREST);
            cv::threshold(em, em, 127, 255, cv::THRESH_BINARY);
            if (maskFull.empty()) maskFull = em;
            else cv::bitwise_and(maskFull, em, maskFull);
        }

        // 模板阈值：训练时在全分辨率模板上算一次 Otsu，所有金字塔层复用该值。
        // 与 auto 的区别是 auto 每层各算一次，粗层阈值会随重采样变化。
        m.threshold = std::clamp(contrast_, 2, 255);
        if (thresholdMode_ == "template") {
            cv::Mat gx0, gy0, mag, mag8, tmp;
            cv::Sobel(tplGray, gx0, CV_32F, 1, 0, 3);
            cv::Sobel(tplGray, gy0, CV_32F, 0, 1, 3);
            cv::magnitude(gx0, gy0, mag);
            cv::normalize(mag, mag8, 0, 255, cv::NORM_MINMAX, CV_8U);
            const double otsu = cv::threshold(mag8, tmp, 0, 255,
                                              cv::THRESH_BINARY | cv::THRESH_OTSU);
            m.threshold = std::clamp(static_cast<int>(std::lround(otsu)), 2, 255);
        }

        // 金字塔层因子：特征尺度 = 最细层，速度尺度 = 最粗层
        const int fMin = std::max(1, feature_);
        int fMax = std::max(fMin, speed_);
        if (autoScale_) {
            // 自动尺度：按模板短边决定最粗层，保证顶层仍有足够像素。
            const int minDim = std::min(tplGray.cols, tplGray.rows);
            fMax = std::clamp(minDim / 24, 1, 20);
            fMax = std::max(fMin, fMax);
        }
        std::vector<int> factors;
        for (int f = fMin; f <= fMax && factors.size() < 12; f = (f > 0 ? f * 2 : 1)) {
            factors.push_back(f);
            if (f > fMax / 2) break;
        }
        if (factors.empty() || factors.back() != fMax) factors.push_back(fMax);
        std::sort(factors.begin(), factors.end());
        factors.erase(std::unique(factors.begin(), factors.end()), factors.end());
        if (factors.size() > 5) {
            std::vector<int> keep;
            for (int i = 0; i < 5; ++i) {
                const size_t idx = static_cast<size_t>(
                    std::lround(i * (factors.size() - 1) / 4.0));
                keep.push_back(factors[idx]);
            }
            std::sort(keep.begin(), keep.end());
            keep.erase(std::unique(keep.begin(), keep.end()), keep.end());
            factors = keep;
        }

        for (int f : factors) {
            CmLevel L;
            L.factor = f;
            const int w = std::max(1, cvRound(tplGray.cols / static_cast<double>(f)));
            const int h = std::max(1, cvRound(tplGray.rows / static_cast<double>(f)));
            if (w < 12 || h < 12) continue; // 太小，方向/边缘都不可靠
            L.scaleX = static_cast<float>(w) / tplGray.cols;
            L.scaleY = static_cast<float>(h) / tplGray.rows;
            L.size = cv::Size(w, h);

            cv::Mat level;
            cv::resize(tplGray, level, cv::Size(w, h), 0, 0, cv::INTER_AREA);
            cv::Mat gx, gy;
            cv::Sobel(level, gx, CV_32F, 1, 0, 3);
            cv::Sobel(level, gy, CV_32F, 0, 1, 3);

            // 阈值类型：手动用 contrast；自动用当前层梯度幅值的 Otsu
            int cannyHi = std::clamp(contrast_, 2, 255);
            if (thresholdMode_ == "auto") {
                cv::Mat mag, mag8, tmp;
                cv::magnitude(gx, gy, mag);
                cv::normalize(mag, mag8, 0, 255, cv::NORM_MINMAX, CV_8U);
                const double otsu = cv::threshold(mag8, tmp, 0, 255,
                                                  cv::THRESH_BINARY | cv::THRESH_OTSU);
                cannyHi = std::clamp(static_cast<int>(std::lround(otsu)), 2, 255);
            } else if (thresholdMode_ == "template") {
                cannyHi = m.threshold;
            }
            const int cannyLo = std::max(1, std::min(cannyHi - 1, cannyHi / 2));
            cv::Mat edges;
            cv::Canny(level, edges, cannyLo, cannyHi, 3);

            cv::Mat levelMask;
            if (!maskFull.empty()) {
                cv::resize(maskFull, levelMask, cv::Size(w, h), 0, 0, cv::INTER_NEAREST);
            }

            // 始终用 findContours（而不是 findNonZero）建模型：这样特征点按轮廓顺序排列，
            // 绘制时可以按顺序连成连续线条；minChain=0 时不过滤轮廓，点集与 findNonZero 等价。
            std::vector<std::vector<cv::Point>> contours;
            const double chainMin =
                chainMode_ == "ratio"
                    ? (minChain_ > 0 ? minChain_ * 0.01 * std::max(w, h) : 0.0)
                    : minChain_ * 0.5 * (L.scaleX + L.scaleY);
            cv::findContours(edges, contours, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);

            const float cx = m.modelX * L.scaleX;
            const float cy = m.modelY * L.scaleY;
            std::vector<CmPoint> pts;
            pts.reserve(1024);

            for (int ci = 0; ci < static_cast<int>(contours.size()); ++ci) {
                const auto& c = contours[ci];
                if (chainMin > 0.0 && cv::arcLength(c, false) < chainMin) continue;
                for (const cv::Point& p : c) {
                    if (p.x < 1 || p.y < 1 || p.x >= w - 1 || p.y >= h - 1) continue;
                    if (!levelMask.empty() && levelMask.at<uchar>(p.y, p.x) == 0) continue;
                    const float vx = gx.at<float>(p.y, p.x);
                    const float vy = gy.at<float>(p.y, p.x);
                    const float mag = std::sqrt(vx * vx + vy * vy);
                    if (mag < 1e-3f) continue;
                    CmPoint cp;
                    cp.x = p.x - cx;
                    cp.y = p.y - cy;
                    cp.nx = vx / mag;
                    cp.ny = vy / mag;
                    cp.w = mag;
                    cp.cid = ci;
                    pts.push_back(cp);
                }
            }
            if (pts.size() < 8) continue;

            L.pts = sparsify(pts, 1600);
            L.coarse = sparsify(L.pts, 32);
            m.levels.push_back(std::move(L));
        }

        if (m.levels.empty()) {
            err = "模板中未提取到有效边缘点，请降低对比度阈值或检查模板";
            return false;
        }
        std::sort(m.levels.begin(), m.levels.end(),
                  [](const CmLevel& a, const CmLevel& b) { return a.factor < b.factor; });
        return true;
    }

    // 网格抽稀：每个网格保留一个点，保证空间分布，点数上限 maxN。
    static std::vector<CmPoint> sparsify(const std::vector<CmPoint>& pts, int maxN) {
        if (static_cast<int>(pts.size()) <= maxN || maxN <= 0) return pts;
        float minX = pts[0].x, maxX = pts[0].x, minY = pts[0].y, maxY = pts[0].y;
        for (const auto& p : pts) {
            minX = std::min(minX, p.x);
            maxX = std::max(maxX, p.x);
            minY = std::min(minY, p.y);
            maxY = std::max(maxY, p.y);
        }
        const float area = std::max(1.0f, (maxX - minX) * (maxY - minY));
        const float cell = std::sqrt(area / std::max(1, maxN));
        const int gw = std::max(1, static_cast<int>(std::ceil((maxX - minX) / cell)) + 1);
        const int gh = std::max(1, static_cast<int>(std::ceil((maxY - minY) / cell)) + 1);
        std::vector<int> best(static_cast<size_t>(gw) * gh, -1);
        for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
            const int gx = std::clamp(static_cast<int>((pts[i].x - minX) / cell), 0, gw - 1);
            const int gy = std::clamp(static_cast<int>((pts[i].y - minY) / cell), 0, gh - 1);
            const int idx = gy * gw + gx;
            if (best[idx] < 0 || pts[i].w > pts[best[idx]].w) best[idx] = i;
        }
        // 选出点集后按原始下标排序：调用方（buildModel）按轮廓顺序存放 pts，
        // 保持顺序后绘制匹配点才能沿轮廓连成连续线条。选中的集合与原逻辑一致。
        std::vector<int> picked;
        picked.reserve(maxN);
        for (int idx : best) {
            if (idx >= 0) picked.push_back(idx);
            if (static_cast<int>(picked.size()) >= maxN) break;
        }
        std::sort(picked.begin(), picked.end());
        std::vector<CmPoint> out;
        out.reserve(picked.size());
        for (int idx : picked) out.push_back(pts[idx]);
        return out;
    }

    bool buildImageLevels(const cv::Mat& gray, std::vector<RuntimeLevel>& levels,
                          std::string& err) const {
        for (const auto& ml : model_.levels) {
            RuntimeLevel rl;
            rl.model = &ml;
            rl.factor = ml.factor;
            rl.scaleX = ml.scaleX;
            rl.scaleY = ml.scaleY;
            const int w = cvRound(gray.cols * ml.scaleX);
            const int h = cvRound(gray.rows * ml.scaleY);
            if (w < ml.size.width || h < ml.size.height || w < 8 || h < 8) continue;
            cv::Mat level;
            cv::resize(gray, level, cv::Size(w, h), 0, 0, cv::INTER_AREA);
            cv::Mat gx, gy;
            cv::Sobel(level, gx, CV_32F, 1, 0, 3);
            cv::Sobel(level, gy, CV_32F, 0, 1, 3);

            // 预归一化梯度场：s = |g·n| / max(|g|, gate)
            // 这样评分内层循环只剩两次乘加，不再逐点开方、除法、门限判断。
            const float gate = gradientGate();
            rl.field.create(gx.size(), CV_32FC2);
            cv::parallel_for_(cv::Range(0, gx.rows), [&](const cv::Range& range) {
                for (int y = range.start; y < range.end; ++y) {
                    const float* sx = gx.ptr<float>(y);
                    const float* sy = gy.ptr<float>(y);
                    cv::Vec2f* out = rl.field.ptr<cv::Vec2f>(y);
                    for (int x = 0; x < gx.cols; ++x) {
                        const float vx = sx[x], vy = sy[x];
                        const float den = std::max(std::sqrt(vx * vx + vy * vy), gate);
                        out[x] = cv::Vec2f(vx / den, vy / den);
                    }
                }
            });
            levels.push_back(std::move(rl));
        }
        if (levels.empty()) {
            err = "输入图像小于模板或金字塔层不足";
            return false;
        }
        return true;
    }

    // ---------------- 几何 / 评分 ----------------
    PoseShape makeShape(const std::vector<CmPoint>& pts, float angle, float sx, float sy,
                        float skew) const {
        const float a = angle * static_cast<float>(CV_PI) / 180.0f;
        const float ca = std::cos(a), sa = std::sin(a);
        const float tk = std::tan(skew * static_cast<float>(CV_PI) / 180.0f);
        // A = R(θ) * Shear(k) * Scale(sx,sy)
        const float a00 = ca * sx;
        const float a01 = ca * tk * sy - sa * sy;
        const float a10 = sa * sx;
        const float a11 = sa * tk * sy + ca * sy;
        const float det = a00 * a11 - a01 * a10;
        PoseShape sh;
        sh.offs.resize(pts.size());
        sh.normals.resize(pts.size());
        if (std::abs(det) < 1e-8f) {
            sh.bbox = cv::Rect2f(0, 0, 0, 0);
            return sh;
        }
        // 法向量按 A 的逆转置变换
        const float i00 = a11 / det, i01 = -a10 / det;
        const float i10 = -a01 / det, i11 = a00 / det;
        float minX = std::numeric_limits<float>::max();
        float minY = std::numeric_limits<float>::max();
        float maxX = -std::numeric_limits<float>::max();
        float maxY = -std::numeric_limits<float>::max();
        for (size_t i = 0; i < pts.size(); ++i) {
            const CmPoint& p = pts[i];
            const float x = a00 * p.x + a01 * p.y;
            const float y = a10 * p.x + a11 * p.y;
            sh.offs[i] = cv::Point2f(x, y);
            float nx = i00 * p.nx + i01 * p.ny;
            float ny = i10 * p.nx + i11 * p.ny;
            const float nm = std::sqrt(nx * nx + ny * ny);
            if (nm > 1e-8f) {
                nx /= nm;
                ny /= nm;
            }
            sh.normals[i] = cv::Point2f(nx, ny);
            minX = std::min(minX, x);
            maxX = std::max(maxX, x);
            minY = std::min(minY, y);
            maxY = std::max(maxY, y);
        }
        sh.bbox = cv::Rect2f(minX, minY, maxX - minX, maxY - minY);
        return sh;
    }

    float gradientGate() const {
        float gate = std::max(1.0f, static_cast<float>(contrast_) * 3.0f);
        if (noise_) gate *= 0.55f;
        return gate;
    }

    static bool sampleGrad(const cv::Mat& field, float x, float y, float& ox, float& oy) {
        if (x < 0.0f || y < 0.0f) return false;
        const int x0 = static_cast<int>(std::floor(x));
        const int y0 = static_cast<int>(std::floor(y));
        if (x0 < 0 || y0 < 0 || x0 + 1 >= field.cols || y0 + 1 >= field.rows) return false;
        const float fx = x - x0, fy = y - y0;
        const float w00 = (1.0f - fx) * (1.0f - fy);
        const float w10 = fx * (1.0f - fy);
        const float w01 = (1.0f - fx) * fy;
        const float w11 = fx * fy;
        const cv::Vec2f* p = field.ptr<cv::Vec2f>(y0);
        const cv::Vec2f* p2 = field.ptr<cv::Vec2f>(y0 + 1);
        const cv::Vec2f a = p[x0] * w00 + p[x0 + 1] * w10;
        const cv::Vec2f b = p2[x0] * w01 + p2[x0 + 1] * w11;
        ox = a[0] + b[0];
        oy = a[1] + b[1];
        return true;
    }

    float scoreTranslated(const RuntimeLevel& rl, const PoseShape& sh, float cx, float cy,
                          float early, bool nearest = false) const {
        const int n = static_cast<int>(sh.offs.size());
        if (n <= 0) return 0.0f;
        const bool polarity = (polarity_ == "consider");
        const int cols = rl.field.cols, rows = rl.field.rows;
        // gx/gy 已在建图时归一化并包含弱梯度软门限，这里只剩方向点乘。
        float sum = 0.0f;
        int outside = 0;
        for (int i = 0; i < n; ++i) {
            const float x = cx + sh.offs[i].x;
            const float y = cy + sh.offs[i].y;
            float gx = 0.0f, gy = 0.0f;
            if (nearest) {
                const int xi = static_cast<int>(std::lround(x));
                const int yi = static_cast<int>(std::lround(y));
                if (xi < 0 || yi < 0 || xi >= cols || yi >= rows) {
                    ++outside;
                    continue;
                }
                const cv::Vec2f v = rl.field.ptr<cv::Vec2f>(yi)[xi];
                gx = v[0];
                gy = v[1];
            } else {
                if (x < 0.0f || y < 0.0f || x >= cols - 1 || y >= rows - 1) {
                    ++outside;
                    continue;
                }
                if (!sampleGrad(rl.field, x, y, gx, gy)) continue;
            }
            const float dot = gx * sh.normals[i].x + gy * sh.normals[i].y;
            const float s = polarity ? std::max(0.0f, dot) : std::abs(dot);
            sum += s;
            // 开启延拓后不能按“全部点”提前截断，否则截断目标会被过早筛掉。
            if (extendThreshold_ <= 0.0 && early > 0.0f &&
                sum + static_cast<float>(n - i - 1) < early * n) break;
        }
        float denom = static_cast<float>(n);
        if (extendThreshold_ > 0.0) {
            const float outRatio = static_cast<float>(outside) / static_cast<float>(n);
            if (outRatio > static_cast<float>(extendThreshold_) * 0.01f) return 0.0f;
            denom = static_cast<float>(std::max(1, n - outside));
        }
        return sum / denom;
    }

    // 诊断：最终位姿下有多少模板点真正落在“强梯度且方向一致”的图像边缘上
    void matchStats(const RuntimeLevel& rl, const Candidate& c, int& matched, int& total,
                    float& coverage, int& outside, float& outsideRatio) const {
        const std::vector<CmPoint>& pts = rl.model->pts;
        total = static_cast<int>(pts.size());
        matched = 0;
        outside = 0;
        coverage = 0.0f;
        outsideRatio = 0.0f;
        if (pts.empty()) return;
        const PoseShape sh = makeShape(pts, c.angle, c.sx, c.sy, c.skew);
        const bool polarity = (polarity_ == "consider");
        for (int i = 0; i < total; ++i) {
            const float x = c.x + sh.offs[i].x;
            const float y = c.y + sh.offs[i].y;
            if (x < 0.0f || y < 0.0f || x >= rl.field.cols - 1 || y >= rl.field.rows - 1) {
                ++outside;
                continue;
            }
            float gx = 0.0f, gy = 0.0f;
            if (!sampleGrad(rl.field, x, y, gx, gy)) continue;
            const float mag = std::sqrt(gx * gx + gy * gy);
            if (mag < 0.25f) continue;   // 对应原始梯度幅值 < gate*0.25
            const float dot = (gx * sh.normals[i].x + gy * sh.normals[i].y) / mag;
            const float s = polarity ? std::max(0.0f, dot) : std::abs(dot);
            if (s >= 0.5f) ++matched;
        }
        outsideRatio = total > 0 ? static_cast<float>(outside) / total : 0.0f;
        const int inside = std::max(1, total - outside);
        coverage = static_cast<float>(matched) / inside;
    }

    // 诊断：收集实际匹配上的模板点在原图上的坐标，供训练/调参时叠加显示。
    // 保持模板点原有顺序（同一 cid 内沿轮廓顺序），便于绘制时连成连续线条。
    void collectMatchedPoints(const RuntimeLevel& rl, const Candidate& c,
                              std::vector<MatchedPoint>& out) const {
        const std::vector<CmPoint>& pts = rl.model->pts;
        out.clear();
        if (pts.empty()) return;
        const PoseShape sh = makeShape(pts, c.angle, c.sx, c.sy, c.skew);
        const bool polarity = (polarity_ == "consider");
        for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
            const float x = c.x + sh.offs[i].x;
            const float y = c.y + sh.offs[i].y;
            if (x < 0.0f || y < 0.0f || x >= rl.field.cols - 1 || y >= rl.field.rows - 1) continue;
            float gx = 0.0f, gy = 0.0f;
            if (!sampleGrad(rl.field, x, y, gx, gy)) continue;
            const float mag = std::sqrt(gx * gx + gy * gy);
            if (mag < 0.25f) continue;
            const float dot = (gx * sh.normals[i].x + gy * sh.normals[i].y) / mag;
            const float s = polarity ? std::max(0.0f, dot) : std::abs(dot);
            if (s >= 0.5f) {
                out.push_back({cv::Point2f(x / rl.scaleX, y / rl.scaleY), pts[i].cid});
            }
        }
    }

    // ---------------- 搜索 ----------------
    static std::vector<float> makeRange(float lo, float hi, int steps, float minStep) {
        std::vector<float> out;
        if (hi < lo) std::swap(lo, hi);
        if (steps <= 1 || hi - lo <= minStep * 0.5f) {
            out.push_back((lo + hi) * 0.5f);
            return out;
        }
        out.reserve(static_cast<size_t>(steps));
        for (int i = 0; i < steps; ++i)
            out.push_back(lo + (hi - lo) * i / static_cast<float>(steps - 1));
        return out;
    }

    // OpenCL 顶层粗搜：每个工作项计算一个“形状 × 位置”的梯度方向得分。
    // 得分前 32 个点足够产生候选，精修仍在 CPU 上做。失败/太小/带掩膜时回退 CPU。
    bool searchTopOcl(const RuntimeLevel& top, const std::vector<CmPoint>& pts,
                      const std::vector<TopShape>& shapes, int step,
                      int rx, int ry, int rw, int rh, float candThresh,
                      std::vector<Candidate>& cands) const {
        if (!cv::ocl::haveOpenCL() || !cv::ocl::useOpenCL()) return false;
        if (timeout_ > 0) return false;   // GPU 路径无法中途取消
        const int S = static_cast<int>(shapes.size());
        const int P = static_cast<int>(pts.size());
        if (S <= 0 || P <= 0) return false;
        const int xCount = (rw + step - 1) / step;
        const int yCount = (rh + step - 1) / step;
        if (xCount <= 0 || yCount <= 0) return false;
        const size_t posCount = static_cast<size_t>(xCount) * yCount;
        const size_t total = static_cast<size_t>(S) * posCount;
        // 计算量太小时，上传/编译开销不划算
        if (total < 5000000ull) return false;
        if (total > 2000000000ull) return false;   // 工作项坐标用 int 传参

        static std::mutex progMutex;
        static cv::ocl::Program program;
        static bool programFailed = false;
        static const char* kSrc = R"CLC(
__kernel void contour_score(
    __global const float2* field,
    __global const float2* offs,
    __global const float2* normals,
    __global const float4* shapes,
    __global float* out,
    __global int* counter,
    int iw, int ih, int nPts, int shapeCount, int posCount, int xCount,
    int rx, int ry, int step, float thr, int polarity, int maxOut)
{
    size_t gid = get_global_id(0);
    int shape = (int)(gid / (size_t)posCount);
    if (shape >= shapeCount) return;
    int pos = (int)(gid - (size_t)shape * (size_t)posCount);
    int ix = pos % xCount;
    int iy = pos / xCount;
    float cx = (float)(rx + ix * step);
    float cy = (float)(ry + iy * step);
    float4 sp = shapes[shape];
    int base = shape * nPts;
    float sum = 0.0f;
    for (int i = 0; i < nPts; ++i) {
        float2 o = offs[base + i];
        int xi = (int)round(cx + o.x);
        int yi = (int)round(cy + o.y);
        if (xi < 0 || yi < 0 || xi >= iw || yi >= ih) continue;
        float2 g = field[yi * iw + xi];
        float2 n = normals[base + i];
        float d = g.x * n.x + g.y * n.y;
        sum += polarity ? fmax(0.0f, d) : fabs(d);
    }
    float score = sum / (float)nPts;
    if (score >= thr) {
        int idx = atomic_inc(counter);
        if (idx < maxOut) {
            int o = idx * 8;
            out[o] = cx;
            out[o + 1] = cy;
            out[o + 2] = sp.x;
            out[o + 3] = sp.y;
            out[o + 4] = sp.z;
            out[o + 5] = sp.w;
            out[o + 6] = score;
            out[o + 7] = 0.0f;
        }
    }
}
)CLC";
        {
            std::lock_guard<std::mutex> lk(progMutex);
            if (programFailed) return false;
            if (program.empty()) {
                std::string err;
                cv::ocl::ProgramSource src("vision_node", "contour_score", kSrc, "v1");
                program = cv::ocl::Program(src, "", err);
                if (!err.empty() || program.empty()) {
                    programFailed = true;
                    if (std::getenv("CM_OCL_DEBUG"))
                        std::fprintf(stderr, "[ocl] build failed: %s\n", err.c_str());
                    return false;
                }
            }
        }
        cv::ocl::Kernel kernel("contour_score", program);
        if (kernel.empty()) return false;

        cv::Mat offsMat(S * P, 1, CV_32FC2), normMat(S * P, 1, CV_32FC2);
        cv::Mat shapeMat(S, 1, CV_32FC4);
        for (int s = 0; s < S; ++s) {
            const TopShape& sp = shapes[s];
            const PoseShape sh = makeShape(pts, sp.angle, sp.sx, sp.sy, sp.skew);
            for (int i = 0; i < P; ++i) {
                offsMat.at<cv::Vec2f>(s * P + i) = cv::Vec2f(sh.offs[i].x, sh.offs[i].y);
                normMat.at<cv::Vec2f>(s * P + i) = cv::Vec2f(sh.normals[i].x, sh.normals[i].y);
            }
            shapeMat.at<cv::Vec4f>(s) = cv::Vec4f(sp.angle, sp.sx, sp.sy, sp.skew);
        }

        const int maxOut = 500000;
        cv::Mat outHost = cv::Mat::zeros(maxOut, 8, CV_32F);
        cv::Mat countHost = cv::Mat::zeros(1, 1, CV_32S);
        cv::UMat ufield, uoffs, unorm, ushape, uout, ucount;
        top.field.copyTo(ufield);
        offsMat.copyTo(uoffs);
        normMat.copyTo(unorm);
        shapeMat.copyTo(ushape);
        outHost.copyTo(uout);
        countHost.copyTo(ucount);

        const int iw = top.field.cols, ih = top.field.rows;
        const bool polarity = (polarity_ == "consider");
        size_t gsz[1] = {total};
        bool ran = kernel.args(
            cv::ocl::KernelArg::PtrReadOnly(ufield),
            cv::ocl::KernelArg::PtrReadOnly(uoffs),
            cv::ocl::KernelArg::PtrReadOnly(unorm),
            cv::ocl::KernelArg::PtrReadOnly(ushape),
            cv::ocl::KernelArg::PtrReadWrite(uout),
            cv::ocl::KernelArg::PtrReadWrite(ucount),
            iw, ih, P, S, static_cast<int>(posCount), xCount,
            rx, ry, step, candThresh, polarity ? 1 : 0, maxOut).run(1, gsz, nullptr, true);
        if (!ran) {
            if (std::getenv("CM_OCL_DEBUG")) std::fprintf(stderr, "[ocl] kernel run failed\n");
            return false;
        }
        ucount.copyTo(countHost);
        const int rawCount = countHost.at<int>(0);
        if (rawCount > maxOut) {
            // 候选缓冲溢出时结果不完整，回退 CPU 路径保证正确性
            if (std::getenv("CM_OCL_DEBUG"))
                std::fprintf(stderr, "[ocl] candidate overflow %d > %d\n", rawCount, maxOut);
            return false;
        }
        const int count = std::max(0, rawCount);
        if (count > 0) {
            cv::Mat outPart;
            uout.rowRange(0, count).copyTo(outPart);
            cands.reserve(cands.size() + static_cast<size_t>(count));
            for (int i = 0; i < count; ++i) {
                const float* p = outPart.ptr<float>(i);
                cands.push_back({p[0], p[1], p[2], p[3], p[4], p[5], p[6]});
            }
        }
        return true;
    }

    void searchTop(const std::vector<RuntimeLevel>& levels, std::chrono::steady_clock::time_point deadline,
                   bool& timedOut, std::vector<Candidate>& cands) const {
        using Clock = std::chrono::steady_clock;
        const RuntimeLevel& top = levels.back();
        const CmLevel& ml = *top.model;
        const std::vector<CmPoint>& pts = ml.coarse;

        // 顶层角度可以粗一点，避免全量角度 × 全图位置的开销；下层再精修。
        // 低阈值走快速路径（15°/4px）；minScore>0.4 时切到严格路径（5°/2px），
        // 否则高阈值会把正确姿态在粗搜阶段就滤掉，出现“目标明明在却识别不到”。
        const float span = static_cast<float>(angleMax_ - angleMin_);
        float topAngleStep = std::max(static_cast<float>(angleStep_), 3.0f);
        const bool strictScore = minScore_ > 0.4f;
        if (span > 300.0f) topAngleStep = std::max(topAngleStep, strictScore ? 5.0f : 15.0f);
        else if (span > 60.0f) topAngleStep = std::max(topAngleStep, 4.0f);
        else if (span <= 20.0f) topAngleStep = std::max(topAngleStep, 1.5f);
        if (matchMode_ == "fast") topAngleStep = std::max(topAngleStep, 6.0f);
        std::vector<float> angles;
        for (float a = static_cast<float>(angleMin_); a <= static_cast<float>(angleMax_) + 1e-3f;
             a += topAngleStep)
            angles.push_back(a);
        if (angles.empty()) angles.push_back(static_cast<float>(angleMin_));

        std::vector<std::pair<float, float>> scales; // (sx, sy)
        if (scaleMode_ == "xy") {
            const auto xs = makeRange(static_cast<float>(scaleXMin_), static_cast<float>(scaleXMax_),
                                      scaleXSteps_, 0.01f);
            const auto ys = makeRange(static_cast<float>(scaleYMin_), static_cast<float>(scaleYMax_),
                                      scaleYSteps_, 0.01f);
            for (float x : xs)
                for (float y : ys) scales.emplace_back(x, y);
        } else {
            const auto ss = makeRange(static_cast<float>(scaleMin_), static_cast<float>(scaleMax_),
                                      scaleSteps_, 0.01f);
            for (float s : ss) scales.emplace_back(s, s);
        }
        if (scales.empty()) scales.emplace_back(1.0f, 1.0f);
        // 顶层只跑少量尺度，精修阶段再局部补足；否则 360° × 全尺度组合过多。
        const size_t maxTopScales = span > 180.0f ? 6 : 4;
        if (scales.size() > maxTopScales) {
            std::vector<std::pair<float, float>> picked;
            picked.reserve(maxTopScales);
            for (size_t i = 0; i < maxTopScales; ++i) {
                const size_t idx = static_cast<size_t>(
                    std::lround(i * (scales.size() - 1) / static_cast<double>(maxTopScales - 1)));
                picked.push_back(scales[idx]);
            }
            scales.swap(picked);
        }

        std::vector<float> skews;
        for (float k = static_cast<float>(skewMin_); k <= static_cast<float>(skewMax_) + 1e-3f;
             k += static_cast<float>(skewStep_))
            skews.push_back(k);
        if (skews.empty()) skews.push_back(0.0f);

        const int iw = top.field.cols, ih = top.field.rows;
        // 图形搜索区/搜索区掩膜：白色=允许搜索，黑色=跳过。
        // 图形 ROI 优先于矩形百分比 ROI，避免两套范围叠加导致误缩小。
        cv::Mat roiMask;
        if (!runtimeRoiMask_.empty()) {
            cv::resize(runtimeRoiMask_, roiMask, cv::Size(iw, ih), 0, 0, cv::INTER_NEAREST);
        }
        const bool shapeRoi = !roiShapes_.empty();
        const bool fullRect = searchMode_ == "full" || shapeRoi;
        const int rxp = fullRect ? 0 : roiX_;
        const int ryp = fullRect ? 0 : roiY_;
        const int rwp = fullRect ? 100 : roiW_;
        const int rhp = fullRect ? 100 : roiH_;
        int rx = std::clamp(static_cast<int>(rxp * 0.01f * iw), 0, iw - 1);
        int ry = std::clamp(static_cast<int>(ryp * 0.01f * ih), 0, ih - 1);
        if (strictScore) {
            rx = std::min(rx + 1, iw - 1);
            ry = std::min(ry + 1, ih - 1);
        }
        const int rw = std::max(1, static_cast<int>(rwp * 0.01f * iw));
        const int rh = std::max(1, static_cast<int>(rhp * 0.01f * ih));
        int step = std::max(1, std::max(iw, ih) > 300 ? 3 : 2);
        if (span > 180.0f && std::max(iw, ih) > 400) step = strictScore ? 2 : 4;
        if (matchMode_ == "fast") step = std::max(step, 5);
        // 粗搜候选阈值不要随最终 minScore 一起抬得太高，否则高层分数略低的正确目标
        // 根本进不了精修；最终是否保留仍由 minScore 决定。
        const float candThresh = std::max(0.12f, std::min(0.20f, static_cast<float>(minScore_) * 0.55f));

        std::vector<TopShape> shapes;
        shapes.reserve(angles.size() * scales.size() * skews.size());
        for (float angle : angles)
            for (const auto& sc : scales)
                for (float skew : skews)
                    shapes.push_back({angle, sc.first, sc.second, skew});

        // 有 OpenCL 设备且搜索量足够大时，顶层粗搜交给 GPU；否则走 CPU 多线程。
        bool usedOcl = false;
        if (roiMask.empty() && extendThreshold_ <= 0.0) {
            usedOcl = searchTopOcl(top, pts, shapes, step, rx, ry, rw, rh,
                                   candThresh, cands);
        }
        oclUsed_ = usedOcl;
        if (!usedOcl) {
            // 顶层搜索按角度/尺度/横切组合并行；候选先写线程局部数组，再合并。
            std::atomic<bool> stop{false};
            std::mutex mergeMutex;
            cv::parallel_for_(cv::Range(0, static_cast<int>(shapes.size())),
                              [&](const cv::Range& range) {
                std::vector<Candidate> local;
                for (int si = range.start; si < range.end; ++si) {
                    if (stop.load(std::memory_order_relaxed)) break;
                    if (timeout_ > 0 && Clock::now() >= deadline) {
                        stop.store(true);
                        break;
                    }
                    const TopShape& sp = shapes[si];
                    const PoseShape sh = makeShape(pts, sp.angle, sp.sx, sp.sy, sp.skew);
                    // 延拓模式：允许匹配点落在图像外，搜索范围按模板包围盒向外扩展；
                    // 候选是否能匹配仍由 scoreTranslated 的 outsideRatio 检查决定。
                    int x0 = rx, x1 = rx + rw, y0 = ry, y1 = ry + rh;
                    if (extendThreshold_ > 0.0) {
                        x0 -= std::max(0, static_cast<int>(std::ceil(-sh.bbox.br().x)));
                        x1 += std::max(0, static_cast<int>(std::ceil(-sh.bbox.x)));
                        y0 -= std::max(0, static_cast<int>(std::ceil(-sh.bbox.br().y)));
                        y1 += std::max(0, static_cast<int>(std::ceil(-sh.bbox.y)));
                    }
                    for (int y = y0; y < y1; y += step) {
                        if (timeout_ > 0 && Clock::now() >= deadline) {
                            stop.store(true);
                            break;
                        }
                        for (int x = x0; x < x1; x += step) {
                            if (x + sh.bbox.x > iw || x + sh.bbox.br().x < 0 ||
                                y + sh.bbox.y > ih || y + sh.bbox.br().y < 0)
                                continue;
                            if (!roiMask.empty() && x >= 0 && y >= 0 && x < iw && y < ih &&
                                roiMask.at<uchar>(y, x) == 0)
                                continue;
                            const float s = scoreTranslated(top, sh, static_cast<float>(x),
                                                            static_cast<float>(y), candThresh, true);
                            if (s >= candThresh) {
                                local.push_back({static_cast<float>(x), static_cast<float>(y),
                                                 sp.angle, sp.sx, sp.sy, sp.skew, s});
                            }
                        }
                    }
                }
                if (!local.empty()) {
                    std::lock_guard<std::mutex> lk(mergeMutex);
                    cands.insert(cands.end(), local.begin(), local.end());
                }
            });
            timedOut = timedOut || stop.load();
        }

        std::sort(cands.begin(), cands.end(),
                  [](const Candidate& a, const Candidate& b) { return a.score > b.score; });

        // 顶层去重：同一目标的不同角度/尺度候选中心非常接近，只去掉真正重合的
        // 候选；保留少量姿态变体，避免错误的对称姿态把正确候选挤掉。
        std::vector<Candidate> uniq;
        uniq.reserve(cands.size());
        const float minDist = 0.05f * std::min(static_cast<float>(ml.size.width),
                                               static_cast<float>(ml.size.height));
        // 空间哈希去重：目标多时候选可能上万，逐对比较会退化成 O(N²)。
        const float invDist = 1.0f / std::max(1e-3f, minDist);
        auto cellKey = [](int cx, int cy) -> int64_t {
            return (static_cast<int64_t>(cx) << 32) ^ static_cast<uint32_t>(cy);
        };
        std::unordered_map<int64_t, std::vector<Candidate>> grid;
        grid.reserve(cands.size());
        for (const Candidate& c : cands) {
            const int cx = static_cast<int>(std::floor(c.x * invDist));
            const int cy = static_cast<int>(std::floor(c.y * invDist));
            bool dup = false;
            for (int dy = -1; dy <= 1 && !dup; ++dy) {
                for (int dx = -1; dx <= 1 && !dup; ++dx) {
                    auto it = grid.find(cellKey(cx + dx, cy + dy));
                    if (it == grid.end()) continue;
                    for (const Candidate& k : it->second) {
                        if (std::hypot(c.x - k.x, c.y - k.y) < minDist) { dup = true; break; }
                    }
                }
            }
            if (!dup) {
                uniq.push_back(c);
                grid[cellKey(cx, cy)].push_back(c);
            }
        }
        cands.swap(uniq);

        // 候选上限：低阈值保留 6× 目标数；严格搜索保留 50×，避免正确姿态被
        // 大量低分候选挤出精修队列。
        const size_t cap = std::max<size_t>(300, static_cast<size_t>(maxCount_) * (minScore_ > 0.7 ? 50 : 6));
        if (cands.size() > cap) cands.resize(cap);
    }

    Candidate refineOne(const RuntimeLevel& rl, Candidate c,
                        std::chrono::steady_clock::time_point deadline, bool& timedOut) const {
        using Clock = std::chrono::steady_clock;
        const CmLevel& ml = *rl.model;
        const std::vector<CmPoint>& pts = ml.pts;
        if (pts.empty()) return c;

        auto clampPose = [&](Candidate& q) {
            q.angle = std::clamp(q.angle, static_cast<float>(angleMin_), static_cast<float>(angleMax_));
            if (scaleMode_ == "xy") {
                q.sx = std::clamp(q.sx, static_cast<float>(scaleXMin_), static_cast<float>(scaleXMax_));
                q.sy = std::clamp(q.sy, static_cast<float>(scaleYMin_), static_cast<float>(scaleYMax_));
            } else {
                q.sx = std::clamp(q.sx, static_cast<float>(scaleMin_), static_cast<float>(scaleMax_));
                q.sy = q.sx;
            }
            q.skew = std::clamp(q.skew, static_cast<float>(skewMin_), static_cast<float>(skewMax_));
        };
        clampPose(c);

        // 位置搜索时旋转/尺度/横切不变，形状只构一次
        auto evalAt = [&](const PoseShape& sh, float x, float y, float early) {
            return scoreTranslated(rl, sh, x, y, early);
        };
        auto evalPose = [&](float x, float y, float angle, float sx, float sy, float skew,
                            float early) {
            const PoseShape sh = makeShape(pts, angle, sx, sy, skew);
            return scoreTranslated(rl, sh, x, y, early);
        };

        PoseShape shape = makeShape(pts, c.angle, c.sx, c.sy, c.skew);
        float best = evalAt(shape, c.x, c.y, 0.0f);
        float stepXY = 3.0f;
        float stepA = std::max(static_cast<float>(angleStep_), 1.0f);
        float stepSX = scaleMode_ == "xy"
                           ? std::max(0.02f, (static_cast<float>(scaleXMax_) - static_cast<float>(scaleXMin_)) /
                                                 std::max(1, scaleXSteps_ - 1) * 0.5f)
                           : std::max(0.02f, (static_cast<float>(scaleMax_) - static_cast<float>(scaleMin_)) /
                                                 std::max(1, scaleSteps_ - 1) * 0.5f);
        float stepSY = scaleMode_ == "xy"
                           ? std::max(0.02f, (static_cast<float>(scaleYMax_) - static_cast<float>(scaleYMin_)) /
                                                 std::max(1, scaleYSteps_ - 1) * 0.5f)
                           : stepSX;
        float stepK = std::max(0.25f, static_cast<float>(skewStep_) * 0.5f);
        const bool refineSkew = std::abs(skewMax_ - skewMin_) > 1e-4;

        for (int cycle = 0; cycle < 2; ++cycle) {
            if (timeout_ > 0 && Clock::now() >= deadline) { timedOut = true; break; }

            // 平移爬山
            for (int it = 0; it < 2; ++it) {
                bool improved = false;
                Candidate bestC = c;
                bestC.score = best;
                for (float dy : {-stepXY, 0.0f, stepXY}) {
                    for (float dx : {-stepXY, 0.0f, stepXY}) {
                        if (dx == 0.0f && dy == 0.0f) continue;
                        const float qx = c.x + dx, qy = c.y + dy;
                        const float s = evalAt(shape, qx, qy, best * 0.999f);
                        if (s > bestC.score) {
                            bestC = c;
                            bestC.x = qx;
                            bestC.y = qy;
                            bestC.score = s;
                            improved = true;
                        }
                    }
                }
                c = bestC;
                best = bestC.score;
                stepXY = std::max(0.5f, stepXY * 0.5f);
                if (!improved) break;
            }

            // 角度爬山
            for (int it = 0; it < 2; ++it) {
                Candidate bestC = c;
                bestC.score = best;
                for (float da : {-stepA, stepA}) {
                    Candidate q = c;
                    q.angle += da;
                    clampPose(q);
                    const float s = evalPose(q.x, q.y, q.angle, q.sx, q.sy, q.skew,
                                             best * 0.999f);
                    if (s > bestC.score) { bestC = q; bestC.score = s; }
                }
                if (bestC.score <= best) break;
                c = bestC;
                best = bestC.score;
                shape = makeShape(pts, c.angle, c.sx, c.sy, c.skew);
                stepA = std::max(0.2f, stepA * 0.5f);
            }

            // 尺度爬山
            for (int it = 0; it < 2; ++it) {
                Candidate bestC = c;
                bestC.score = best;
                for (float d : {-stepSX, stepSX}) {
                    Candidate q = c;
                    q.sx += d;
                    if (scaleMode_ != "xy") q.sy = q.sx;
                    clampPose(q);
                    const float s = evalPose(q.x, q.y, q.angle, q.sx, q.sy, q.skew,
                                             best * 0.999f);
                    if (s > bestC.score) { bestC = q; bestC.score = s; }
                }
                if (scaleMode_ == "xy") {
                    for (float d : {-stepSY, stepSY}) {
                        Candidate q = c;
                        q.sy += d;
                        clampPose(q);
                        const float s = evalPose(q.x, q.y, q.angle, q.sx, q.sy, q.skew,
                                                 best * 0.999f);
                        if (s > bestC.score) { bestC = q; bestC.score = s; }
                    }
                }
                if (bestC.score <= best) break;
                c = bestC;
                best = bestC.score;
                shape = makeShape(pts, c.angle, c.sx, c.sy, c.skew);
                stepSX = std::max(0.01f, stepSX * 0.5f);
                stepSY = std::max(0.01f, stepSY * 0.5f);
            }

            // 横切角爬山
            if (refineSkew) {
                Candidate bestC = c;
                bestC.score = best;
                for (float dk : {-stepK, stepK}) {
                    Candidate q = c;
                    q.skew += dk;
                    clampPose(q);
                    const float s = evalPose(q.x, q.y, q.angle, q.sx, q.sy, q.skew,
                                             best * 0.999f);
                    if (s > bestC.score) { bestC = q; bestC.score = s; }
                }
                if (bestC.score > best) {
                    c = bestC;
                    best = bestC.score;
                    shape = makeShape(pts, c.angle, c.sx, c.sy, c.skew);
                    stepK = std::max(0.1f, stepK * 0.5f);
                }
            }
        }

        c.score = best;
        return c;
    }

    // 底层亚像素：对局部评分面做抛物线拟合（x/y/角度/尺度）
    void subpixelRefine(const RuntimeLevel& rl, Candidate& c) const {
        const std::vector<CmPoint>& pts = rl.model->pts;
        if (pts.empty()) return;
        auto scoreAt = [&](float x, float y, float angle, float sx, float sy, float skew) {
            const PoseShape sh = makeShape(pts, angle, sx, sy, skew);
            return scoreTranslated(rl, sh, x, y, 0.0f);
        };

        // x/y
        PoseShape sh = makeShape(pts, c.angle, c.sx, c.sy, c.skew);
        const float s0 = scoreTranslated(rl, sh, c.x, c.y, 0.0f);
        const float smx = scoreTranslated(rl, sh, c.x - 1.0f, c.y, 0.0f);
        const float spx = scoreTranslated(rl, sh, c.x + 1.0f, c.y, 0.0f);
        float den = smx - 2.0f * s0 + spx;
        if (std::abs(den) > 1e-6f)
            c.x += std::clamp(0.5f * (smx - spx) / den, -1.0f, 1.0f);
        const float s0y = scoreTranslated(rl, sh, c.x, c.y, 0.0f);
        const float smy = scoreTranslated(rl, sh, c.x, c.y - 1.0f, 0.0f);
        const float spy = scoreTranslated(rl, sh, c.x, c.y + 1.0f, 0.0f);
        den = smy - 2.0f * s0y + spy;
        if (std::abs(den) > 1e-6f)
            c.y += std::clamp(0.5f * (smy - spy) / den, -1.0f, 1.0f);

        // 角度
        const float dA = std::max(0.1f, static_cast<float>(angleStep_) * 0.25f);
        float mid = scoreAt(c.x, c.y, c.angle, c.sx, c.sy, c.skew);
        const float am = scoreAt(c.x, c.y, c.angle - dA, c.sx, c.sy, c.skew);
        const float ap = scoreAt(c.x, c.y, c.angle + dA, c.sx, c.sy, c.skew);
        den = am - 2.0f * mid + ap;
        if (std::abs(den) > 1e-6f) {
            c.angle += std::clamp(0.5f * (am - ap) / den, -1.0f, 1.0f) * dA;
            c.angle = std::clamp(c.angle, static_cast<float>(angleMin_),
                                 static_cast<float>(angleMax_));
        }

        // 尺度：均匀模式 sx/sy 同步，XY 模式分别拟合
        const float dS = 0.02f;
        const float s0s = scoreAt(c.x, c.y, c.angle, c.sx, c.sy, c.skew);
        if (scaleMode_ == "xy") {
            float sm = scoreAt(c.x, c.y, c.angle, c.sx - dS, c.sy, c.skew);
            float sp = scoreAt(c.x, c.y, c.angle, c.sx + dS, c.sy, c.skew);
            den = sm - 2.0f * s0s + sp;
            if (std::abs(den) > 1e-6f)
                c.sx += std::clamp(0.5f * (sm - sp) / den, -1.0f, 1.0f) * dS;
            c.sx = std::clamp(c.sx, static_cast<float>(scaleXMin_), static_cast<float>(scaleXMax_));
            const float s0sy = scoreAt(c.x, c.y, c.angle, c.sx, c.sy, c.skew);
            sm = scoreAt(c.x, c.y, c.angle, c.sx, c.sy - dS, c.skew);
            sp = scoreAt(c.x, c.y, c.angle, c.sx, c.sy + dS, c.skew);
            den = sm - 2.0f * s0sy + sp;
            if (std::abs(den) > 1e-6f)
                c.sy += std::clamp(0.5f * (sm - sp) / den, -1.0f, 1.0f) * dS;
            c.sx = std::clamp(c.sx, static_cast<float>(scaleXMin_), static_cast<float>(scaleXMax_));
            c.sy = std::clamp(c.sy, static_cast<float>(scaleYMin_), static_cast<float>(scaleYMax_));
        } else {
            const float sm = scoreAt(c.x, c.y, c.angle, c.sx - dS, c.sy - dS, c.skew);
            const float sp = scoreAt(c.x, c.y, c.angle, c.sx + dS, c.sy + dS, c.skew);
            den = sm - 2.0f * s0s + sp;
            if (std::abs(den) > 1e-6f) {
                const float delta = std::clamp(0.5f * (sm - sp) / den, -1.0f, 1.0f) * dS;
                c.sx = std::clamp(c.sx + delta, static_cast<float>(scaleMin_),
                                  static_cast<float>(scaleMax_));
            }
            c.sx = std::clamp(c.sx, static_cast<float>(scaleMin_),
                              static_cast<float>(scaleMax_));
            c.sy = c.sx;
        }

        // 横切角亚像素
        if (std::abs(skewMax_ - skewMin_) > 1e-4) {
            const float dK = std::max(0.25f, static_cast<float>(skewStep_) * 0.5f);
            const float s0k = scoreAt(c.x, c.y, c.angle, c.sx, c.sy, c.skew);
            const float sm = scoreAt(c.x, c.y, c.angle, c.sx, c.sy, c.skew - dK);
            const float sp = scoreAt(c.x, c.y, c.angle, c.sx, c.sy, c.skew + dK);
            den = sm - 2.0f * s0k + sp;
            if (std::abs(den) > 1e-6f) {
                c.skew += std::clamp(0.5f * (sm - sp) / den, -1.0f, 1.0f) * dK;
                c.skew = std::clamp(c.skew, static_cast<float>(skewMin_),
                                    static_cast<float>(skewMax_));
            }
        }
        c.score = scoreAt(c.x, c.y, c.angle, c.sx, c.sy, c.skew);
    }

    void refine(const std::vector<RuntimeLevel>& levels,
                std::chrono::steady_clock::time_point deadline, bool& timedOut,
                float& topScore, std::vector<Candidate>& cands) const {
        using Clock = std::chrono::steady_clock;
        if (cands.empty()) return;
        const int topIdx = static_cast<int>(levels.size()) - 1;

        const int count = static_cast<int>(cands.size());
        std::vector<Candidate> refined(count);
        std::vector<unsigned char> keep(count, 0);
        std::vector<float> bestScore(count, 0.0f);
        std::atomic<bool> timeoutFlag{false};

        // 各候选的精修互相独立：并行爬山，避免 360 目标时串行精修成为瓶颈。
        cv::parallel_for_(cv::Range(0, count), [&](const cv::Range& range) {
            for (int i = range.start; i < range.end; ++i) {
                if (timeoutFlag.load(std::memory_order_relaxed)) break;
                if (timeout_ > 0 && Clock::now() >= deadline) {
                    timeoutFlag.store(true, std::memory_order_relaxed);
                    break;
                }
                Candidate c = cands[i];
                bool drop = false;
                bool localTimeout = false;
                // 逐层下传；只有一层时也要用完整点集重算，顶层粗搜用的是稀疏点
                for (int li = topIdx - 1; li >= 0; --li) {
                    const RuntimeLevel& prev = levels[li + 1];
                    const RuntimeLevel& cur = levels[li];
                    // 层坐标映射：x_cur = x_prev * (scaleX_cur / scaleX_prev)
                    c.x *= cur.scaleX / prev.scaleX;
                    c.y *= cur.scaleY / prev.scaleY;
                    c = refineOne(cur, c, deadline, localTimeout);
                    if (localTimeout) break;
                    if (c.score < std::min(0.20f, static_cast<float>(minScore_) * 0.45f)) { drop = true; break; }
                }
                if (localTimeout) {
                    timeoutFlag.store(true, std::memory_order_relaxed);
                    break;
                }
                if (topIdx == 0) c = refineOne(levels[0], c, deadline, localTimeout);
                if (localTimeout) {
                    timeoutFlag.store(true, std::memory_order_relaxed);
                    break;
                }
                bestScore[i] = std::max(bestScore[i], c.score);
                if (drop) continue;
                if (subpixel_ && matchMode_ != "fast") subpixelRefine(levels.front(), c);
                bestScore[i] = std::max(bestScore[i], c.score);
                if (c.score >= minScore_) {
                    refined[i] = c;
                    keep[i] = 1;
                }
            }
        });
        if (timeoutFlag.load(std::memory_order_relaxed)) timedOut = true;

        std::vector<Candidate> out;
        out.reserve(count);
        for (int i = 0; i < count; ++i) {
            topScore = std::max(topScore, bestScore[i]);
            if (keep[i]) out.push_back(refined[i]);
        }
        cands.swap(out);
    }

    // ---------------- 输出几何 / NMS ----------------
    cv::Point2f toOriginal(const Candidate& c, const CmLevel& bottom) const {
        return cv::Point2f(c.x / bottom.scaleX, c.y / bottom.scaleY);
    }

    std::vector<cv::Point2f> makePolygon(const Candidate& c, const CmLevel& bottom,
                                         const CmModel& m) const {
        const float a = c.angle * static_cast<float>(CV_PI) / 180.0f;
        const float ca = std::cos(a), sa = std::sin(a);
        const float tk = std::tan(c.skew * static_cast<float>(CV_PI) / 180.0f);
        const float a00 = ca * c.sx;
        const float a01 = ca * tk * c.sy - sa * c.sy;
        const float a10 = sa * c.sx;
        const float a11 = sa * tk * c.sy + ca * c.sy;
        const cv::Point2f center = toOriginal(c, bottom);
        const float W = static_cast<float>(m.tplSize.width);
        const float H = static_cast<float>(m.tplSize.height);
        const cv::Point2f local[4] = {
            {-m.modelX, -m.modelY},
            {W - 1.0f - m.modelX, -m.modelY},
            {W - 1.0f - m.modelX, H - 1.0f - m.modelY},
            {-m.modelX, H - 1.0f - m.modelY}};
        std::vector<cv::Point2f> poly(4);
        for (int i = 0; i < 4; ++i) {
            poly[i].x = a00 * local[i].x + a01 * local[i].y + center.x;
            poly[i].y = a10 * local[i].x + a11 * local[i].y + center.y;
        }
        return poly;
    }

    // 凸多边形交集（Sutherland-Hodgman 裁剪）。自己实现而不用
    // cv::intersectConvexConvex，避免不同 OpenCV 版本对点序/退化输入的行为差异。
    static float polygonSignedArea(const std::vector<cv::Point2f>& p) {
        double a = 0.0;
        for (size_t i = 0; i < p.size(); ++i) {
            const cv::Point2f& q = p[(i + 1) % p.size()];
            a += static_cast<double>(p[i].x) * q.y - static_cast<double>(q.x) * p[i].y;
        }
        return static_cast<float>(a * 0.5);
    }

    static void clipPolygon(const std::vector<cv::Point2f>& subject, const cv::Point2f& a,
                            const cv::Point2f& b, std::vector<cv::Point2f>& out) {
        out.clear();
        if (subject.empty()) return;
        const float abx = b.x - a.x, aby = b.y - a.y;
        auto side = [&](const cv::Point2f& p) {
            return abx * (p.y - a.y) - aby * (p.x - a.x);
        };
        for (size_t i = 0; i < subject.size(); ++i) {
            const cv::Point2f& cur = subject[i];
            const cv::Point2f& nxt = subject[(i + 1) % subject.size()];
            const float sc = side(cur), sn = side(nxt);
            const bool inCur = sc >= -1e-6f;
            const bool inNext = sn >= -1e-6f;
            if (inCur) out.push_back(cur);
            if (inCur != inNext) {
                const float denom = sc - sn;
                if (std::abs(denom) > 1e-12f) {
                    const float t = sc / denom;
                    out.push_back(cv::Point2f(cur.x + t * (nxt.x - cur.x),
                                              cur.y + t * (nxt.y - cur.y)));
                }
            }
        }
    }

    static float polygonIntersectionArea(const std::vector<cv::Point2f>& a,
                                         const std::vector<cv::Point2f>& b) {
        if (a.size() < 3 || b.size() < 3) return 0.0f;
        std::vector<cv::Point2f> clip = b;
        if (polygonSignedArea(clip) < 0.0f) std::reverse(clip.begin(), clip.end());
        std::vector<cv::Point2f> subject = a, tmp;
        for (size_t i = 0; i < clip.size(); ++i) {
            clipPolygon(subject, clip[i], clip[(i + 1) % clip.size()], tmp);
            subject.swap(tmp);
            if (subject.empty()) return 0.0f;
        }
        return std::abs(polygonSignedArea(subject));
    }

    std::vector<Candidate> nms(const std::vector<Candidate>& cands, const CmLevel& bottom) const {
        std::vector<Candidate> kept;
        if (cands.empty()) return kept;
        std::vector<std::vector<cv::Point2f>> polys;
        polys.reserve(cands.size());
        for (const auto& c : cands) polys.push_back(makePolygon(c, bottom, model_));

        const float maxOverlap = overlap_ * 0.01f;
        for (size_t i = 0; i < cands.size() && static_cast<int>(kept.size()) < maxCount_; ++i) {
            const auto& poly = polys[i];
            const float area = std::abs(polygonSignedArea(poly));
            if (area < 1.0f) continue;
            // 同一目标可能被不同姿态重复检出；多边形重叠率不一定够高，
            // 再按中心距做一次收敛，防止 360 目标场景出现重检/漏检。
            const cv::Point2f center = toOriginal(cands[i], bottom);
            const float centerThresh = 0.5f * std::min(
                model_.tplSize.width * cands[i].sx,
                model_.tplSize.height * cands[i].sy);
            bool dup = false;
            for (size_t k = 0; k < kept.size(); ++k) {
                const cv::Point2f kc = toOriginal(kept[k], bottom);
                if (std::hypot(center.x - kc.x, center.y - kc.y) < centerThresh) {
                    dup = true;
                    break;
                }
                const float ia = polygonIntersectionArea(poly, polys[k]);
                if (ia <= 0.0f) continue;
                const float ka = std::abs(polygonSignedArea(polys[k]));
                const float ratio = ia / std::max(1e-6f, std::min(area, ka));
                if (ratio > maxOverlap) { dup = true; break; }
            }
            if (!dup) kept.push_back(cands[i]);
        }
        return kept;
    }

    static float bestScore(const std::vector<Candidate>& v) {
        float m = 0.0f;
        for (const auto& c : v) m = std::max(m, c.score);
        return m;
    }

    static ParamDef assetParam(const char* key, const char* label, bool primary,
                               const char* kind = "template") {
        ParamDef d;
        d.key = key;
        d.label = label;
        d.type = "asset";
        d.control = "asset";
        d.primary = primary;
        d.assetKind = kind;
        d.def = "";
        return d;
    }

    // 内部结构化参数：不在参数面板渲染，由预览画布写入
    static ParamDef hiddenStrParam(const char* key, const char* label) {
        ParamDef d = mkStr(key, label, "", false);
        d.hidden = true;
        return d;
    }

    // ---------------- 参数 ----------------
    std::string assetId_, maskId_, roiMaskId_, modelId_;
    std::string scaleMode_ = "uniform", polarity_ = "ignore";
    std::string matchMode_ = "precise";
    std::string thresholdMode_ = "manual", chainMode_ = "min", searchMode_ = "roi";
    std::string sort_ = "score";
    double angleMin_ = -45.0, angleMax_ = 45.0, angleStep_ = 1.0;
    double scaleMin_ = 1.0, scaleMax_ = 1.0;
    int scaleSteps_ = 1;
    double scaleXMin_ = 1.0, scaleXMax_ = 1.0;
    int scaleXSteps_ = 1;
    double scaleYMin_ = 1.0, scaleYMax_ = 1.0;
    int scaleYSteps_ = 1;
    double skewMin_ = 0.0, skewMax_ = 0.0, skewStep_ = 1.0;
    double minScore_ = 0.5, minCoverage_ = 0.0, mmPerPixel_ = 0.0;
    double extendThreshold_ = 0.0;   // 目标在图像边缘被截断时允许的缺失比例（%）
    int maxCount_ = 1, expectedCount_ = 0, overlap_ = 80, contrast_ = 30, minChain_ = 0;
    bool noise_ = false, calib_ = false, drawPoints_ = false;
    int speed_ = 4, feature_ = 1, timeout_ = 0, modelRev_ = 0;
    bool autoScale_ = false;
    double modelX_ = 50.0, modelY_ = 50.0;
    int roiX_ = 0, roiY_ = 0, roiW_ = 100, roiH_ = 100;
    std::vector<RoiShape> roiShapes_;
    std::string roiShapesRaw_;
    cv::Mat runtimeRoiMask_;          // 全图搜索区掩膜（图形或资产），白色=允许
    std::string runtimeRoiMaskKey_;   // 图形串+输入尺寸+掩膜资产
    int lineWidth_ = 0;     // 轮廓框线宽 px，0 = 自适应
    int pointsWidth_ = 2;   // 匹配点连线的线宽 px
    bool subpixel_ = true, draw_ = true, drawCenter_ = true;
    bool drawAngle_ = true, drawIndex_ = true;
    mutable bool oclUsed_ = false;   // 本次顶层粗搜是否走了 OpenCL

    // ---------------- 缓存 ----------------
    std::string modelKey_;
    CmModel model_;
};

// 多模板匹配（全部搜索）：多个模板资产各建一个轮廓模型，逐一匹配后按分数汇总，
// 每个模板默认取最优结果；输出 merged items（带 template/templateAsset），
// best 字段为全局最高分，位置修正等下游可直接消费 items[0]。
class MultiContourMatchOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"multi_contour_match", "多模板匹配", "匹配",
                        {assetListParam("assets", "模板资产（可多选）", true),
                         mkFloat("minScore", "最小匹配分数", 0.1, 1.0, 0.5, 0.01, true),
                         mkInt("maxCountPerTemplate", "每模板取前 N 个", 1, 50, 1, "int", "slider", true),
                         mkInt("maxResults", "最多输出", 1, 200, 20, "int", "slider"),
                         mkInt("roiX", "ROI X %", 0, 99, 0),
                         mkInt("roiY", "ROI Y %", 0, 99, 0),
                         mkInt("roiW", "ROI 宽 %", 1, 100, 100),
                         mkInt("roiH", "ROI 高 %", 1, 100, 100),
                         mkFloat("angleMin", "起始角度", -180.0, 180.0, -45.0, 1.0),
                         mkFloat("angleMax", "结束角度", -180.0, 180.0, 45.0, 1.0),
                         mkFloat("angleStep", "角度步长", 0.2, 20.0, 2.0, 0.1),
                         mkFloat("scaleMin", "最小尺度", 0.1, 10.0, 1.0, 0.01),
                         mkFloat("scaleMax", "最大尺度", 0.1, 10.0, 1.0, 0.01),
                         mkInt("scaleSteps", "尺度档数", 1, 64, 1),
                         mkEnum("thresholdMode", "阈值类型", {"manual", "auto", "template"}, "manual"),
                         mkInt("contrast", "边缘对比度", 1, 255, 30, "int", "slider", true),
                         mkInt("speed", "速度尺度", 1, 16, 4),
                         mkInt("feature", "特征尺度", 1, 8, 1),
                         mkBool("autoScale", "自动尺度模式", false),
                         mkFloat("mmPerPixel", "像素尺寸 mm/px", 0.0, 1000.0, 0.0, 0.01),
                         mkBool("draw", "绘制", true)}};
        return i;
    }
    void setParams(const json& p) override {
        draw_ = pBool(p, "draw", true);
        maxResults_ = pInt(p, "maxResults", 20, 1, 200);
        assetIds_ = splitIds(pStr(p, "assets", ""));
        json base = p;
        base.erase("assets");
        base.erase("model");
        base.erase("modelRev");
        base["draw"] = false;
        base["matchMode"] = "precise";
        base["sort"] = "score";
        base["maxCount"] = pInt(p, "maxCountPerTemplate", 1, 1, 50);
        baseParams_ = base;
        if (assetIds_ != childAssets_) {
            children_.clear();
            childAssets_ = assetIds_;
            for (const auto& id : assetIds_)
                children_.push_back(std::make_unique<ContourMatchOp>());
        }
        for (size_t i = 0; i < children_.size() && i < assetIds_.size(); ++i) {
            json cp = baseParams_;
            cp["asset"] = assetIds_[i];
            children_[i]->setParams(cp);
        }
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        if (assetIds_.empty()) {
            out = in;
            stats["error"] = "未选择模板资产";
            return;
        }
        json templateResults = json::array();
        std::vector<json> merged;
        int matchedTemplates = 0;
        for (size_t i = 0; i < assetIds_.size(); ++i) {
            json st;
            cv::Mat tmp;
            if (i < children_.size()) children_[i]->apply(in, tmp, st);
            const std::string name = templateName(assetIds_[i]);
            json ri = {{"asset", assetIds_[i]}, {"name", name},
                       {"count", st.value("count", 0)},
                       {"best", st.value("best", 0.0)}};
            if (st.contains("error")) ri["error"] = st["error"];
            else if (st.value("count", 0) > 0) ++matchedTemplates;
            if (st.contains("items") && st["items"].is_array()) {
                for (auto it : st["items"]) {
                    it["templateAsset"] = assetIds_[i];
                    it["template"] = name;
                    merged.push_back(std::move(it));
                }
            }
            templateResults.push_back(std::move(ri));
        }
        std::sort(merged.begin(), merged.end(), [](const json& a, const json& b) {
            return a.value("score", 0.0) > b.value("score", 0.0);
        });
        if (merged.size() > static_cast<size_t>(maxResults_)) merged.resize(maxResults_);
        cv::Mat canvas = draw_ ? asBGR(in) : cv::Mat();
        json items = json::array();
        for (const auto& it : merged) {
            items.push_back(it);
            if (!draw_) continue;
            const cv::Point2f center(it.value("x", 0.0f), it.value("y", 0.0f));
            const cv::Size2f size(it.value("w", 1.0f), it.value("h", 1.0f));
            cv::RotatedRect rr(center, size, it.value("angle", 0.0f));
            cv::Point2f q[4];
            rr.points(q);
            std::vector<cv::Point> poly;
            for (const auto& pt : q) poly.emplace_back(cvRound(pt.x), cvRound(pt.y));
            cv::polylines(canvas, poly, true, accentColor(), 2, cv::LINE_AA);
            std::ostringstream txt;
            txt << it.value("template", std::string("?")) << " "
                << cvRound(it.value("score", 0.0) * 100) << "%";
            drawTag(canvas, cv::Point(cvRound(q[1].x), std::max(14, cvRound(q[1].y) - 4)), txt.str());
        }
        stats["count"] = static_cast<int>(items.size());
        stats["hit"] = !items.empty();
        stats["best"] = items.empty() ? 0.0 : items[0].value("score", 0.0);
        if (!items.empty()) {
            stats["bestAsset"] = items[0].value("templateAsset", "");
            stats["bestTemplate"] = items[0].value("template", "");
        }
        stats["templateCount"] = static_cast<int>(assetIds_.size());
        stats["templatesMatched"] = matchedTemplates;
        stats["templates"] = std::move(templateResults);
        if (!items.empty()) stats["items"] = std::move(items);
        out = draw_ ? canvas : in;
    }
    void applyCtx(const cv::Mat& in, cv::Mat& out, json& stats, json& ctx) override {
        apply(in, out, stats);
        if (stats.contains("items") && stats["items"].is_array() && !stats["items"].empty()) {
            ctx["poses"][nodeId] = stats["items"];
            ctx["lastPose"] = stats["items"][0];
            ctx["lastPoseNode"] = nodeId;
        }
    }
private:
    static ParamDef assetListParam(const char* key, const char* label, bool primary) {
        ParamDef d;
        d.key = key;
        d.label = label;
        d.type = "assetList";
        d.control = "asset-multi";
        d.primary = primary;
        d.assetKind = "template";
        d.def = "";
        return d;
    }
    static std::vector<std::string> splitIds(const std::string& raw) {
        std::vector<std::string> out;
        std::string cur;
        auto flush = [&] {
            size_t b = cur.find_first_not_of(" \t\r\n");
            size_t e = cur.find_last_not_of(" \t\r\n");
            if (b != std::string::npos) {
                const std::string id = cur.substr(b, e - b + 1);
                if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
            }
            cur.clear();
        };
        for (char ch : raw) {
            if (ch == ',' || ch == ';') flush();
            else cur.push_back(ch);
        }
        flush();
        return out;
    }
    static std::string templateName(const std::string& id) {
        const json meta = AssetStore::instance().meta(id);
        return meta.is_object() ? meta.value("name", id) : id;
    }
    std::vector<std::string> assetIds_, childAssets_;
    std::vector<std::unique_ptr<ContourMatchOp>> children_;
    json baseParams_ = json::object();
    int maxResults_ = 20;
    bool draw_ = true;
};

// VisionMaster 标准“特征匹配”：复用轮廓匹配内核，暴露 VM 常用参数，
// 隐藏横切/各向异性尺度等高级扩展。
class FeatureMatchOp : public ContourMatchOp {
public:
    const OpInfo& info() const override {
        static OpInfo i = [] {
            ContourMatchOp base;
            OpInfo x = base.info();
            x.op = "feature_match";
            x.title = "特征匹配";
            x.category = "匹配";
            std::vector<ParamDef> keep;
            keep.reserve(x.params.size());
            for (auto& p : x.params) {
                if (p.key == "skewMin" || p.key == "skewMax" || p.key == "skewStep" ||
                    p.key == "scaleMode" ||
                    p.key == "scaleXMin" || p.key == "scaleXMax" || p.key == "scaleXSteps" ||
                    p.key == "scaleYMin" || p.key == "scaleYMax" || p.key == "scaleYSteps" ||
                    p.key == "autoScale")
                    continue;
                if (p.key == "matchMode") p.def = "precise";
                else if (p.key == "angleMin") p.def = -180.0;
                else if (p.key == "angleMax") p.def = 180.0;
                else if (p.key == "angleStep") p.def = 2.0;
                else if (p.key == "scaleMin") p.def = 0.5;
                else if (p.key == "scaleMax") p.def = 1.5;
                else if (p.key == "scaleSteps") p.def = 6;
                else if (p.key == "minScore") p.def = 0.5;
                else if (p.key == "maxCount") p.def = 5;
                else if (p.key == "expectedCount") p.def = 0;
                else if (p.key == "overlap") p.def = 80;
                else if (p.key == "thresholdMode") p.def = "manual";
                else if (p.key == "searchMode") p.def = "roi";
                else if (p.key == "speed") p.def = 4;
                else if (p.key == "feature") p.def = 1;
                else if (p.key == "sort") p.def = "score";
                else if (p.key == "subpixel") p.def = true;
                else if (p.key == "drawPoints") {
                    p.label = "绘制匹配特征点";
                    p.def = true;
                }
                keep.push_back(p);
            }
            x.params = std::move(keep);
            return x;
        }();
        return i;
    }

    void setParams(const json& p) override {
        json q = p;
        auto setDefault = [&](const char* key, const json& value) {
            if (!q.contains(key)) q[key] = value;
        };
        setDefault("matchMode", "precise");
        setDefault("angleMin", -180.0);
        setDefault("angleMax", 180.0);
        setDefault("angleStep", 2.0);
        setDefault("scaleMin", 0.5);
        setDefault("scaleMax", 1.5);
        setDefault("scaleSteps", 6);
        setDefault("minScore", 0.5);
        setDefault("maxCount", 5);
        setDefault("expectedCount", 0);
        setDefault("overlap", 80);
        setDefault("thresholdMode", "manual");
        setDefault("searchMode", "roi");
        setDefault("speed", 4);
        setDefault("feature", 1);
        setDefault("sort", "score");
        setDefault("subpixel", true);
        setDefault("drawPoints", true);
        ContourMatchOp::setParams(q);
    }
};

// VisionMaster 匹配族的快捷入口：共用轮廓匹配内核，只改默认模式/参数。
class FastMatchOp : public ContourMatchOp {
public:
    const OpInfo& info() const override {
        static OpInfo i = [] {
            ContourMatchOp base;
            OpInfo x = base.info();
            x.op = "fast_match";
            x.title = "快速匹配";
            x.category = "匹配";
            for (auto& p : x.params) {
                if (p.key == "matchMode") p.def = "fast";
                else if (p.key == "speed") p.def = 8;
                else if (p.key == "subpixel") p.def = false;
            }
            return x;
        }();
        return i;
    }
};

class HighPrecisionMatchOp : public ContourMatchOp {
public:
    const OpInfo& info() const override {
        static OpInfo i = [] {
            ContourMatchOp base;
            OpInfo x = base.info();
            x.op = "high_precision_match";
            x.title = "高精度匹配";
            x.category = "匹配";
            for (auto& p : x.params) {
                if (p.key == "matchMode") p.def = "precise";
            }
            return x;
        }();
        return i;
    }
};

} // namespace ops
