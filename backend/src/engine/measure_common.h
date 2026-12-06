#pragma once
// 卡尺测量公共内核：宽度测量与间距/节距检测共用。
//
// 设计对齐 VisionMaster 的卡尺/间距检测：
//   灰度图 + 卡尺线 + 卡尺宽度
//     → 沿法线平均采样
//     → 一维滤波
//     → 梯度边缘 + 亚像素
//     → 边缘配对（非重叠）
//     → 边缘对选择（first/last/widest/.../all）
//     → 宽度、中心、间距、节距
//
// 这里只做“测量”，OK/NG 由调用方用 judgeValue 完成。

#include "param.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace ops {

struct CaliperEdge {
    float pos = 0.0f;       // 沿卡尺线起点方向的弧长
    float strength = 0.0f;  // 梯度强度
    int sign = 0;           // +1 = 暗→亮，-1 = 亮→暗
    cv::Point2f pt;         // 图像坐标
};

struct CaliperCandidate {
    int i1 = -1;
    int i2 = -1;
    float pos1 = 0.0f;
    float pos2 = 0.0f;
    float widthPx = 0.0f;
    float centerPos = 0.0f;
    float score = 0.0f;     // 两条边缘强度的较小值
    cv::Point2f center;
};

struct CaliperScan {
    cv::Point2f p1;
    cv::Point2f p2;
    cv::Point2f unit;
    cv::Point2f normal;
    float len = 0.0f;
    int caliperWidth = 1;
    std::vector<CaliperEdge> edges;
};

inline bool bilinearGray(const cv::Mat& gray, const cv::Point2f& p, float& value) {
    if (p.x < 0.0f || p.y < 0.0f ||
        p.x >= static_cast<float>(gray.cols - 1) ||
        p.y >= static_cast<float>(gray.rows - 1))
        return false;
    const int x0 = static_cast<int>(std::floor(p.x));
    const int y0 = static_cast<int>(std::floor(p.y));
    const float fx = p.x - static_cast<float>(x0);
    const float fy = p.y - static_cast<float>(y0);
    const float v =
        static_cast<float>(gray.at<uchar>(y0, x0)) * (1.0f - fx) * (1.0f - fy) +
        static_cast<float>(gray.at<uchar>(y0, x0 + 1)) * fx * (1.0f - fy) +
        static_cast<float>(gray.at<uchar>(y0 + 1, x0)) * (1.0f - fx) * fy +
        static_cast<float>(gray.at<uchar>(y0 + 1, x0 + 1)) * fx * fy;
    value = v;
    return true;
}

// 沿卡尺线采样一维灰度剖面并检测边缘。
// caliperWidth 为法线方向的平均宽度；filterSize 为沿扫描方向的一维平滑核。
inline CaliperScan scanCaliper(const cv::Mat& gray, const cv::Point2f& p1,
                               const cv::Point2f& p2, int caliperWidth,
                               int filterSize, int edgeThreshold, bool subpixel) {
    CaliperScan scan;
    scan.p1 = p1;
    scan.p2 = p2;
    scan.caliperWidth = std::max(1, caliperWidth);

    const cv::Point2f dir = p2 - p1;
    scan.len = std::hypot(dir.x, dir.y);
    if (scan.len < 4.0f) return scan;
    scan.unit = dir * (1.0f / scan.len);
    scan.normal = cv::Point2f(-scan.unit.y, scan.unit.x);

    const int n = std::clamp(static_cast<int>(std::round(scan.len * 2.0f)), 64, 8192);
    const int halfW = std::max(0, scan.caliperWidth / 2);
    std::vector<float> raw(static_cast<size_t>(n), 0.0f);
    for (int i = 0; i < n; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(n - 1);
        const cv::Point2f base = p1 + dir * t;
        float sum = 0.0f;
        int cnt = 0;
        for (int s = -halfW; s <= halfW; ++s) {
            float v = 0.0f;
            if (bilinearGray(gray, base + scan.normal * static_cast<float>(s), v)) {
                sum += v;
                ++cnt;
            }
        }
        raw[static_cast<size_t>(i)] = cnt ? sum / static_cast<float>(cnt) : 0.0f;
    }

    std::vector<float> sample = raw;
    const int k = oddInt(filterSize, 1, 31);
    if (k > 1 && n > k) {
        cv::Mat src(1, n, CV_32F, raw.data());
        cv::Mat smooth;
        cv::GaussianBlur(src, smooth, cv::Size(k, 1), 0.0);
        const float* sp = smooth.ptr<float>();
        sample.assign(sp, sp + n);
    }

    // 一维梯度 + 局部极大值 + 亚像素抛物线修正
    for (int i = 1; i < n - 2; ++i) {
        const float d = sample[static_cast<size_t>(i + 1)] -
                        sample[static_cast<size_t>(i - 1)];
        const float absd = std::abs(d);
        if (absd < static_cast<float>(edgeThreshold)) continue;
        if (absd < std::abs(sample[static_cast<size_t>(i)] -
                            sample[static_cast<size_t>(i - 2)]) ||
            absd < std::abs(sample[static_cast<size_t>(i + 2)] -
                            sample[static_cast<size_t>(i)]))
            continue;

        float off = 0.0f;
        if (subpixel) {
            const float prev = sample[static_cast<size_t>(i)] -
                               sample[static_cast<size_t>(i - 2)];
            const float next = sample[static_cast<size_t>(i + 2)] -
                               sample[static_cast<size_t>(i)];
            const float den = prev - 2.0f * d + next;
            if (std::abs(den) > 1e-6f)
                off = std::clamp(0.5f * (prev - next) / den, -0.5f, 0.5f);
        }
        CaliperEdge e;
        e.pos = std::clamp((static_cast<float>(i) + off) * scan.len /
                               static_cast<float>(n - 1),
                           0.0f, scan.len);
        e.strength = absd;
        e.sign = d > 0.0f ? 1 : -1;
        e.pt = p1 + scan.unit * e.pos;
        scan.edges.push_back(e);
    }
    return scan;
}

// 生成候选边缘对。wantSign：+1 暗→亮，-1 亮→暗，0 任意。
// idealWidthPx/widthTolPx > 0 时做宽度过滤；否则只限制最多跳过 4 条相反极性边缘，
// 避免一根长卡尺跨过整排引脚时产生大量跨目标候选。
inline std::vector<CaliperCandidate> caliperCandidates(
    const CaliperScan& scan, int wantSign, double idealWidthPx,
    double widthTolPx, double minEdgeScore) {
    std::vector<CaliperCandidate> out;
    const int E = static_cast<int>(scan.edges.size());
    const float maxWidth = idealWidthPx > 0.0
        ? static_cast<float>(std::max(idealWidthPx * 3.0,
                                      idealWidthPx + std::max(widthTolPx, 0.0) + 10.0))
        : scan.len * 0.9f;

    for (int i = 0; i < E; ++i) {
        const CaliperEdge& a = scan.edges[static_cast<size_t>(i)];
        if (wantSign != 0 && a.sign != wantSign) continue;
        int seenOpposite = 0;
        for (int j = i + 1; j < E && seenOpposite < 4; ++j) {
            const CaliperEdge& b = scan.edges[static_cast<size_t>(j)];
            if (b.sign == a.sign) continue;
            ++seenOpposite;
            const float width = b.pos - a.pos;
            if (width <= 0.0f || width > maxWidth) continue;
            if (idealWidthPx > 0.0 && widthTolPx > 0.0 &&
                std::abs(static_cast<double>(width) - idealWidthPx) > widthTolPx)
                continue;
            const float score = std::min(a.strength, b.strength);
            if (score < static_cast<float>(minEdgeScore)) continue;

            CaliperCandidate c;
            c.i1 = i;
            c.i2 = j;
            c.pos1 = a.pos;
            c.pos2 = b.pos;
            c.widthPx = width;
            c.centerPos = (a.pos + b.pos) * 0.5f;
            c.score = score;
            c.center = scan.p1 + scan.unit * c.centerPos;
            out.push_back(c);
        }
    }
    return out;
}

// 非重叠边缘对选择（加权区间调度）。
// 权重 = 分数 + 1，既偏向强边缘，也偏向“能配出更多引脚”的方案。
inline std::vector<CaliperCandidate> allNonOverlappingPairs(
    std::vector<CaliperCandidate> cands, int maxResults) {
    if (cands.empty()) return {};
    std::sort(cands.begin(), cands.end(),
              [](const CaliperCandidate& a, const CaliperCandidate& b) {
                  if (a.i2 != b.i2) return a.i2 < b.i2;
                  return a.i1 < b.i1;
              });
    const int n = static_cast<int>(cands.size());
    std::vector<int> ends(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) ends[static_cast<size_t>(i)] = cands[static_cast<size_t>(i)].i2;

    std::vector<double> dp(static_cast<size_t>(n + 1), 0.0);
    std::vector<char> take(static_cast<size_t>(n + 1), 0);
    std::vector<int> prev(static_cast<size_t>(n + 1), 0);
    for (int k = 0; k < n; ++k) {
        const CaliperCandidate& c = cands[static_cast<size_t>(k)];
        const int p = static_cast<int>(
            std::upper_bound(ends.begin(), ends.end(), c.i1 - 1) - ends.begin()) - 1;
        const double with = dp[static_cast<size_t>(p + 1)] +
                            static_cast<double>(c.score) + 1.0;
        const double without = dp[static_cast<size_t>(k)];
        if (with > without) {
            dp[static_cast<size_t>(k + 1)] = with;
            take[static_cast<size_t>(k + 1)] = 1;
            prev[static_cast<size_t>(k + 1)] = p + 1;
        } else {
            dp[static_cast<size_t>(k + 1)] = without;
        }
    }

    std::vector<CaliperCandidate> picked;
    int k = n;
    while (k > 0) {
        if (take[static_cast<size_t>(k)]) {
            picked.push_back(cands[static_cast<size_t>(k - 1)]);
            k = prev[static_cast<size_t>(k)];
        } else {
            --k;
        }
    }
    std::reverse(picked.begin(), picked.end());
    std::sort(picked.begin(), picked.end(),
              [](const CaliperCandidate& a, const CaliperCandidate& b) {
                  if (a.pos1 != b.pos1) return a.pos1 < b.pos1;
                  return a.score > b.score;
              });
    if (maxResults > 0 && static_cast<int>(picked.size()) > maxResults)
        picked.resize(static_cast<size_t>(maxResults));
    return picked;
}

inline const CaliperCandidate* bestPair(
    const std::vector<CaliperCandidate>& cands, const std::string& mode,
    double idealWidthPx) {
    if (cands.empty()) return nullptr;
    const CaliperCandidate* best = &cands.front();
    auto betterFirst = [](const CaliperCandidate* a, const CaliperCandidate* b) {
        return a->pos1 < b->pos1 || (a->pos1 == b->pos1 && a->score > b->score);
    };
    if (mode == "first") {
        for (const auto& c : cands) if (betterFirst(&c, best)) best = &c;
    } else if (mode == "last") {
        for (const auto& c : cands)
            if (c.pos2 > best->pos2 || (c.pos2 == best->pos2 && c.score > best->score))
                best = &c;
    } else if (mode == "widest") {
        for (const auto& c : cands) if (c.widthPx > best->widthPx) best = &c;
    } else if (mode == "narrowest") {
        for (const auto& c : cands) if (c.widthPx < best->widthPx) best = &c;
    } else if (mode == "strongest") {
        for (const auto& c : cands) if (c.score > best->score) best = &c;
    } else if (mode == "weakest") {
        for (const auto& c : cands) if (c.score < best->score) best = &c;
    } else if (mode == "nearest" || mode == "farthest") {
        const double ideal = idealWidthPx > 0.0 ? idealWidthPx : 0.0;
        auto dist = [ideal](const CaliperCandidate& c) {
            return std::abs(static_cast<double>(c.widthPx) - ideal);
        };
        for (const auto& c : cands) {
            if (mode == "nearest" ? dist(c) < dist(*best) : dist(c) > dist(*best))
                best = &c;
        }
    }
    return best;
}

inline std::vector<CaliperCandidate> selectCaliperPairs(
    const std::vector<CaliperCandidate>& cands, const std::string& mode,
    double idealWidthPx, int maxResults) {
    if (mode == "all") return allNonOverlappingPairs(cands, maxResults);
    const CaliperCandidate* best = bestPair(cands, mode, idealWidthPx);
    return best ? std::vector<CaliperCandidate>{*best} : std::vector<CaliperCandidate>{};
}

inline cv::Point2f caliperPoint(const CaliperScan& scan, float pos) {
    return scan.p1 + scan.unit * pos;
}

inline void drawCaliperBand(cv::Mat& canvas, const CaliperScan& scan,
                            const cv::Scalar& color = cv::Scalar(0, 180, 255)) {
    if (canvas.empty() || canvas.channels() != 3) return;
    const float half = static_cast<float>(std::max(1, scan.caliperWidth)) * 0.5f;
    const cv::Point2f off = scan.normal * half;
    cv::line(canvas, scan.p1 + off, scan.p2 + off, color, 1, cv::LINE_AA);
    cv::line(canvas, scan.p1 - off, scan.p2 - off, color, 1, cv::LINE_AA);
    cv::line(canvas, scan.p1, scan.p2, color, 1, cv::LINE_AA);
    cv::circle(canvas, scan.p1, 2, color, -1, cv::LINE_AA);
    cv::circle(canvas, scan.p2, 2, color, -1, cv::LINE_AA);
}

inline void drawCaliperEdges(cv::Mat& canvas, const CaliperScan& scan) {
    if (canvas.empty() || canvas.channels() != 3) return;
    const int step = std::max(1, static_cast<int>(scan.edges.size()) / 64);
    for (size_t i = 0; i < scan.edges.size(); i += static_cast<size_t>(step)) {
        const CaliperEdge& e = scan.edges[i];
        const cv::Scalar c = e.sign > 0 ? cv::Scalar(0, 230, 120)
                                        : cv::Scalar(255, 150, 60);
        cv::line(canvas, e.pt - scan.normal * 4.0f, e.pt + scan.normal * 4.0f,
                 c, 1, cv::LINE_AA);
    }
}

inline void drawCaliperPair(cv::Mat& canvas, const CaliperScan& scan,
                            const CaliperCandidate& pair, bool label) {
    if (canvas.empty() || canvas.channels() != 3) return;
    const cv::Point2f a = caliperPoint(scan, pair.pos1);
    const cv::Point2f b = caliperPoint(scan, pair.pos2);
    const cv::Point2f tick = scan.normal * 7.0f;
    cv::line(canvas, a - tick, a + tick, cv::Scalar(0, 230, 120), 1, cv::LINE_AA);
    cv::line(canvas, b - tick, b + tick, cv::Scalar(0, 230, 120), 1, cv::LINE_AA);
    cv::line(canvas, a, b, cv::Scalar(0, 230, 120), 1, cv::LINE_AA);
    if (label) {
        const std::string t = cv::format("W=%.1fpx", pair.widthPx);
        drawTag(canvas, cv::Point(static_cast<int>((a.x + b.x) * 0.5f),
                                  static_cast<int>((a.y + b.y) * 0.5f) - 8),
                t, cv::Scalar(0, 230, 120));
    }
}

inline void drawPitchArrow(cv::Mat& canvas, const CaliperScan& scan,
                           const CaliperCandidate& a, const CaliperCandidate& b,
                           bool label = true) {
    if (canvas.empty() || canvas.channels() != 3) return;
    const cv::Point2f pa = caliperPoint(scan, a.centerPos);
    const cv::Point2f pb = caliperPoint(scan, b.centerPos);
    cv::arrowedLine(canvas, pa, pb, cv::Scalar(80, 220, 255), 1, cv::LINE_AA, 0, 0.03);
    if (!label) return;
    const cv::Point2f mid = (pa + pb) * 0.5f;
    drawTag(canvas, cv::Point(static_cast<int>(mid.x), static_cast<int>(mid.y) - 8),
            cv::format("P=%.1fpx", b.centerPos - a.centerPos),
            cv::Scalar(80, 220, 255), 0.42);
}

} // namespace ops
