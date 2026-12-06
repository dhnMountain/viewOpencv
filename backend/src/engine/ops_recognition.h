#pragma once
// 识别类扩展：线序检测（color_sequence）。
//
// VisionMaster 没有独立的“线序检测”宽度工具；标准做法是
// 颜色识别/颜色抽取 + 按位置排序 + 序列判定。本节点把这条链路封装成一个节点：
//   ROI → 背景估计 → 前景分割 → 连通域 → 颜色分类 → 按 X/Y 排序 → 期望序列比较
//
// 第一版假设线芯之间有背景间隔；粘连线芯需要后续用分水岭/实例分割处理。

#include "ops_vision.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

namespace ops {

struct ColorGuess {
    std::string code;
    std::string label;
    double confidence = 0.0;
};

inline double hueDistance(double a, double b) {
    double d = std::abs(a - b);
    return std::min(d, 180.0 - d);
}

inline ColorGuess classifyHsvColor(double h, double s, double v) {
    if (v < 45.0) {
        return {"black", "黑", std::clamp(1.0 - v / 45.0, 0.0, 1.0)};
    }
    if (s < 40.0) {
        if (v > 210.0)
            return {"white", "白", std::clamp(1.0 - s / 40.0, 0.0, 1.0)};
        return {"gray", "灰", std::clamp(1.0 - s / 40.0, 0.0, 1.0)};
    }

    struct Proto { const char* code; const char* label; double hue; };
    static const Proto protos[] = {
        {"red", "红", 0.0}, {"orange", "橙", 15.0}, {"yellow", "黄", 30.0},
        {"green", "绿", 60.0}, {"cyan", "青", 90.0}, {"blue", "蓝", 120.0},
        {"purple", "紫", 150.0}
    };
    const Proto* best = &protos[0];
    double bestDist = hueDistance(h, best->hue);
    for (const auto& p : protos) {
        const double d = hueDistance(h, p.hue);
        if (d < bestDist) {
            best = &p;
            bestDist = d;
        }
    }
    double conf = std::clamp(1.0 - bestDist / 25.0, 0.0, 1.0);
    if (s < 60.0) conf *= 0.75;
    if (v < 55.0) conf *= 0.75;
    if (conf < 0.30) return {"unknown", "未知", conf};
    return {best->code, best->label, conf};
}

inline std::string trimToken(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

inline std::string lowerAscii(const std::string& s) {
    std::string out = s;
    for (char& c : out)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

inline std::string normalizeColorToken(const std::string& raw) {
    const std::string t = lowerAscii(trimToken(raw));
    if (t == "红" || t == "r" || t == "red") return "red";
    if (t == "橙" || t == "o" || t == "orange") return "orange";
    if (t == "黄" || t == "y" || t == "yellow") return "yellow";
    if (t == "绿" || t == "g" || t == "green") return "green";
    if (t == "青" || t == "c" || t == "cyan") return "cyan";
    if (t == "蓝" || t == "b" || t == "blue") return "blue";
    if (t == "紫" || t == "p" || t == "purple") return "purple";
    if (t == "黑" || t == "k" || t == "black") return "black";
    if (t == "白" || t == "w" || t == "white") return "white";
    if (t == "灰" || t == "gy" || t == "gray" || t == "grey") return "gray";
    if (t == "未知" || t == "u" || t == "unknown") return "unknown";
    return t.empty() ? std::string() : t;
}

inline std::string colorLabelOf(const std::string& code) {
    if (code == "red") return "红";
    if (code == "orange") return "橙";
    if (code == "yellow") return "黄";
    if (code == "green") return "绿";
    if (code == "cyan") return "青";
    if (code == "blue") return "蓝";
    if (code == "purple") return "紫";
    if (code == "black") return "黑";
    if (code == "white") return "白";
    if (code == "gray") return "灰";
    return "未知";
}

inline std::string colorShortCode(const std::string& code) {
    if (code == "red") return "R";
    if (code == "orange") return "O";
    if (code == "yellow") return "Y";
    if (code == "green") return "G";
    if (code == "cyan") return "C";
    if (code == "blue") return "B";
    if (code == "purple") return "P";
    if (code == "black") return "K";
    if (code == "white") return "W";
    if (code == "gray") return "GY";
    // 自定义颜色用代码前两个字符，避免画面上出现 "?"。
    if (!code.empty()) {
        std::string s = code.substr(0, 2);
        for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        return s;
    }
    return "?";
}

struct CustomColorRange {
    std::string code;
    std::string label;
    int hMin = 0, hMax = 180;
    int sMin = 0, sMax = 255;
    int vMin = 0, vMax = 255;
};

inline bool parseCustomColors(const std::string& raw,
                              std::vector<CustomColorRange>& out) {
    out.clear();
    if (raw.empty()) return true;
    try {
        const json arr = json::parse(raw);
        if (!arr.is_array()) return false;
        for (const auto& o : arr) {
            if (!o.is_object()) continue;
            CustomColorRange c;
            c.code = o.value("code", std::string());
            c.label = o.value("label", c.code);
            c.hMin = std::clamp(o.value("hMin", 0), 0, 180);
            c.hMax = std::clamp(o.value("hMax", 180), 0, 180);
            c.sMin = std::clamp(o.value("sMin", 0), 0, 255);
            c.sMax = std::clamp(o.value("sMax", 255), 0, 255);
            c.vMin = std::clamp(o.value("vMin", 0), 0, 255);
            c.vMax = std::clamp(o.value("vMax", 255), 0, 255);
            if (c.code.empty()) c.code = c.label.empty() ? "custom" : c.label;
            if (c.label.empty()) c.label = c.code;
            out.push_back(std::move(c));
        }
        return true;
    } catch (...) {
        return false;
    }
}

inline ColorGuess classifyCustomHsv(double h, double s, double v,
                                    const std::vector<CustomColorRange>& colors) {
    const CustomColorRange* best = nullptr;
    double bestConf = -1.0;
    for (const auto& c : colors) {
        if (s < c.sMin || s > c.sMax || v < c.vMin || v > c.vMax) continue;
        const bool hueIn = c.hMin <= c.hMax
            ? (h >= c.hMin && h <= c.hMax)
            : (h >= c.hMin || h <= c.hMax);
        if (!hueIn) continue;
        double center = 0.0, half = 90.0;
        if (c.hMin <= c.hMax) {
            center = (c.hMin + c.hMax) * 0.5;
            half = std::max(0.5, (c.hMax - c.hMin) * 0.5);
        } else {
            center = std::fmod(c.hMin + (180.0 - c.hMin + c.hMax) * 0.5, 180.0);
            half = std::max(0.5, (180.0 - c.hMin + c.hMax) * 0.5);
        }
        const double hd = hueDistance(h, center);
        const double conf = c.hMin == 0 && c.hMax == 180
            ? 1.0 : std::clamp(1.0 - hd / half, 0.0, 1.0);
        if (conf > bestConf) {
            bestConf = conf;
            best = &c;
        }
    }
    if (!best) return {"unknown", "未知", 0.0};
    return {best->code, best->label, bestConf};
}

inline void replaceAll(std::string& s, const std::string& from, const std::string& to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

inline std::vector<std::string> splitSequence(const std::string& text) {
    // 先把全角逗号/分号归一成 ASCII，避免按字节遍历时把多字节分隔符
    // 当成普通字符拼进颜色名。
    std::string src = text;
    replaceAll(src, "，", ",");
    replaceAll(src, "；", ";");
    std::vector<std::string> out;
    std::string cur;
    for (char c : src) {
        const bool sep = c == ',' || c == ';' ||
                         std::isspace(static_cast<unsigned char>(c));
        if (sep) {
            const std::string t = normalizeColorToken(cur);
            if (!t.empty()) out.push_back(t);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    const std::string t = normalizeColorToken(cur);
    if (!t.empty()) out.push_back(t);
    return out;
}

class ColorSequenceOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"color_sequence", "线序检测", "识别",
                        {hiddenRoisParam(),
                         mkInt("roiX", "ROI X %", 0, 99, 0),
                         mkInt("roiY", "ROI Y %", 0, 99, 0),
                         mkInt("roiW", "ROI 宽 %", 1, 100, 100),
                         mkInt("roiH", "ROI 高 %", 1, 100, 100),
                         mkEnum("orientation", "排序方向",
                                {"leftToRight", "rightToLeft", "topToBottom",
                                 "bottomToTop"}, "leftToRight", true),
                         mkStr("expectedSequence", "期望颜色序列",
                               "红,绿,蓝,黄,黑,白", true),
                         mkInt("minArea", "最小线芯面积 px", 1, 1000000, 100),
                         mkInt("maxArea", "最大线芯面积 px（0=不限）", 0, 10000000, 0),
                         mkInt("maxCount", "最大线芯数", 1, 256, 16),
                         mkFloat("bgTolerance", "背景容差", 1.0, 255.0, 25.0, 1.0),
                         mkInt("openSize", "形态学尺寸", 0, 31, 3),
                         mkFloat("minConfidence", "颜色置信度下限", 0.0, 1.0, 0.4, 0.01),
                         mkEnum("colorMode", "颜色模式", {"preset", "custom"}, "preset", true),
                         mkStr("customColors", "自定义颜色 JSON",
                               "[{\"code\":\"brown\",\"label\":\"棕\",\"hMin\":10,\"hMax\":20,\"sMin\":80,\"sMax\":255,\"vMin\":40,\"vMax\":200}]"),
                         mkBool("judgeEnable", "启用序列判定", true),
                         mkBool("draw", "绘制", true)}};
        return i;
    }

    void setParams(const json& p) override {
        roisRaw_ = pStr(p, "rois", "");
        roiX_ = pInt(p, "roiX", 0, 0, 99);
        roiY_ = pInt(p, "roiY", 0, 0, 99);
        roiW_ = pInt(p, "roiW", 100, 1, 100);
        roiH_ = pInt(p, "roiH", 100, 1, 100);
        orientation_ = pStr(p, "orientation", "leftToRight");
        expectedRaw_ = pStr(p, "expectedSequence", "红,绿,蓝,黄,黑,白");
        minArea_ = pInt(p, "minArea", 100, 1, 1000000);
        maxArea_ = pInt(p, "maxArea", 0, 0, 10000000);
        maxCount_ = pInt(p, "maxCount", 16, 1, 256);
        bgTolerance_ = pNum(p, "bgTolerance", 25.0, 1.0, 255.0);
        openSize_ = oddInt(pInt(p, "openSize", 3, 0, 31), 1, 31);
        minConfidence_ = pNum(p, "minConfidence", 0.4, 0.0, 1.0);
        colorMode_ = pStr(p, "colorMode", "preset");
        customRaw_ = pStr(p, "customColors", "");
        judgeEnable_ = pBool(p, "judgeEnable", true);
        draw_ = pBool(p, "draw", true);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        std::vector<CustomColorRange> customColors;
        const bool customMode = colorMode_ == "custom";
        const bool customParsed = !customMode || parseCustomColors(customRaw_, customColors);
        const bool useCustom = customMode && customParsed && !customColors.empty();
        if (customMode && !useCustom)
            stats["customColorWarning"] = "自定义颜色为空或 JSON 非法，已回退预设颜色";
        stats["colorMode"] = useCustom ? "custom" : "preset";
        stats["customColorCount"] = static_cast<int>(customColors.size());

        const RoiSet set = resolveRoiSet(in, roisRaw_, roiX_, roiY_, roiW_, roiH_);
        cv::Mat bgr = asBGR(in);
        cv::Mat hsv, lab;
        cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
        cv::cvtColor(bgr, lab, cv::COLOR_BGR2Lab);

        struct Item {
            std::string code;
            std::string label;
            double confidence = 0.0;
            double h = 0, s = 0, v = 0;
            cv::Rect box;
            cv::Point2f center;
            int area = 0;
        };
        std::vector<Item> items;

        for (const cv::Rect& roi : set.boxes) {
            if (roi.width < 2 || roi.height < 2) continue;
            const cv::Mat bgrRoi = bgr(roi);
            const cv::Mat hsvRoi = hsv(roi);
            const cv::Mat labRoi = lab(roi);
            cv::Mat valid = exclusionMask(bgrRoi.size(), roi, set.masks);

            // 背景颜色：优先取 ROI 边框上的有效像素；不足时退回 ROI 均值。
            cv::Vec3f bg(0, 0, 0);
            int bgCount = 0;
            const int border = std::min(3, std::min(roi.width, roi.height));
            for (int y = 0; y < labRoi.rows; ++y) {
                for (int x = 0; x < labRoi.cols; ++x) {
                    const bool onBorder = x < border || y < border ||
                                          x >= labRoi.cols - border ||
                                          y >= labRoi.rows - border;
                    if (!onBorder || valid.at<uchar>(y, x) == 0) continue;
                    const cv::Vec3b p = labRoi.at<cv::Vec3b>(y, x);
                    bg[0] += p[0]; bg[1] += p[1]; bg[2] += p[2];
                    ++bgCount;
                }
            }
            if (bgCount > 0) bg *= (1.0f / static_cast<float>(bgCount));
            else {
                const cv::Scalar m = cv::mean(labRoi, valid);
                bg = cv::Vec3f(static_cast<float>(m[0]), static_cast<float>(m[1]),
                               static_cast<float>(m[2]));
            }

            cv::Mat diff, diffF;
            cv::absdiff(labRoi, cv::Scalar(bg[0], bg[1], bg[2]), diff);
            diff.convertTo(diffF, CV_32F);
            std::vector<cv::Mat> ch;
            cv::split(diffF, ch);
            cv::Mat mag01, mag;
            cv::magnitude(ch[0], ch[1], mag01);
            cv::magnitude(mag01, ch[2], mag);
            cv::Mat fg;
            cv::threshold(mag, fg, bgTolerance_, 255, cv::THRESH_BINARY);
            fg.convertTo(fg, CV_8U);
            cv::bitwise_and(fg, valid, fg);

            if (openSize_ > 1) {
                const cv::Mat kernel = cv::getStructuringElement(
                    cv::MORPH_ELLIPSE, cv::Size(openSize_, openSize_));
                cv::morphologyEx(fg, fg, cv::MORPH_OPEN, kernel);
                cv::morphologyEx(fg, fg, cv::MORPH_CLOSE, kernel);
            }

            cv::Mat labels, compStats, centroids;
            const int n = cv::connectedComponentsWithStats(fg, labels, compStats, centroids, 8, CV_32S);
            for (int k = 1; k < n; ++k) {
                const int area = compStats.at<int>(k, cv::CC_STAT_AREA);
                if (area < minArea_) continue;
                if (maxArea_ > 0 && area > maxArea_) continue;
                const int bx = compStats.at<int>(k, cv::CC_STAT_LEFT);
                const int by = compStats.at<int>(k, cv::CC_STAT_TOP);
                const int bw = compStats.at<int>(k, cv::CC_STAT_WIDTH);
                const int bh = compStats.at<int>(k, cv::CC_STAT_HEIGHT);
                if (bw < 2 || bh < 2) continue;

                cv::Mat compMask = labels == k;
                const cv::Scalar m = cv::mean(hsvRoi, compMask);
                ColorGuess g = useCustom
                    ? classifyCustomHsv(m[0], m[1], m[2], customColors)
                    : classifyHsvColor(m[0], m[1], m[2]);
                if (g.confidence < minConfidence_) {
                    g.code = "unknown";
                    g.label = "未知";
                }
                Item it;
                it.code = g.code;
                it.label = g.label;
                it.confidence = g.confidence;
                it.h = m[0]; it.s = m[1]; it.v = m[2];
                it.box = cv::Rect(roi.x + bx, roi.y + by, bw, bh);
                it.center = cv::Point2f(roi.x + static_cast<float>(centroids.at<double>(k, 0)),
                                        roi.y + static_cast<float>(centroids.at<double>(k, 1)));
                it.area = area;
                items.push_back(std::move(it));
            }
        }

        // 多个 ROI 重叠时去重：同色且框重叠超过 60% 只保留一个。
        std::vector<Item> merged;
        for (const auto& it : items) {
            bool duplicate = false;
            for (const auto& m : merged) {
                if (m.code != it.code) continue;
                const cv::Rect inter = m.box & it.box;
                const int iArea = inter.width > 0 && inter.height > 0
                                      ? inter.width * inter.height : 0;
                const int minA = std::min(m.box.width * m.box.height,
                                          it.box.width * it.box.height);
                if (minA > 0 && static_cast<double>(iArea) / minA > 0.6) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) merged.push_back(it);
        }
        items = std::move(merged);

        const bool leftToRight = orientation_ == "leftToRight";
        const bool rightToLeft = orientation_ == "rightToLeft";
        const bool topToBottom = orientation_ == "topToBottom";
        std::sort(items.begin(), items.end(), [&](const Item& a, const Item& b) {
            if (leftToRight) return a.center.x < b.center.x;
            if (rightToLeft) return a.center.x > b.center.x;
            if (topToBottom) return a.center.y < b.center.y;
            return a.center.y > b.center.y;
        });
        const int detectedCount = static_cast<int>(items.size());
        if (static_cast<int>(items.size()) > maxCount_) items.resize(static_cast<size_t>(maxCount_));

        std::vector<std::string> expected = splitSequence(expectedRaw_);
        if (useCustom) {
            auto customCodeOf = [&](const std::string& token) -> std::string {
                const std::string t = lowerAscii(trimToken(token));
                for (const auto& c : customColors) {
                    if (t == lowerAscii(c.code) || t == lowerAscii(c.label))
                        return c.code;
                }
                return token;
            };
            for (auto& e : expected) e = customCodeOf(e);
        }
        auto labelFor = [&](const std::string& code) -> std::string {
            for (const auto& c : customColors)
                if (c.code == code) return c.label;
            return colorLabelOf(code);
        };
        std::vector<std::string> actualCodes;
        actualCodes.reserve(items.size());
        for (const auto& it : items) actualCodes.push_back(it.code);

        int mismatchCount = 0;
        int firstMismatch = -1;
        const int cmpN = std::max(static_cast<int>(actualCodes.size()),
                                  static_cast<int>(expected.size()));
        for (int i = 0; i < cmpN; ++i) {
            const std::string a = i < static_cast<int>(actualCodes.size())
                                      ? actualCodes[static_cast<size_t>(i)] : std::string();
            const std::string e = i < static_cast<int>(expected.size())
                                      ? expected[static_cast<size_t>(i)] : std::string();
            if (a != e) {
                ++mismatchCount;
                if (firstMismatch < 0) firstMismatch = i;
            }
        }
        const bool match = expected.empty() || (actualCodes == expected);
        const int missing = std::max(0, static_cast<int>(expected.size()) -
                                           static_cast<int>(actualCodes.size()));
        const int extra = std::max(0, static_cast<int>(actualCodes.size()) -
                                         static_cast<int>(expected.size()));

        json itemArr = json::array();
        std::string seqText;
        json seqCodes = json::array();
        for (size_t i = 0; i < items.size(); ++i) {
            const Item& it = items[i];
            const std::string exp = i < expected.size() ? expected[i] : std::string();
            const bool ok = exp.empty() ? true : (it.code == exp);
            if (!seqText.empty()) seqText += ",";
            seqText += it.label;
            seqCodes.push_back(it.code);
            itemArr.push_back({
                {"index", static_cast<int>(i)},
                {"code", it.code},
                {"color", it.label},
                {"confidence", it.confidence},
                {"h", it.h}, {"s", it.s}, {"v", it.v},
                {"x", it.box.x}, {"y", it.box.y},
                {"w", it.box.width}, {"hBox", it.box.height},
                {"area", it.area},
                {"centerX", it.center.x}, {"centerY", it.center.y},
                {"expectedCode", exp},
                {"expectedColor", exp.empty() ? std::string() : labelFor(exp)},
                {"ok", ok}
            });
        }

        stats["sequence"] = seqText;
        stats["sequenceCodes"] = std::move(seqCodes);
        stats["expected"] = expectedRaw_;
        stats["expectedCodes"] = expected;
        stats["count"] = static_cast<int>(items.size());
        stats["match"] = match;
        stats["firstMismatch"] = firstMismatch;
        stats["mismatchCount"] = mismatchCount;
        stats["missingCount"] = missing;
        stats["extraCount"] = extra;
        stats["truncated"] = detectedCount > maxCount_;
        stats["detectedCount"] = detectedCount;
        stats["items"] = std::move(itemArr);
        stats["roiCount"] = static_cast<int>(set.boxes.size());
        stats["maskCount"] = static_cast<int>(set.masks.size());
        stats["orientation"] = orientation_;

        const bool ok = judgeEnable_ ? match : true;
        stats["judgeEnabled"] = judgeEnable_;
        stats["judgeField"] = "match";
        stats["judgeValue"] = match ? 1.0 : 0.0;
        stats["judgeReason"] = expected.empty()
            ? "未配置期望序列"
            : (match ? "颜色序列一致" :
               "第 " + std::to_string(firstMismatch >= 0 ? firstMismatch + 1 : 1) +
               " 位不匹配，缺失 " + std::to_string(missing) +
               "，多余 " + std::to_string(extra));
        stats["ok"] = ok;
        stats["hit"] = ok;

        if (!draw_) {
            out = in;
            return;
        }
        cv::Mat canvas = bgr;
        for (const auto& item : stats["items"]) {
            const bool good = item.value("ok", true);
            const cv::Scalar color = good ? cv::Scalar(0, 220, 120)
                                          : cv::Scalar(60, 60, 255);
            cv::rectangle(canvas,
                          cv::Rect(item.value("x", 0), item.value("y", 0),
                                   item.value("w", 1), item.value("hBox", 1)),
                          color, 1, cv::LINE_AA);
            const std::string code = colorShortCode(item.value("code", std::string()));
            const std::string text = "#" + std::to_string(item.value("index", 0) + 1) + " " + code;
            drawTag(canvas, cv::Point(item.value("x", 0),
                                      std::max(12, item.value("y", 0) - 4)),
                    text, color, 0.45);
        }
        std::string seqDraw;
        for (size_t i = 0; i < items.size(); ++i) {
            if (!seqDraw.empty()) seqDraw += "-";
            seqDraw += colorShortCode(items[i].code);
        }
        const std::string head = "SEQ " + seqDraw + (match ? "  OK" : "  NG");
        drawTag(canvas, cv::Point(12, 20), head,
                match ? cv::Scalar(0, 230, 120) : cv::Scalar(60, 60, 255), 0.55);
        out = canvas;
    }

private:
    std::string roisRaw_;
    int roiX_ = 0, roiY_ = 0, roiW_ = 100, roiH_ = 100;
    std::string orientation_ = "leftToRight";
    std::string expectedRaw_ = "红,绿,蓝,黄,黑,白";
    std::string colorMode_ = "preset", customRaw_;
    int minArea_ = 100, maxArea_ = 0, maxCount_ = 16, openSize_ = 3;
    double bgTolerance_ = 25.0, minConfidence_ = 0.4;
    bool judgeEnable_ = true, draw_ = true;
};

inline void registerRecognitionOps(Registry& r) {
    r.add("color_sequence", [] { return std::make_unique<ColorSequenceOp>(); });
}

} // namespace ops
