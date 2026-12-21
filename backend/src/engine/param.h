#pragma once
#include "node.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

// 算子实现共用的参数构造与通道处理助手。
// 所有分组算子文件（ops_color.h / ops_filter.h ...）都从这里取工具，避免各自重复定义。
namespace ops {

// ---------- Base64 / PNG（模型缩略图、项目导出） ----------
inline std::string base64Encode(const std::vector<uchar>& data) {
    static const char tbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((data.size() + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 3 <= data.size(); i += 3) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                           (static_cast<uint32_t>(data[i + 1]) << 8) |
                           static_cast<uint32_t>(data[i + 2]);
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back(tbl[(v >> 6) & 63]);
        out.push_back(tbl[v & 63]);
    }
    const size_t rem = data.size() - i;
    if (rem == 1) {
        const uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.append("==");
    } else if (rem == 2) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                           (static_cast<uint32_t>(data[i + 1]) << 8);
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back(tbl[(v >> 6) & 63]);
        out.push_back('=');
    }
    return out;
}

inline int base64Value(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

inline std::vector<uchar> base64Decode(const std::string& s) {
    std::vector<uchar> out;
    out.reserve(s.size() * 3 / 4);
    uint32_t val = 0;
    int bits = 0;
    for (unsigned char c : s) {
        if (c == '=') break;
        const int d = base64Value(c);
        if (d < 0) continue;
        val = (val << 6) | static_cast<uint32_t>(d);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uchar>((val >> bits) & 0xFF));
        }
    }
    return out;
}

// PNG 编码为 base64；maxSide>0 时先等比缩放到该边长以内（模型缩略图）。
inline std::string pngBase64(const cv::Mat& img, int maxSide = 0) {
    if (img.empty()) return "";
    cv::Mat m = img;
    if (maxSide > 0 && std::max(m.cols, m.rows) > maxSide) {
        const double s = static_cast<double>(maxSide) / std::max(m.cols, m.rows);
        cv::resize(m, m, cv::Size(), s, s, cv::INTER_AREA);
    }
    std::vector<uchar> buf;
    const std::vector<int> prm = {cv::IMWRITE_PNG_COMPRESSION, 6};
    if (!cv::imencode(".png", m, buf, prm) || buf.empty()) return "";
    return base64Encode(buf);
}

inline cv::Mat decodePngBase64(const std::string& b64) {
    const std::vector<uchar> buf = base64Decode(b64);
    if (buf.empty()) return {};
    return cv::imdecode(buf, cv::IMREAD_COLOR);
}

// ---------- 参数构造助手 ----------
inline ParamDef mkInt(const char* key, const char* label, int min, int max, int def,
                     const char* type = "int", const char* control = "slider",
                     bool primary = false, bool odd = false) {
    ParamDef d;
    d.key = key; d.label = label; d.type = type; d.control = control;
    d.min = min; d.max = max; d.step = 1; d.def = def;
    d.primary = primary; d.odd = odd;
    return d;
}

inline ParamDef mkFloat(const char* key, const char* label, double min, double max, double def,
                       double step = 0.1, bool primary = false) {
    ParamDef d;
    d.key = key; d.label = label; d.type = "float"; d.control = "slider";
    d.min = min; d.max = max; d.step = step; d.def = def; d.primary = primary;
    return d;
}

inline ParamDef mkEnum(const char* key, const char* label, std::vector<std::string> opts,
                      const char* def, bool primary = false) {
    ParamDef d;
    d.key = key; d.label = label; d.type = "enum"; d.control = "select";
    d.options = json::array();
    for (auto& o : opts) d.options.push_back(o);
    d.def = def; d.primary = primary;
    return d;
}

inline ParamDef mkBool(const char* key, const char* label, bool def) {
    ParamDef d;
    d.key = key; d.label = label; d.type = "bool"; d.control = "switch";
    d.def = def;
    return d;
}

inline ParamDef mkStr(const char* key, const char* label, const std::string& def,
                      bool primary = false) {
    ParamDef d;
    d.key = key; d.label = label; d.type = "string"; d.control = "input";
    d.def = def;
    d.primary = primary;
    return d;
}

// 模型下拉：type=model 由前端从模型库拉取选项（value 为模型 id）
inline ParamDef mkModel(const char* key, const char* label, bool primary = true) {
    ParamDef d;
    d.key = key; d.label = label; d.type = "model"; d.control = "select";
    d.def = "";
    d.primary = primary;
    return d;
}

// ---------- 通道助手（均为浅拷贝，不复制像素） ----------

// 任意通道 → 单通道灰度
inline cv::Mat asGray(const cv::Mat& in) {
    if (in.channels() == 1) return in;
    cv::Mat g;
    if (in.channels() == 4) cv::cvtColor(in, g, cv::COLOR_BGRA2GRAY);
    else cv::cvtColor(in, g, cv::COLOR_BGR2GRAY);
    return g;
}

// 任意通道 → 三通道 BGR（返回独立副本，可安全在上面绘制标注）
inline cv::Mat asBGR(const cv::Mat& in) {
    if (in.channels() == 3) return in.clone();
    cv::Mat c;
    if (in.channels() == 4) cv::cvtColor(in, c, cv::COLOR_BGRA2BGR);
    else cv::cvtColor(in, c, cv::COLOR_GRAY2BGR);
    return c;
}

// 数字转定长字符串，用于在画面上标注分数/面积等
inline std::string fmtNum(double v, int prec = 1) {
    std::ostringstream oss;
    oss.setf(std::ios::fixed);
    oss.precision(prec);
    oss << v;
    return oss.str();
}

// 在画面上写一行标注文字，自动避免超出上边界
inline void drawTag(cv::Mat& canvas, cv::Point org, const std::string& text,
                    cv::Scalar color = cv::Scalar(0, 220, 120), double scale = 0.5) {
    if (canvas.empty() || canvas.channels() != 3) return;
    org.y = std::max(12, org.y);
    org.x = std::clamp(org.x, 0, std::max(0, canvas.cols - 1));
    cv::putText(canvas, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, color, 1, cv::LINE_AA);
}

// 统一的高亮色（BGR：青绿），与模板匹配节点保持一致
inline cv::Scalar accentColor() { return cv::Scalar(0, 220, 120); }

// 单链下没有外部掩码输入，用阈值自动生成
inline cv::Mat autoMask(const cv::Mat& gray, const std::string& mode, bool invert = false) {
    cv::Mat mask;
    if (mode == "bright") cv::threshold(gray, mask, 200, 255, cv::THRESH_BINARY);
    else if (mode == "dark") cv::threshold(gray, mask, 55, 255, cv::THRESH_BINARY_INV);
    else cv::threshold(gray, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    if (invert) cv::bitwise_not(mask, mask);
    return mask;
}

} // namespace ops
