#pragma once
#include <opencv2/opencv.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

using json = nlohmann::json;

// ---------- 参数与算子描述 ----------
struct ParamDef {
    std::string key;
    std::string label;
    std::string type;      // int | float | bool | enum | string
    std::string control;   // slider | number | select | switch
    bool primary = false;  // true = 显示在节点卡片上
    double min = 0.0;
    double max = 0.0;
    double step = 1.0;
    bool odd = false;      // 必须为奇数（高斯核等）
    bool hidden = false;   // 不渲染到参数面板（内部结构化配置，如 roiShapes）
    std::string assetKind; // type=asset 时限定资产角色：template / mask / roiMask
    json options = json::array();
    json def = nullptr;
};

struct OpInfo {
    std::string op;
    std::string title;
    std::string category;
    std::vector<ParamDef> params;
};

struct FrameResult {
    cv::Mat image;
    json findings = json::array();
    json stats = json::object();
};

// ---------- 节点基类 ----------
class Node {
public:
    virtual ~Node() = default;
    virtual const OpInfo& info() const = 0;
    virtual void setParams(const json& params) = 0;
    virtual void apply(const cv::Mat& in, cv::Mat& out, json& stats) = 0;

    // 输入路数：1 = 单图（默认），2 = 双图合流
    // 双输入节点只实现 apply2，单输入节点完全不用改
    virtual int inputCount() const { return 1; }
    virtual void apply2(const cv::Mat& a, const cv::Mat& b, cv::Mat& out, json& stats) {
        apply(a, out, stats);   // 默认退化：忽略第二路
    }

    // 带管线上下文的执行入口：轮廓匹配写入位姿，位置修正等节点读取。
    // 默认实现完全兼容旧算子，只有需要跨节点结果的算子才覆盖。
    virtual void applyCtx(const cv::Mat& in, cv::Mat& out, json& stats, json& /*ctx*/) {
        apply(in, out, stats);
    }
    virtual void apply2Ctx(const cv::Mat& a, const cv::Mat& b, cv::Mat& out, json& stats,
                           json& /*ctx*/) {
        apply2(a, b, out, stats);
    }

    std::string nodeId;   // 由 Pipeline::compile 写入
    double lastMs = 0.0;
    bool disabled = false;
};

// ---------- 参数取值助手（带默认值与钳制） ----------
inline int pInt(const json& p, const char* key, int def, int lo = INT_MIN, int hi = INT_MAX) {
    int v = def;
    if (p.is_object() && p.contains(key) && p[key].is_number_integer())
        v = p[key].get<int>();
    return std::clamp(v, lo, hi);
}

inline double pNum(const json& p, const char* key, double def, double lo = -1e18, double hi = 1e18) {
    double v = def;
    if (p.is_object() && p.contains(key) && p[key].is_number())
        v = p[key].get<double>();
    return std::clamp(v, lo, hi);
}

inline bool pBool(const json& p, const char* key, bool def) {
    if (p.is_object() && p.contains(key) && p[key].is_boolean())
        return p[key].get<bool>();
    return def;
}

inline std::string pStr(const json& p, const char* key, const std::string& def) {
    if (p.is_object() && p.contains(key) && p[key].is_string())
        return p[key].get<std::string>();
    return def;
}

// 奇数钳制：越界先夹紧，偶数自动修正；<=0 原样返回 0，
// 让 "0 = 禁用该步骤" 的语义（复合算子里的可选高斯/开闭）不被误改成 1
inline int oddInt(int v, int lo, int hi) {
    if (v <= 0) return 0;
    v = std::clamp(v, lo, hi);
    if (v % 2 == 0) {
        if (v + 1 <= hi) v += 1;
        else v -= 1;
    }
    return std::max(v, 1);
}

// ---------- Schema 序列化 ----------
inline json schemaOf(const OpInfo& info) {
    json j;
    j["op"] = info.op;
    j["title"] = info.title;
    j["category"] = info.category;
    j["params"] = json::array();
    for (const auto& p : info.params) {
        json o;
        o["key"] = p.key;
        o["label"] = p.label;
        o["type"] = p.type;
        o["control"] = p.control;
        o["primary"] = p.primary;
        if (p.hidden) o["hidden"] = true;
        if (!p.assetKind.empty()) o["assetKind"] = p.assetKind;
        if (p.type == "int" || p.type == "float") {
            o["min"] = p.min;
            o["max"] = p.max;
            o["step"] = p.step;
            if (p.odd) o["odd"] = true;
        }
        if (p.type == "enum") o["options"] = p.options;
        o["default"] = p.def;
        j["params"].push_back(std::move(o));
    }
    return j;
}

// ---------- 算子注册表 ----------
class Registry {
public:
    static Registry& instance() {
        static Registry r;
        return r;
    }

    void add(const std::string& op, std::function<std::unique_ptr<Node>()> factory) {
        if (factories_.count(op)) return;
        factories_[op] = std::move(factory);
        order_.push_back(op);
    }

    std::unique_ptr<Node> create(const std::string& op) const {
        auto it = factories_.find(op);
        if (it == factories_.end()) return nullptr;
        return it->second();
    }

    json describe() const {
        json arr = json::array();
        for (const auto& op : order_) {
            auto node = create(op);
            if (!node) continue;
            json j = schemaOf(node->info());
            j["inputCount"] = node->inputCount();   // 前端据此渲染 1 或 2 个输入口
            arr.push_back(std::move(j));
        }
        return arr;
    }

private:
    std::unordered_map<std::string, std::function<std::unique_ptr<Node>()>> factories_;
    std::vector<std::string> order_;
};
