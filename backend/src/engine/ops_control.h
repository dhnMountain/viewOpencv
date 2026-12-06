#pragma once
#include "param.h"

#include <boost/asio/connect.hpp>
#include <boost/asio/io_context.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/version.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>

namespace ops {

// ==================== 条件判定（对齐 VM 的条件检测/逻辑工具） ====================
//
// 输入：上一节点的图像（透传）
// 读取：ctx["results"][source] 中的统计字段
// 输出：stats.ok / value / source / field / reason
//
// source 留空时读取上一个执行节点的结果（ctx.lastResultNode）。
// field 支持点路径和数组下标，如 count、areaMM2、items[0].score。
class ConditionOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i = [] {
            OpInfo x{"condition", "条件判定", "逻辑",
                     {mkStr("source", "数据源节点（留空=上一节点）", "", false),
                      mkStr("field", "结果字段", "ok", false),
                      mkEnum("op", "判定方式",
                             {"gt", "ge", "lt", "le", "between", "equals",
                              "notEquals", "regex", "contains", "expectedCount"},
                             "gt", true),
                      mkFloat("low", "下限 / 期望值", -1e9, 1e9, 0.0, 0.1, true),
                      mkFloat("high", "上限（between 用）", -1e9, 1e9, 0.0, 0.1),
                      mkStr("text", "期望文本 / 正则", "", false),
                      mkBool("draw", "绘制结果", true)}};
            // 条件阈值范围达 ±1e9，用滑块时手柄会贴在左端并与标签重叠；
            // 节点卡片改用数值输入框，参数面板本来也是输入框。
            for (auto& p : x.params)
                if (p.key == "low" || p.key == "high") p.control = "number";
            return x;
        }();
        return i;
    }

    void setParams(const json& p) override {
        source_ = pStr(p, "source", "");
        field_ = pStr(p, "field", "ok");
        op_ = pStr(p, "op", "gt");
        low_ = pNum(p, "low", 0.0, -1e9, 1e9);
        high_ = pNum(p, "high", 0.0, -1e9, 1e9);
        text_ = pStr(p, "text", "");
        draw_ = pBool(p, "draw", true);
    }

    // Node 基类的纯虚入口：独立调用时没有上游结果，条件会按“字段不存在”返回 NG。
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        json ctx = json::object();
        applyCtx(in, out, stats, ctx);
    }

    void applyCtx(const cv::Mat& in, cv::Mat& out, json& stats, json& ctx) override {
        std::string source = source_;
        if (source.empty() && ctx.contains("lastResultNode") &&
            ctx["lastResultNode"].is_string())
            source = ctx["lastResultNode"].get<std::string>();

        json value;
        bool found = false;
        if (!source.empty() && ctx.contains("results") && ctx["results"].is_object() &&
            ctx["results"].contains(source)) {
            found = resolveField(ctx["results"][source], field_, value);
        } else if (source.empty() && ctx.contains("lastResult") && ctx["lastResult"].is_object()) {
            found = resolveField(ctx["lastResult"], field_, value);
        }

        bool ok = false;
        std::string reason;
        if (!found) {
            reason = "字段不存在: " + (source.empty() ? std::string("<last>") : source) +
                     "." + field_;
        } else {
            evaluate(value, ok, reason);
        }
        stats["source"] = source;
        stats["field"] = field_;
        stats["op"] = op_;
        stats["ok"] = ok;
        stats["hit"] = ok;
        stats["reason"] = reason;
        if (found) stats["value"] = value;

        out = draw_ ? drawResult(in, ok, reason) : in;
    }

private:
    static bool resolveField(const json& root, const std::string& path, json& out) {
        if (path.empty()) {
            out = root;
            return true;
        }
        const json* cur = &root;
        std::string p = path;
        if (p.rfind("stats.", 0) == 0) p = p.substr(6);
        std::stringstream ss(p);
        std::string token;
        while (std::getline(ss, token, '.')) {
            size_t lb = token.find('[');
            const std::string key = lb == std::string::npos ? token : token.substr(0, lb);
            if (!key.empty()) {
                if (!cur->is_object() || !cur->contains(key)) return false;
                cur = &(*cur)[key];
            }
            size_t pos = lb;
            while (pos != std::string::npos) {
                const size_t close = token.find(']', pos);
                if (close == std::string::npos) return false;
                int idx = 0;
                try {
                    idx = std::stoi(token.substr(pos + 1, close - pos - 1));
                } catch (...) {
                    return false;
                }
                if (!cur->is_array() || idx < 0 || idx >= static_cast<int>(cur->size()))
                    return false;
                cur = &(*cur)[idx];
                pos = token.find('[', close + 1);
            }
        }
        out = *cur;
        return true;
    }

    static bool asNumber(const json& v, double& out) {
        if (v.is_number()) {
            out = v.get<double>();
            return true;
        }
        if (v.is_boolean()) {
            out = v.get<bool>() ? 1.0 : 0.0;
            return true;
        }
        if (v.is_string()) {
            try {
                size_t used = 0;
                out = std::stod(v.get<std::string>(), &used);
                return used > 0;
            } catch (...) {
                return false;
            }
        }
        return false;
    }

    void evaluate(const json& value, bool& ok, std::string& reason) const {
        const bool isEquality = op_ == "equals" || op_ == "notEquals";
        if (isEquality && (value.is_string() || !text_.empty())) {
            const std::string s = value.is_string() ? value.get<std::string>() : value.dump();
            const bool eq = s == text_;
            ok = op_ == "equals" ? eq : !eq;
            reason = std::string(op_ == "equals" ? "期望 " : "不得为 ") + text_;
            return;
        }
        if (op_ == "regex" || op_ == "contains") {
            const std::string s = value.is_string() ? value.get<std::string>() : value.dump();
            if (op_ == "contains") {
                ok = s.find(text_) != std::string::npos;
                reason = std::string("包含 ") + text_;
                return;
            }
            try {
                ok = std::regex_search(s, std::regex(text_));
                reason = std::string("匹配 /") + text_ + "/";
            } catch (const std::regex_error& e) {
                ok = false;
                reason = std::string("正则非法: ") + e.what();
            }
            return;
        }

        double v = 0.0;
        if (!asNumber(value, v)) {
            ok = false;
            reason = "结果不是数值";
            return;
        }
        if (op_ == "gt") {
            ok = v > low_;
            reason = "> " + fmt(low_);
        } else if (op_ == "ge") {
            ok = v >= low_;
            reason = ">= " + fmt(low_);
        } else if (op_ == "lt") {
            ok = v < low_;
            reason = "< " + fmt(low_);
        } else if (op_ == "le") {
            ok = v <= low_;
            reason = "<= " + fmt(low_);
        } else if (op_ == "between") {
            const double lo = std::min(low_, high_);
            const double hi = std::max(low_, high_);
            ok = v >= lo && v <= hi;
            reason = fmt(lo) + " ~ " + fmt(hi);
        } else if (op_ == "equals" || op_ == "notEquals") {
            const bool eq = std::fabs(v - low_) <= 1e-9;
            ok = op_ == "equals" ? eq : !eq;
            reason = std::string(op_ == "equals" ? "== " : "!= ") + fmt(low_);
        } else if (op_ == "expectedCount") {
            ok = std::fabs(v - low_) <= 1e-9;
            reason = "数量 == " + fmt(low_);
        } else {
            reason = "未知判定方式: " + op_;
        }
    }

    static std::string fmt(double v) {
        std::ostringstream oss;
        oss.precision(6);
        oss << v;
        return oss.str();
    }

    static cv::Mat drawResult(const cv::Mat& in, bool ok, const std::string& reason) {
        cv::Mat canvas = asBGR(in);
        const cv::Scalar color = ok ? cv::Scalar(60, 200, 80) : cv::Scalar(40, 40, 230);
        const std::string label = ok ? "OK" : "NG";
        const int h = std::max(22, canvas.rows / 24);
        const int w = std::min(canvas.cols, std::max(160, canvas.cols / 3));
        cv::rectangle(canvas, cv::Rect(0, 0, w, h), color, cv::FILLED);
        cv::putText(canvas, label, cv::Point(8, h - 6), cv::FONT_HERSHEY_SIMPLEX,
                    h / 30.0, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        if (!reason.empty()) {
            cv::putText(canvas, reason, cv::Point(w + 10, h - 6), cv::FONT_HERSHEY_SIMPLEX,
                        std::max(0.4, h / 40.0), color, 1, cv::LINE_AA);
        }
        return canvas;
    }

    std::string source_, field_ = "ok", op_ = "gt", text_;
    double low_ = 0.0, high_ = 0.0;
    bool draw_ = true;
};

// ==================== 结果输出（对齐 VM 的通信/格式化输出） ====================
//
// 把本帧的结果总线（ctx.results + lastResult）序列化为 JSON，写入文件或 POST 到
// HTTP 接口。节点本身透传图像，可作为管线终点，也可接在条件判定之后。
class ResultOutputOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"result_output", "结果输出", "通信",
                        {mkEnum("mode", "输出方式", {"jsonFile", "httpPost", "both"},
                                "jsonFile", true),
                         mkStr("target", "文件路径 / HTTP URL", "data/output/result.jsonl", true),
                         mkBool("append", "追加写（JSONL）", true),
                         mkInt("intervalMs", "最小输出间隔 ms", 0, 60000, 0),
                         mkBool("draw", "绘制输出状态", true)}};
        return i;
    }
    void setParams(const json& p) override {
        mode_ = pStr(p, "mode", "jsonFile");
        target_ = pStr(p, "target", "data/output/result.jsonl");
        append_ = pBool(p, "append", true);
        intervalMs_ = pInt(p, "intervalMs", 0, 0, 60000);
        draw_ = pBool(p, "draw", true);
        lastMs_ = 0.0;
    }
    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        json ctx = json::object();
        applyCtx(in, out, stats, ctx);
    }
    void applyCtx(const cv::Mat& in, cv::Mat& out, json& stats, json& ctx) override {
        out = in;
        const auto now = std::chrono::system_clock::now().time_since_epoch();
        const double nowMs =
            std::chrono::duration<double, std::milli>(now).count();
        if (intervalMs_ > 0 && lastMs_ > 0.0 && nowMs - lastMs_ < intervalMs_) {
            stats["ok"] = true;
            stats["skipped"] = true;
            stats["lastResultNode"] = ctx.value("lastResultNode", "");
            return;
        }
        lastMs_ = nowMs;

        json payload = {
            {"timestamp", static_cast<long long>(nowMs)},
            {"node", nodeId},
            {"lastResultNode", ctx.value("lastResultNode", "")},
            {"lastResult", ctx.contains("lastResult") && ctx["lastResult"].is_object()
                               ? ctx["lastResult"]
                               : json::object()},
            {"results", ctx.contains("results") && ctx["results"].is_object()
                            ? ctx["results"]
                            : json::object()}};
        const std::string body = payload.dump();
        bool fileOk = true, httpOk = true;
        std::string fileErr, httpErr;
        if (mode_ == "jsonFile" || mode_ == "both")
            fileOk = writeFile(target_, body, append_, fileErr);
        if (mode_ == "httpPost" || mode_ == "both")
            httpOk = httpPost(target_, body, httpErr);

        const bool ok = fileOk && httpOk;
        stats["ok"] = ok;
        stats["hit"] = ok;
        stats["mode"] = mode_;
        stats["target"] = target_;
        stats["bytes"] = static_cast<int>(body.size());
        stats["lastResultNode"] = payload["lastResultNode"];
        if (mode_ == "jsonFile" || mode_ == "both") stats["fileOk"] = fileOk;
        if (mode_ == "httpPost" || mode_ == "both") stats["httpOk"] = httpOk;
        if (!fileOk) stats["fileError"] = fileErr;
        if (!httpOk) stats["httpError"] = httpErr;

        if (draw_) {
            cv::Mat canvas = asBGR(in);
            const cv::Scalar color = ok ? cv::Scalar(60, 200, 80) : cv::Scalar(40, 40, 230);
            drawTag(canvas, cv::Point(8, 16), ok ? "OUTPUT OK" : "OUTPUT FAIL", color);
            out = canvas;
        }
    }
private:
    static bool writeFile(const std::string& path, const std::string& body,
                          bool append, std::string& err) {
        try {
            const std::filesystem::path p = std::filesystem::u8path(path);
            std::error_code ec;
            if (p.has_parent_path())
                std::filesystem::create_directories(p.parent_path(), ec);
            std::ofstream ofs(p, std::ios::binary |
                                    (append ? std::ios::app : std::ios::trunc));
            if (!ofs) {
                err = "无法写入: " + path;
                return false;
            }
            ofs << body;
            if (append) ofs << '\n';
            return static_cast<bool>(ofs);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    static bool httpPost(const std::string& url, const std::string& body, std::string& err) {
        namespace beast = boost::beast;
        namespace http = beast::http;
        namespace net = boost::asio;
        using tcp = net::ip::tcp;
        if (url.rfind("http://", 0) != 0) {
            err = "仅支持 http:// 地址";
            return false;
        }
        const std::string rest = url.substr(7);
        const size_t slash = rest.find('/');
        const std::string hostPort = slash == std::string::npos ? rest : rest.substr(0, slash);
        const std::string target = slash == std::string::npos ? "/" : rest.substr(slash);
        std::string host = hostPort;
        std::string port = "80";
        const size_t colon = hostPort.rfind(':');
        if (colon != std::string::npos) {
            host = hostPort.substr(0, colon);
            port = hostPort.substr(colon + 1);
        }
        if (host.empty()) {
            err = "URL 缺少主机名";
            return false;
        }
        try {
            net::io_context ioc;
            tcp::resolver resolver{ioc};
            beast::tcp_stream stream{ioc};
            const auto results = resolver.resolve(host, port);
            stream.connect(results);
            stream.expires_after(std::chrono::seconds(3));
            http::request<http::string_body> req{http::verb::post, target, 11};
            req.set(http::field::host, host);
            req.set(http::field::user_agent, "vision-node/1.0");
            req.set(http::field::content_type, "application/json; charset=utf-8");
            req.body() = body;
            req.prepare_payload();
            http::write(stream, req);
            beast::flat_buffer buffer;
            http::response<http::string_body> res;
            http::read(stream, buffer, res);
            beast::error_code ec;
            stream.socket().shutdown(tcp::socket::shutdown_both, ec);
            if (res.result_int() >= 200 && res.result_int() < 300) return true;
            err = "HTTP " + std::to_string(res.result_int());
            return false;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    std::string mode_ = "jsonFile", target_ = "data/output/result.jsonl";
    bool append_ = true, draw_ = true;
    int intervalMs_ = 0;
    double lastMs_ = 0.0;
};

inline void registerControlOps(Registry& r) {
    r.add("condition", [] { return std::make_unique<ConditionOp>(); });
    r.add("result_output", [] { return std::make_unique<ResultOutputOp>(); });
}

} // namespace ops
