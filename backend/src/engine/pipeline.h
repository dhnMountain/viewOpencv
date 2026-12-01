#pragma once
#include "node.h"

#include <chrono>
#include <unordered_set>

// 线性链 Pipeline：compile 一次，每帧只跑 apply
class Pipeline {
public:
    struct Step {
        std::string id;
        std::unique_ptr<Node> node;
    };

    std::vector<Step> steps;

    // 从 graph JSON 编译；失败返回 false 并给出错误
    bool compile(const json& graph, std::string& err) {
        steps.clear();
        err.clear();

        if (!graph.is_object() || !graph.contains("nodes") || !graph["nodes"].is_array()) {
            err = "graph 缺少 nodes 数组";
            return false;
        }
        const auto& nodes = graph["nodes"];
        if (nodes.empty()) {
            err = "节点链为空";
            return false;
        }

        std::unordered_map<std::string, json> byId;
        for (const auto& n : nodes) {
            if (!n.contains("id") || !n.contains("op")) {
                err = "节点缺少 id 或 op 字段";
                return false;
            }
            std::string id = n["id"].get<std::string>();
            if (byId.count(id)) {
                err = "节点 id 重复: " + id;
                return false;
            }
            byId[id] = n;
        }

        std::unordered_map<std::string, std::string> next, prev;
        if (graph.contains("edges") && graph["edges"].is_array()) {
            for (const auto& e : graph["edges"]) {
                std::string s = e.value("source", "");
                std::string t = e.value("target", "");
                if (!byId.count(s) || !byId.count(t)) {
                    err = "连线引用了不存在的节点";
                    return false;
                }
                if (next.count(s)) {
                    err = "节点 " + s + " 有多个输出（v1 仅支持单链）";
                    return false;
                }
                if (prev.count(t)) {
                    err = "节点 " + t + " 有多个输入（v1 仅支持单链）";
                    return false;
                }
                next[s] = t;
                prev[t] = s;
            }
        }

        // 找链头（无输入的节点）
        std::string head;
        int heads = 0;
        for (const auto& kv : byId) {
            if (!prev.count(kv.first)) {
                head = kv.first;
                ++heads;
            }
        }
        if (heads == 0) {
            err = "检测到环，无法确定起点";
            return false;
        }
        if (heads > 1) {
            err = "存在多条链（多个起点）";
            return false;
        }

        // 沿链遍历
        std::vector<std::string> order;
        std::string cur = head;
        while (!cur.empty()) {
            order.push_back(cur);
            auto it = next.find(cur);
            cur = (it == next.end()) ? std::string() : it->second;
            if (order.size() > byId.size()) {
                err = "检测到环";
                return false;
            }
        }
        if (order.size() != byId.size()) {
            err = "存在未连接的节点";
            return false;
        }

        for (const auto& id : order) {
            const json& n = byId.at(id);
            std::string op = n["op"].get<std::string>();
            auto node = Registry::instance().create(op);
            if (!node) {
                err = "节点 " + id + ": 未知算子 " + op;
                return false;
            }
            if (n.contains("params")) node->setParams(n["params"]);
            node->disabled = n.value("disabled", false);
            steps.push_back(Step{id, std::move(node)});
        }
        return true;
    }

    bool run(const cv::Mat& in, cv::Mat& out, json& stats, std::string& err) {
        err.clear();
        if (in.empty()) {
            err = "没有输入图像";
            return false;
        }
        cv::Mat cur = in;
        json arr = json::array();
        double total = 0.0;

        for (auto& s : steps) {
            if (s.node->disabled) {
                arr.push_back({{"id", s.id}, {"op", s.node->info().op}, {"ms", 0.0}, {"skipped", true}});
                continue;
            }
            auto t0 = std::chrono::high_resolution_clock::now();
            json st = json::object();
            cv::Mat o;
            try {
                s.node->apply(cur, o, st);
            } catch (const cv::Exception& e) {
                err = "节点 " + s.id + " 执行失败: " + e.what();
                return false;
            }
            double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::high_resolution_clock::now() - t0).count();
            s.node->lastMs = ms;
            total += ms;
            if (!o.empty()) cur = o;
            arr.push_back({{"id", s.id}, {"op", s.node->info().op}, {"ms", ms}, {"stats", st}});
        }

        out = cur;
        stats = {{"totalMs", total}, {"nodes", arr}};
        return true;
    }

    Node* find(const std::string& id) {
        for (auto& s : steps)
            if (s.id == id) return s.node.get();
        return nullptr;
    }
};
