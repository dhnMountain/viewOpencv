#pragma once
#include "node.h"

#include <cctype>
#include <chrono>
#include <deque>
#include <limits>
#include <unordered_set>

// DAG Pipeline：支持分叉与双输入合流；单链是它的退化形式。
//
// 编译期做的事：建节点 → 连边（按 targetHandle 落到 0/1 槽）→ 孤立节点检查
// → Kahn 拓扑排序（顺带检环）→ 唯一输出节点检查。
// 运行期只按预计算的拓扑序循环，取上游 cache 作为输入，没有 map 查找。
class Pipeline {
public:
    static constexpr size_t kFromSource = std::numeric_limits<size_t>::max();

    struct Step {
        std::string id;
        std::unique_ptr<Node> node;
        int inCount = 1;
        std::vector<size_t> inputs;    // 按槽位存上游下标，kFromSource = 用源图
        std::vector<size_t> outputs;   // 下游下标
        cv::Mat cache;                 // 本帧输出，跨帧复用
    };

    std::vector<Step> steps;

    bool compile(const json& graph, std::string& err) {
        steps.clear();
        order_.clear();
        index_.clear();
        sinkId_.clear();
        err.clear();

        if (!graph.is_object() || !graph.contains("nodes") || !graph["nodes"].is_array()) {
            err = "graph 缺少 nodes 数组";
            return false;
        }
        const auto& nodes = graph["nodes"];
        // 空图合法：用于前端「删空画布」后清空后端管线（run 时报"管线为空"）
        if (nodes.empty()) {
            sinkId_.clear();
            return true;
        }

        // ---- 1. 建节点 ----
        for (const auto& n : nodes) {
            if (!n.contains("id") || !n.contains("op")) {
                err = "节点缺少 id 或 op 字段";
                return false;
            }
            std::string id = n["id"].get<std::string>();
            if (index_.count(id)) {
                err = "节点 id 重复: " + id;
                return false;
            }
            std::string op = n["op"].get<std::string>();
            auto node = Registry::instance().create(op);
            if (!node) {
                err = "节点 " + id + ": 未知算子 " + op;
                return false;
            }
            if (n.contains("params")) node->setParams(n["params"]);
            node->nodeId = id;
            node->disabled = n.value("disabled", false);

            Step s;
            s.id = id;
            s.inCount = std::max(1, node->inputCount());
            s.node = std::move(node);
            s.inputs.assign(static_cast<size_t>(s.inCount), kFromSource);

            index_[id] = steps.size();
            steps.push_back(std::move(s));
        }

        // ---- 2. 连边（按 targetHandle 决定进哪一路）----
        std::vector<int> indeg(steps.size(), 0);
        if (graph.contains("edges") && graph["edges"].is_array()) {
            for (const auto& e : graph["edges"]) {
                std::string src = e.value("source", "");
                std::string dst = e.value("target", "");
                if (!index_.count(src) || !index_.count(dst)) {
                    err = "连线引用了不存在的节点";
                    return false;
                }
                const size_t si = index_[src];
                const size_t di = index_[dst];

                // 缺省 in0，兼容所有 v0.x 时期保存的方案
                std::string handle = e.value("targetHandle", "in0");
                int slot = 0;
                if (handle == "in0") {
                    slot = 0;
                } else if (handle.size() == 3 && handle.rfind("in", 0) == 0 &&
                           std::isdigit(static_cast<unsigned char>(handle[2]))) {
                    slot = handle[2] - '0';
                } else {
                    // 畸形 handle（"in10"/"input1" 等）明确报错，避免静默误路由
                    err = "节点 " + dst + " 的连线句柄非法: " + handle;
                    return false;
                }
                if (slot >= steps[di].inCount) {
                    err = "节点 " + dst + " 只接受 " + std::to_string(steps[di].inCount) +
                          " 路输入，连线指向 " + handle;
                    return false;
                }
                if (steps[di].inputs[slot] != kFromSource) {
                    err = "节点 " + dst + " 的输入 " + handle + " 已被占用";
                    return false;
                }
                steps[di].inputs[slot] = si;
                steps[si].outputs.push_back(di);
                ++indeg[di];
            }
        }

        // ---- 3. 孤立节点：既没输入也没输出，且不是唯一节点 ----
        for (size_t i = 0; i < steps.size(); ++i) {
            bool hasIn = false;
            for (size_t u : steps[i].inputs)
                if (u != kFromSource) hasIn = true;
            if (!hasIn && steps[i].outputs.empty() && steps.size() > 1) {
                err = "节点 " + steps[i].id + " 未连接";
                return false;
            }
        }

        // ---- 4. Kahn 拓扑排序（同时检环）----
        std::deque<size_t> q;
        for (size_t i = 0; i < steps.size(); ++i)
            if (indeg[i] == 0) q.push_back(i);
        while (!q.empty()) {
            const size_t u = q.front();
            q.pop_front();
            order_.push_back(u);
            for (size_t v : steps[u].outputs) {
                if (--indeg[v] == 0) q.push_back(v);
            }
        }
        if (order_.size() != steps.size()) {
            err = "检测到环，无法确定执行顺序";
            return false;
        }

        // ---- 5. 唯一输出节点 ----
        std::vector<size_t> sinks;
        for (size_t i = 0; i < steps.size(); ++i) {
            if (!steps[i].outputs.empty()) continue;
            bool hasIn = false;
            for (size_t u : steps[i].inputs)
                if (u != kFromSource) hasIn = true;
            if (hasIn || steps.size() == 1) sinks.push_back(i);
        }
        if (sinks.empty()) {
            err = "没有输出节点";
            return false;
        }
        if (sinks.size() > 1) {
            std::string names;
            for (size_t i : sinks)
                names += (names.empty() ? "" : "、") + steps[i].id;
            err = "存在多个输出节点（" + names + "），请只保留一个终点";
            return false;
        }
        sinkId_ = steps[sinks[0]].id;

        return true;
    }

    bool run(const cv::Mat& in, cv::Mat& out, json& stats, std::string& err) {
        err.clear();
        if (in.empty()) {
            err = "没有输入图像";
            return false;
        }
        if (order_.empty()) {
            err = "管线为空";
            return false;
        }

        json arr = json::array();
        json ctx = json::object();   // 帧内跨节点结果总线（位姿等）
        double total = 0.0;

        for (size_t i : order_) {
            Step& s = steps[i];

            // 上游输出；链头（或未接线）直接用源图
            const cv::Mat& a =
                (s.inputs.empty() || s.inputs[0] == kFromSource) ? in : steps[s.inputs[0]].cache;

            if (s.node->disabled) {
                if (!a.empty()) s.cache = a;   // 直通
                arr.push_back({{"id", s.id}, {"op", s.node->info().op}, {"ms", 0.0}, {"skipped", true}});
                continue;
            }

            json st = json::object();
            cv::Mat o;
            auto t0 = std::chrono::high_resolution_clock::now();
            try {
                if (s.inCount >= 2) {
                    const cv::Mat& b = (s.inputs.size() > 1 && s.inputs[1] != kFromSource)
                                           ? steps[s.inputs[1]].cache
                                           : a;
                    s.node->apply2Ctx(a, b, o, st, ctx);
                } else {
                    s.node->applyCtx(a, o, st, ctx);
                }
            } catch (const cv::Exception& e) {
                err = "节点 " + s.id + " 执行失败: " + e.what();
                return false;
            } catch (const std::exception& e) {
                err = "节点 " + s.id + " 执行失败: " + e.what();
                return false;
            }
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::high_resolution_clock::now() - t0).count();
            s.node->lastMs = ms;
            total += ms;

            if (!o.empty()) s.cache = o;
            else s.cache = a;   // 节点没产出时透传本帧输入——绝不复用上一帧旧数据

            // 通用结果总线（对齐 VM 的模块结果端口/订阅）：
            // 后续节点可用 ctx.results[nodeId] 读取任意已完成节点的统计结果。
            if (!ctx.contains("results") || !ctx["results"].is_object())
                ctx["results"] = json::object();
            ctx["results"][s.id] = st;
            ctx["lastResult"] = st;
            ctx["lastResultNode"] = s.id;

            json item = {{"id", s.id}, {"op", s.node->info().op}, {"ms", ms}, {"stats", st}};
            if (s.inCount >= 2) item["inputs"] = s.inCount;
            arr.push_back(std::move(item));
        }

        out = steps[index_.at(sinkId_)].cache;
        if (out.empty()) {
            err = "输出为空";
            return false;
        }
        stats = {{"totalMs", total}, {"nodes", arr}, {"sink", sinkId_}};
        return true;
    }

    Node* find(const std::string& id) {
        auto it = index_.find(id);
        if (it == index_.end()) return nullptr;
        return steps[it->second].node.get();
    }

    bool hasNode(const std::string& id) const { return index_.count(id) != 0; }

    // 取某一节点本帧输出（供“预览中间节点”使用）。
    // cv::Mat 浅拷贝引用计数，调用方拿到后管线不会被立即析构。
    cv::Mat outputOf(const std::string& id) const {
        auto it = index_.find(id);
        if (it == index_.end()) return {};
        return steps[it->second].cache;
    }

    const std::string& sinkId() const { return sinkId_; }

private:
    std::vector<size_t> order_;
    std::unordered_map<std::string, size_t> index_;
    std::string sinkId_;
};
