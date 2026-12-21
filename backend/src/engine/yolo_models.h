#pragma once
#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace ops {

// YOLO ONNX 模型库：data/models/yolo/<id>.onnx + <id>.json（name / task / imgsz / classes）。
// 模型文件较大且随机器不同，存放目录已 gitignore；方案只保存模型 id。
class YoloModelStore {
public:
    struct Item {
        std::string id;
        std::string name;
        std::string task = "detect";
        int imgsz = 640;
        std::vector<std::string> classes;
        std::vector<std::string> labels;   // 可选显示名（中文），与 classes 一一对应
        std::vector<std::string> kptNames; // 姿态关键点名称（task=pose）
        std::string path;
    };

    static YoloModelStore& instance() {
        static YoloModelStore s;
        return s;
    }

    void init(const std::string& dir) {
        std::lock_guard<std::mutex> lk(m_);
        dir_ = dir;
        std::error_code ec;
        fs::create_directories(fs::u8path(dir_), ec);
    }

    static bool validId(const std::string& id) {
        if (id.empty() || id.size() > 64) return false;
        for (char c : id) {
            const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                            (c >= '0' && c <= '9') || c == '_' || c == '-';
            if (!ok) return false;
        }
        return true;
    }

    json list() const {
        std::lock_guard<std::mutex> lk(m_);
        json arr = json::array();
        if (dir_.empty()) return arr;
        std::error_code ec;
        for (const auto& e : fs::directory_iterator(fs::u8path(dir_), ec)) {
            if (ec) break;
            if (!e.is_regular_file()) continue;
            if (e.path().extension() != ".onnx") continue;
            const std::string id = e.path().stem().string();
            if (!validId(id)) continue;
            Item it = loadItemLocked(id);
            json j = {{"id", it.id}, {"name", it.name}, {"task", it.task},
                      {"imgsz", it.imgsz}, {"classes", it.classes}, {"labels", it.labels},
                      {"kptNames", it.kptNames},
                      {"classCount", static_cast<int>(it.classes.size())}};
            std::error_code ec2;
            j["size"] = static_cast<long long>(fs::file_size(e.path(), ec2));
            arr.push_back(std::move(j));
        }
        std::sort(arr.begin(), arr.end(), [](const json& a, const json& b) {
            return a.value("name", "") < b.value("name", "");
        });
        return arr;
    }

    bool get(const std::string& id, Item& out, std::string& err) const {
        if (!validId(id)) { err = "模型 id 非法"; return false; }
        std::lock_guard<std::mutex> lk(m_);
        if (dir_.empty()) { err = "模型目录未初始化"; return false; }
        std::string onnxPath = dir_ + "/" + id + ".onnx";
        std::error_code ec;
        if (!fs::exists(fs::u8path(onnxPath), ec)) {
            err = "模型不存在: " + id;
            return false;
        }
        out = loadItemLocked(id);
        return true;
    }

    // 上传 ONNX 字节：写 <id>.onnx + <id>.json；classesCsv 为逗号分隔类名（可空）。
    bool add(const std::string& name, const std::string& bytes, int imgsz,
             const std::string& classesCsv, const std::string& task,
             std::string& err, std::string& idOut) {
        if (bytes.empty()) { err = "模型文件为空"; return false; }
        std::lock_guard<std::mutex> lk(m_);
        if (dir_.empty()) { err = "模型目录未初始化"; return false; }
        const long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        std::string id = "y" + std::to_string(ms);
        int suffix = 1;
        std::error_code ec;
        while (fs::exists(fs::u8path(dir_ + "/" + id + ".onnx"), ec)) {
            id = "y" + std::to_string(ms) + "_" + std::to_string(suffix++);
        }
        {
            std::ofstream ofs(fs::u8path(dir_ + "/" + id + ".onnx"), std::ios::binary);
            if (!ofs) { err = "模型写入失败"; return false; }
            ofs.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            if (!ofs) { err = "模型写入失败"; return false; }
        }
        json meta;
        meta["name"] = name.empty() ? id : name;
        meta["task"] = (task == "classify" || task == "class") ? "classify" : "detect";
        meta["imgsz"] = std::clamp(imgsz, 160, 1280);
        meta["classes"] = json::array();
        for (const auto& c : splitCsv(classesCsv)) meta["classes"].push_back(c);
        std::ofstream jfs(fs::u8path(dir_ + "/" + id + ".json"), std::ios::binary);
        if (jfs) jfs << meta.dump(2);
        idOut = id;
        return true;
    }

    bool remove(const std::string& id, std::string& err) {
        if (!validId(id)) { err = "模型 id 非法"; return false; }
        std::lock_guard<std::mutex> lk(m_);
        if (dir_.empty()) { err = "模型目录未初始化"; return false; }
        std::error_code ec;
        std::string onnxPath = dir_ + "/" + id + ".onnx";
        if (!fs::exists(fs::u8path(onnxPath), ec)) {
            err = "模型不存在: " + id;
            return false;
        }
        fs::remove(fs::u8path(onnxPath), ec);
        fs::remove(fs::u8path(dir_ + "/" + id + ".json"), ec);
        nets_.erase(id);
        return true;
    }

    // 按 id 缓存 Net：模型 10MB 级，逐帧 readNetFromONNX 太慢；最多保留 3 个。
    std::shared_ptr<cv::dnn::Net> net(const std::string& id, std::string& err) {
        std::lock_guard<std::mutex> lk(m_);
        auto hit = nets_.find(id);
        if (hit != nets_.end()) return hit->second;
        if (!validId(id)) { err = "模型 id 非法"; return nullptr; }
        std::string onnxPath = dir_ + "/" + id + ".onnx";
        std::error_code ec;
        if (!fs::exists(fs::u8path(onnxPath), ec)) {
            err = "模型文件不存在: " + id;
            return nullptr;
        }
        try {
            auto n = std::make_shared<cv::dnn::Net>(cv::dnn::readNetFromONNX(onnxPath));
            if (nets_.size() >= 3) nets_.erase(nets_.begin());
            nets_[id] = n;
            return n;
        } catch (const std::exception& e) {
            err = std::string("模型加载失败: ") + e.what();
            return nullptr;
        }
    }

private:
    static std::vector<std::string> splitCsv(const std::string& s) {
        std::vector<std::string> out;
        std::string cur;
        for (char c : s) {
            if (c == ',' || c == '\n' || c == '\r') {
                if (!cur.empty()) out.push_back(cur);
                cur.clear();
            } else if (c != ' ' && c != '\t') {
                cur.push_back(c);
            }
        }
        if (!cur.empty()) out.push_back(cur);
        return out;
    }

    // 调用方已持锁
    Item loadItemLocked(const std::string& id) const {
        Item it;
        it.id = id;
        it.name = id;
        it.path = dir_ + "/" + id + ".onnx";
        std::ifstream ifs(fs::u8path(dir_ + "/" + id + ".json"), std::ios::binary);
        if (ifs) {
            try {
                json j;
                ifs >> j;
                it.name = j.value("name", id);
                it.task = j.value("task", "detect");
                it.imgsz = j.value("imgsz", 640);
                if (j.contains("classes") && j["classes"].is_array()) {
                    for (const auto& c : j["classes"]) {
                        if (c.is_string()) it.classes.push_back(c.get<std::string>());
                    }
                }
                if (j.contains("labels") && j["labels"].is_array()) {
                    for (const auto& c : j["labels"]) {
                        if (c.is_string()) it.labels.push_back(c.get<std::string>());
                    }
                }
                if (j.contains("kptNames") && j["kptNames"].is_array()) {
                    for (const auto& c : j["kptNames"]) {
                        if (c.is_string()) it.kptNames.push_back(c.get<std::string>());
                    }
                }
            } catch (...) {
                // 元数据损坏时退回文件名/id，不阻塞模型加载
            }
        }
        return it;
    }

    mutable std::mutex m_;
    std::string dir_;
    std::unordered_map<std::string, std::shared_ptr<cv::dnn::Net>> nets_;
};

} // namespace ops
