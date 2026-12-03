#pragma once
#include <opencv2/opencv.hpp>
#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>

using json = nlohmann::json;
namespace fs = std::filesystem;

// 全局模板库：独立于流程，节点只存 assetId
class AssetStore {
public:
    static AssetStore& instance() {
        static AssetStore s;
        return s;
    }

    void init(const std::string& dir) {
        std::lock_guard<std::mutex> lk(m_);
        dir_ = dir;
        std::error_code ec;
        fs::create_directories(fs::u8path(dir_), ec);
        loadIndex();
    }

    std::string dir() const {
        std::lock_guard<std::mutex> lk(m_);
        return dir_;
    }

    json list() const {
        std::lock_guard<std::mutex> lk(m_);
        json arr = json::array();
        for (const auto& kv : items_) {
            const auto& it = kv.second;
            arr.push_back({{"id", it.id}, {"name", it.name}, {"group", it.group},
                           {"width", it.w}, {"height", it.h}});
        }
        return arr;
    }

    bool add(const std::string& name, const std::string& group, const cv::Mat& img,
             std::string& err, std::string& idOut) {
        if (img.empty()) {
            err = "模板图像为空";
            return false;
        }
        std::lock_guard<std::mutex> lk(m_);
        std::string id = nextId();
        cv::Mat clone = img.clone();
        std::vector<int> prm;
        std::vector<uchar> buf;
        if (!cv::imencode(".png", clone, buf, prm)) {
            err = "模板编码失败";
            return false;
        }
        std::ofstream ofs(fs::u8path(dir_ + "/" + id + ".png"), std::ios::binary);
        if (!ofs) {
            err = "模板写入失败";
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(buf.size()));
        ofs.close();

        Item it{id, name.empty() ? id : name, group, clone.cols, clone.rows};
        items_[id] = it;
        cache_[id] = clone;
        saveIndex();
        idOut = id;
        return true;
    }

    bool remove(const std::string& id, std::string& err) {
        std::lock_guard<std::mutex> lk(m_);
        auto it = items_.find(id);
        if (it == items_.end()) {
            err = "模板不存在: " + id;
            return false;
        }
        // 内置示例模板随应用分发、被示例方案引用，禁止删除（前端也拦一道）
        if (it->second.group == "内置示例") {
            err = "内置示例模板不可删除";
            return false;
        }
        std::error_code ec;
        fs::remove(fs::u8path(dir_ + "/" + id + ".png"), ec);
        items_.erase(it);
        cache_.erase(id);
        saveIndex();
        return true;
    }

    bool exists(const std::string& id) const {
        std::lock_guard<std::mutex> lk(m_);
        return items_.count(id) > 0;
    }

    cv::Mat image(const std::string& id) const {
        std::lock_guard<std::mutex> lk(m_);
        auto c = cache_.find(id);
        if (c != cache_.end()) return c->second;
        auto it = items_.find(id);
        if (it == items_.end()) return {};
        cv::Mat img = cv::imread(fs::u8path(dir_ + "/" + id + ".png").string(),
                                 cv::IMREAD_UNCHANGED);
        if (!img.empty()) cache_[id] = img;
        return img;
    }

    json meta(const std::string& id) const {
        std::lock_guard<std::mutex> lk(m_);
        auto it = items_.find(id);
        if (it == items_.end()) return nullptr;
        return {{"id", it->second.id}, {"name", it->second.name}, {"group", it->second.group},
                {"width", it->second.w}, {"height", it->second.h}};
    }

private:
    struct Item {
        std::string id, name, group;
        int w = 0, h = 0;
    };

    std::string nextId() {
        return "t" + std::to_string(++seq_);
    }

    void loadIndex() {
        std::ifstream ifs(fs::u8path(dir_ + "/index.json"), std::ios::binary);
        if (!ifs) return;
        try {
            json j;
            ifs >> j;
            seq_ = j.value("nextId", 1);
            for (const auto& o : j.value("items", json::array())) {
                Item it;
                it.id = o.value("id", "");
                it.name = o.value("name", it.id);
                it.group = o.value("group", "默认");
                it.w = o.value("width", 0);
                it.h = o.value("height", 0);
                if (!it.id.empty()) items_[it.id] = it;
            }
        } catch (...) {
        }
    }

    void saveIndex() const {
        json j;
        j["nextId"] = seq_;
        j["items"] = json::array();
        for (const auto& kv : items_) {
            const auto& it = kv.second;
            j["items"].push_back({{"id", it.id}, {"name", it.name}, {"group", it.group},
                                  {"width", it.w}, {"height", it.h}});
        }
        std::ofstream ofs(fs::u8path(dir_ + "/index.json"), std::ios::binary);
        if (ofs) ofs << j.dump(2);
    }

    mutable std::mutex m_;
    std::string dir_ = "data/templates";
    int seq_ = 0;
    std::map<std::string, Item> items_;
    mutable std::map<std::string, cv::Mat> cache_;
};
