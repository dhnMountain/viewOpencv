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

    // kind 为空 = 全部；资产角色：template（参考模板）/ mask（模板掩膜）/ roiMask（搜索区掩膜）
    json list(const std::string& kind = "") const {
        std::lock_guard<std::mutex> lk(m_);
        json arr = json::array();
        for (const auto& kv : items_) {
            const auto& it = kv.second;
            if (!kind.empty() && it.kind != kind) continue;
            arr.push_back({{"id", it.id}, {"name", it.name}, {"group", it.group},
                           {"kind", it.kind}, {"width", it.w}, {"height", it.h}});
        }
        return arr;
    }

    bool add(const std::string& name, const std::string& group, const cv::Mat& img,
             std::string& err, std::string& idOut) {
        return add(name, group, "template", img, err, idOut);
    }

    bool add(const std::string& name, const std::string& group, const std::string& kind,
             const cv::Mat& img, std::string& err, std::string& idOut) {
        if (img.empty()) {
            err = "模板图像为空";
            return false;
        }
        const std::string k = normalizeKind(kind);
        if (k.empty()) {
            err = "资产类型无效";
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

        Item it{id, name.empty() ? id : name, group, k, clone.cols, clone.rows};
        items_[id] = it;
        cache_[id] = clone;
        saveIndex();
        idOut = id;
        return true;
    }

    // 修改资产名称/分组/角色；空字段保持原值。用于把历史掩膜图就地归类。
    bool setMeta(const std::string& id, const std::string& name, const std::string& group,
                 const std::string& kind, std::string& err) {
        std::lock_guard<std::mutex> lk(m_);
        auto it = items_.find(id);
        if (it == items_.end()) {
            err = "模板不存在: " + id;
            return false;
        }
        if (!kind.empty()) {
            const std::string k = normalizeKind(kind);
            if (k.empty()) {
                err = "资产类型无效";
                return false;
            }
            it->second.kind = k;
        }
        if (!name.empty()) it->second.name = name;
        if (!group.empty()) it->second.group = group;
        saveIndex();
        return true;
    }

    bool remove(const std::string& id, std::string& err) {
        std::lock_guard<std::mutex> lk(m_);
        auto it = items_.find(id);
        if (it == items_.end()) {
            err = "模板不存在: " + id;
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
                {"kind", it->second.kind}, {"width", it->second.w}, {"height", it->second.h}};
    }

private:
    struct Item {
        std::string id, name, group, kind = "template";
        int w = 0, h = 0;
    };

    static std::string normalizeKind(const std::string& kind) {
        if (kind.empty() || kind == "template") return "template";
        if (kind == "mask") return "mask";
        if (kind == "roiMask") return "roiMask";
        return "";
    }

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
                const std::string k = normalizeKind(o.value("kind", "template"));
                it.kind = k.empty() ? "template" : k;
                it.w = o.value("width", 0);
                it.h = o.value("height", 0);
                if (!it.id.empty()) items_[it.id] = it;
            }
        } catch (...) {
        }
    }

    void saveIndex() const {
        json j;
        j["schemaVersion"] = 2;
        j["nextId"] = seq_;
        j["items"] = json::array();
        for (const auto& kv : items_) {
            const auto& it = kv.second;
            j["items"].push_back({{"id", it.id}, {"name", it.name}, {"group", it.group},
                                  {"kind", it.kind}, {"width", it.w}, {"height", it.h}});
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
