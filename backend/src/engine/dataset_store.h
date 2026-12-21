#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace ops {

// 标注数据集存储：data/datasets/<id>/
//   meta.json        { id, name, createdAt, task }  task ∈ detect / classify / segment
//   classes.json     ["划痕", "缺口"]（下标 = 类别索引）
//   images/<uid>.<ext>
//   labels/<uid>.json { name, width, height, ...按任务 }（像素坐标）
//     detect   : boxes:[{cls,x,y,w,h}]
//     classify : classId:int（-1 = 未标）
//     segment  : polygons:[{cls,points:[[x,y],...]}]（≥3 点）
// 仅文件读写，无数据库；训练由 Python worker 读取后转 YOLO 格式。
class DatasetStore {
public:
    static DatasetStore& instance() {
        static DatasetStore s;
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

    // 当前开放创建的任务类型；读取时未识别的 task 一律回落 detect
    static bool creatableTask(const std::string& task) {
        return task == "detect" || task == "classify" || task == "segment" ||
               task == "pose" || task == "obb";
    }

    static std::string normTask(const std::string& task) {
        if (task == "classify" || task == "segment" || task == "pose" || task == "obb")
            return task;
        return "detect";
    }

    static int labelCountFor(const std::string& task, const json& lb) {
        if (!lb.is_object()) return 0;
        if (task == "classify") return lb.value("classId", -1) >= 0 ? 1 : 0;
        if (task == "obb") {
            if (lb.contains("obbs") && lb["obbs"].is_array())
                return static_cast<int>(lb["obbs"].size());
            return 0;
        }
        if (task == "segment") {
            if (lb.contains("polygons") && lb["polygons"].is_array())
                return static_cast<int>(lb["polygons"].size());
            return 0;
        }
        // detect / pose：boxes
        if (lb.contains("boxes") && lb["boxes"].is_array())
            return static_cast<int>(lb["boxes"].size());
        return 0;
    }

    json list() const {
        std::lock_guard<std::mutex> lk(m_);
        json arr = json::array();
        if (dir_.empty()) return arr;
        std::error_code ec;
        for (const auto& e : fs::directory_iterator(fs::u8path(dir_), ec)) {
            if (ec) break;
            if (!e.is_directory()) continue;
            const std::string id = e.path().filename().string();
            if (!validId(id)) continue;
            json meta = readJson(pathOf(id, "meta.json"));
            if (!meta.is_object()) continue;
            const std::string task = normTask(meta.value("task", "detect"));
            json classes = readJson(pathOf(id, "classes.json"));
            if (!classes.is_array()) classes = json::array();
            int imgCount = 0, labeled = 0;
            for (const auto& item : imageFiles(id)) {
                ++imgCount;
                json lb = readJson(pathOf(id, "labels/" + item.first + ".json"));
                if (labelCountFor(task, lb) > 0) ++labeled;
            }
            arr.push_back({{"id", id},
                           {"name", meta.value("name", id)},
                           {"task", task},
                           {"createdAt", meta.value("createdAt", 0LL)},
                           {"classCount", static_cast<int>(classes.size())},
                           {"classes", classes},
                           {"imageCount", imgCount},
                           {"labeledCount", labeled}});
        }
        std::sort(arr.begin(), arr.end(), [](const json& a, const json& b) {
            return a.value("createdAt", 0LL) > b.value("createdAt", 0LL);
        });
        return arr;
    }

    bool create(const std::string& name, const std::string& taskIn,
                const std::string& kptsCsv, std::string& err, std::string& idOut) {
        std::string task = taskIn.empty() ? "detect" : taskIn;
        if (!creatableTask(task)) {
            err = "不支持的任务类型: " + task + "（可选 detect / classify / segment / pose / obb）";
            return false;
        }
        json kptNames = json::array();
        if (task == "pose") {
            // 逗号分隔关键点名称；缺省给 3 个通用点
            std::string cur;
            const auto flush = [&]() {
                const std::string t = trim(cur);
                if (!t.empty() && kptNames.size() < 20) kptNames.push_back(t);
                cur.clear();
            };
            for (char c : kptsCsv) {
                if (c == ',' || c == ';' || c == '，') flush();
                else cur.push_back(c);
            }
            flush();
            if (kptNames.empty()) {
                kptNames.push_back("点1");
                kptNames.push_back("点2");
                kptNames.push_back("点3");
            }
        }
        std::lock_guard<std::mutex> lk(m_);
        if (dir_.empty()) { err = "数据集目录未初始化"; return false; }
        const long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        std::string id = "ds" + std::to_string(ms);
        int suffix = 1;
        std::error_code ec;
        while (fs::exists(fs::u8path(dir_ + "/" + id), ec)) {
            id = "ds" + std::to_string(ms) + "_" + std::to_string(suffix++);
        }
        fs::create_directories(fs::u8path(dir_ + "/" + id + "/images"), ec);
        fs::create_directories(fs::u8path(dir_ + "/" + id + "/labels"), ec);
        if (ec) { err = "创建数据集目录失败"; return false; }
        const std::string disp = name.empty() ? ("数据集 " + id.substr(2)) : name;
        json meta = {{"id", id}, {"name", disp}, {"task", task}, {"createdAt", ms}};
        if (task == "pose") meta["kptNames"] = kptNames;
        writeText(pathOf(id, "meta.json"), meta.dump(2));
        writeText(pathOf(id, "classes.json"), "[]");
        idOut = id;
        return true;
    }

    bool remove(const std::string& id, std::string& err) {
        if (!validId(id)) { err = "数据集 id 非法"; return false; }
        std::lock_guard<std::mutex> lk(m_);
        std::string p = dir_ + "/" + id;
        std::error_code ec;
        if (!fs::exists(fs::u8path(p), ec)) { err = "数据集不存在: " + id; return false; }
        fs::remove_all(fs::u8path(p), ec);
        if (ec) { err = "删除数据集失败"; return false; }
        return true;
    }

    bool rename(const std::string& id, const std::string& name, std::string& err) {
        if (!validId(id)) { err = "数据集 id 非法"; return false; }
        const std::string nm = trim(name);
        if (nm.empty()) { err = "名称不能为空"; return false; }
        std::lock_guard<std::mutex> lk(m_);
        json meta = readJson(pathOf(id, "meta.json"));
        if (!meta.is_object()) { err = "数据集不存在: " + id; return false; }
        meta["name"] = nm;
        return writeText(pathOf(id, "meta.json"), meta.dump(2));
    }

    json detail(const std::string& id, std::string& err) const {
        if (!validId(id)) { err = "数据集 id 非法"; return nullptr; }
        std::lock_guard<std::mutex> lk(m_);
        json meta = readJson(pathOf(id, "meta.json"));
        if (!meta.is_object()) { err = "数据集不存在: " + id; return nullptr; }
        const std::string task = normTask(meta.value("task", "detect"));
        json classes = readJson(pathOf(id, "classes.json"));
        if (!classes.is_array()) classes = json::array();
        json images = json::array();
        for (const auto& item : imageFiles(id)) {
            const std::string& uid = item.first;
            json lb = readJson(pathOf(id, "labels/" + uid + ".json"));
            int boxes = 0;
            std::string name = uid + item.second;
            int w = 0, h = 0;
            if (lb.is_object()) {
                name = lb.value("name", name);
                w = lb.value("width", 0);
                h = lb.value("height", 0);
            }
            boxes = labelCountFor(task, lb);
            json row = {{"id", uid}, {"name", name}, {"width", w}, {"height", h},
                        {"boxCount", boxes}, {"labelCount", boxes}, {"labeled", boxes > 0}};
            if (task == "classify") row["classId"] = lb.is_object() ? lb.value("classId", -1) : -1;
            images.push_back(std::move(row));
        }
        json out = {{"id", id},
                    {"name", meta.value("name", id)},
                    {"task", task},
                    {"createdAt", meta.value("createdAt", 0LL)},
                    {"classes", classes},
                    {"images", images}};
        if (meta.contains("kptNames") && meta["kptNames"].is_array())
            out["kptNames"] = meta["kptNames"];
        return out;
    }

    bool addImage(const std::string& id, const std::string& originalName,
                  const std::string& bytes, std::string& err, json& imgOut) {
        if (!validId(id)) { err = "数据集 id 非法"; return false; }
        if (bytes.empty()) { err = "图片为空"; return false; }
        std::string ext = extOf(originalName);
        if (ext != ".jpg" && ext != ".jpeg" && ext != ".png" && ext != ".bmp") {
            err = "仅支持 jpg / png / bmp 图片";
            return false;
        }
        cv::Mat img = cv::imdecode(
            cv::Mat(1, static_cast<int>(bytes.size()), CV_8U,
                    const_cast<char*>(bytes.data())),
            cv::IMREAD_COLOR);
        if (img.empty()) { err = "图片解码失败"; return false; }

        std::lock_guard<std::mutex> lk(m_);
        json meta = readJson(pathOf(id, "meta.json"));
        if (!meta.is_object()) {
            err = "数据集不存在: " + id;
            return false;
        }
        const std::string task = normTask(meta.value("task", "detect"));
        const long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        std::string uid = "i" + std::to_string(ms);
        int suffix = 0;
        std::error_code ec;
        while (imageFileExists(id, uid, ec)) {
            uid = "i" + std::to_string(ms) + "_" + std::to_string(++suffix);
        }
        std::ofstream ofs(fs::u8path(pathOf(id, "images/" + uid + ext)), std::ios::binary);
        if (!ofs) { err = "图片写入失败"; return false; }
        ofs.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (!ofs) { err = "图片写入失败"; return false; }
        json label = {{"name", originalName.empty() ? (uid + ext) : originalName},
                      {"width", img.cols}, {"height", img.rows}, {"boxes", json::array()}};
        if (task == "classify") label["classId"] = -1;
        if (task == "segment") label["polygons"] = json::array();
        if (task == "obb") label["obbs"] = json::array();
        writeText(pathOf(id, "labels/" + uid + ".json"), label.dump(2));
        imgOut = {{"id", uid},
                  {"name", label["name"]},
                  {"width", img.cols},
                  {"height", img.rows}};
        return true;
    }

    bool removeImage(const std::string& id, const std::string& uid, std::string& err) {
        if (!validId(id) || !validId(uid)) { err = "参数非法"; return false; }
        std::lock_guard<std::mutex> lk(m_);
        std::error_code ec;
        bool removed = false;
        for (const auto& item : imageFiles(id)) {
            if (item.first != uid) continue;
            fs::remove(fs::u8path(pathOf(id, "images/" + uid + item.second)), ec);
            removed = true;
            break;
        }
        if (!removed) { err = "图片不存在"; return false; }
        fs::remove(fs::u8path(pathOf(id, "labels/" + uid + ".json")), ec);
        return true;
    }

    bool imageBytes(const std::string& id, const std::string& uid,
                    std::string& out, std::string& mime, std::string& err) const {
        if (!validId(id) || !validId(uid)) { err = "参数非法"; return false; }
        std::lock_guard<std::mutex> lk(m_);
        for (const auto& item : imageFiles(id)) {
            if (item.first != uid) continue;
            std::ifstream ifs(fs::u8path(pathOf(id, "images/" + uid + item.second)),
                              std::ios::binary);
            if (!ifs) { err = "图片读取失败"; return false; }
            out.assign(std::istreambuf_iterator<char>(ifs),
                       std::istreambuf_iterator<char>());
            mime = mimeOfExt(item.second);
            return true;
        }
        err = "图片不存在";
        return false;
    }

    json getClasses(const std::string& id, std::string& err) const {
        if (!validId(id)) { err = "数据集 id 非法"; return nullptr; }
        std::lock_guard<std::mutex> lk(m_);
        json cl = readJson(pathOf(id, "classes.json"));
        if (!cl.is_array()) { err = "数据集不存在: " + id; return nullptr; }
        return cl;
    }

    bool setClasses(const std::string& id, const json& classes, std::string& err) {
        if (!validId(id)) { err = "数据集 id 非法"; return false; }
        if (!classes.is_array()) { err = "classes 需为数组"; return false; }
        if (classes.size() > 100) { err = "类别过多（上限 100）"; return false; }
        json clean = json::array();
        for (const auto& c : classes) {
            if (!c.is_string() || trim(c.get<std::string>()).empty()) {
                err = "类别名不能为空";
                return false;
            }
            clean.push_back(trim(c.get<std::string>()));
        }
        std::lock_guard<std::mutex> lk(m_);
        json old = readJson(pathOf(id, "classes.json"));
        if (!old.is_array()) { err = "数据集不存在: " + id; return false; }
        if (clean.size() < old.size()) {
            err = "删除类别请使用删除类别接口";
            return false;
        }
        if (!writeText(pathOf(id, "classes.json"), clean.dump(2))) {
            err = "类别保存失败";
            return false;
        }
        return true;
    }

    // 删除类别：移除该类别标注、后续类别索引前移（分类数据集把该类图片置为未标）
    bool removeClass(const std::string& id, int idx, json& classesOut, std::string& err) {
        if (!validId(id)) { err = "数据集 id 非法"; return false; }
        std::lock_guard<std::mutex> lk(m_);
        json meta = readJson(pathOf(id, "meta.json"));
        json classes = readJson(pathOf(id, "classes.json"));
        if (!meta.is_object() || !classes.is_array()) { err = "数据集不存在: " + id; return false; }
        if (idx < 0 || idx >= static_cast<int>(classes.size())) {
            err = "类别索引越界";
            return false;
        }
        const std::string task = normTask(meta.value("task", "detect"));
        classes.erase(idx);
        for (const auto& item : imageFiles(id)) {
            const std::string lp = pathOf(id, "labels/" + item.first + ".json");
            json lb = readJson(lp);
            if (!lb.is_object()) continue;
            bool changed = false;
            // detect boxes / segment polygons / obb obbs 共用 {cls} 字段
            for (const char* key : {"boxes", "polygons", "obbs"}) {
                if (!lb.contains(key) || !lb[key].is_array()) continue;
                json kept = json::array();
                for (const auto& b : lb[key]) {
                    int cls = b.value("cls", 0);
                    if (cls == idx) { changed = true; continue; }
                    json nb = b;
                    if (cls > idx) { nb["cls"] = cls - 1; changed = true; }
                    kept.push_back(std::move(nb));
                }
                if (changed) lb[key] = kept;
            }
            if (task == "classify" && lb.contains("classId") && lb["classId"].is_number_integer()) {
                int cid = lb["classId"].get<int>();
                if (cid == idx) { lb["classId"] = -1; changed = true; }
                else if (cid > idx) { lb["classId"] = cid - 1; changed = true; }
            }
            if (changed) writeText(lp, lb.dump(2));
        }
        writeText(pathOf(id, "classes.json"), classes.dump(2));
        classesOut = classes;
        return true;
    }

    json getLabel(const std::string& id, const std::string& uid, std::string& err) const {
        if (!validId(id) || !validId(uid)) { err = "参数非法"; return nullptr; }
        std::lock_guard<std::mutex> lk(m_);
        if (!fs::exists(fs::u8path(dir_ + "/" + id + "/meta.json"))) {
            err = "数据集不存在";
            return nullptr;
        }
        json lb = readJson(pathOf(id, "labels/" + uid + ".json"));
        if (!lb.is_object()) { err = "标注不存在"; return nullptr; }
        return lb;
    }

    bool setLabel(const std::string& id, const std::string& uid, const json& body,
                  std::string& err) {
        if (!validId(id) || !validId(uid)) { err = "参数非法"; return false; }
        if (!body.is_object()) { err = "标注数据非法"; return false; }
        std::lock_guard<std::mutex> lk(m_);
        json meta = readJson(pathOf(id, "meta.json"));
        if (!meta.is_object()) { err = "数据集不存在"; return false; }
        const std::string task = normTask(meta.value("task", "detect"));
        const std::string lp = pathOf(id, "labels/" + uid + ".json");
        json lb = readJson(lp);
        if (!lb.is_object()) { err = "标注不存在"; return false; }
        const int W = lb.value("width", 0);
        const int H = lb.value("height", 0);
        json classes = readJson(pathOf(id, "classes.json"));
        const int classCount = classes.is_array() ? static_cast<int>(classes.size()) : 0;

        if (task == "pose") {
            if (!body.contains("boxes") || !body["boxes"].is_array()) {
                err = "缺少 boxes 数组";
                return false;
            }
            json kptNames = meta.contains("kptNames") && meta["kptNames"].is_array()
                                ? meta["kptNames"] : json::array({"点1", "点2", "点3"});
            const size_t K = kptNames.size();
            json boxes = json::array();
            for (const auto& b : body["boxes"]) {
                if (!b.is_object()) continue;
                const int cls = b.value("cls", -1);
                if (cls < 0 || (classCount > 0 && cls >= classCount)) {
                    err = "框的类别索引非法";
                    return false;
                }
                double x = b.value("x", 0.0), y = b.value("y", 0.0);
                double w = b.value("w", 0.0), h = b.value("h", 0.0);
                if (!(w > 0.5) || !(h > 0.5)) continue;
                x = std::max(0.0, x);
                y = std::max(0.0, y);
                if (W > 0) { w = std::min(w, W - x); }
                if (H > 0) { h = std::min(h, H - y); }
                if (w <= 0.5 || h <= 0.5) continue;
                if (!b.contains("kpts") || !b["kpts"].is_array()) {
                    err = "姿态框缺少 kpts 数组";
                    return false;
                }
                if (b["kpts"].size() != K) {
                    err = "关键点数量需为 " + std::to_string(K) + " 个";
                    return false;
                }
                json kpts = json::array();
                for (const auto& k : b["kpts"]) {
                    if (!k.is_array() || k.size() < 2 || !k[0].is_number() || !k[1].is_number()) {
                        err = "关键点坐标非法";
                        return false;
                    }
                    double kx = std::clamp(k[0].get<double>(), 0.0,
                                           static_cast<double>(std::max(W, 1)));
                    double ky = std::clamp(k[1].get<double>(), 0.0,
                                           static_cast<double>(std::max(H, 1)));
                    double kv = 2.0;
                    if (k.size() >= 3 && k[2].is_number()) kv = k[2].get<double>();
                    kv = std::clamp(kv, 0.0, 2.0);
                    kpts.push_back(json::array({kx, ky, kv}));
                }
                boxes.push_back({{"cls", cls}, {"x", x}, {"y", y}, {"w", w}, {"h", h},
                                 {"kpts", kpts}});
            }
            lb["boxes"] = boxes;
            if (!writeText(lp, lb.dump(2))) { err = "标注保存失败"; return false; }
            return true;
        }

        if (task == "obb") {
            if (!body.contains("obbs") || !body["obbs"].is_array()) {
                err = "缺少 obbs 数组";
                return false;
            }
            json obbs = json::array();
            for (const auto& o : body["obbs"]) {
                if (!o.is_object()) continue;
                const int cls = o.value("cls", -1);
                if (cls < 0 || (classCount > 0 && cls >= classCount)) {
                    err = "旋转框的类别索引非法";
                    return false;
                }
                double cx = o.value("cx", 0.0), cy = o.value("cy", 0.0);
                double w = o.value("w", 0.0), h = o.value("h", 0.0);
                double angle = o.value("angle", 0.0);
                if (!(w > 1.0) || !(h > 1.0)) continue;
                if (W > 0) cx = std::clamp(cx, 0.0, static_cast<double>(W));
                if (H > 0) cy = std::clamp(cy, 0.0, static_cast<double>(H));
                // 角度归一到 (-90, 90]
                double a = std::fmod(angle + 90.0, 180.0);
                if (a < 0) a += 180.0;
                a -= 90.0;
                if (a <= -90.0) a += 180.0;
                obbs.push_back({{"cls", cls}, {"cx", cx}, {"cy", cy},
                                {"w", w}, {"h", h}, {"angle", a}});
            }
            lb["obbs"] = obbs;
            if (!writeText(lp, lb.dump(2))) { err = "标注保存失败"; return false; }
            return true;
        }

        if (task == "classify") {
            if (!body.contains("classId")) { err = "缺少 classId"; return false; }
            int cid = body["classId"].is_number_integer() ? body["classId"].get<int>() : -1;
            if (cid < 0) cid = -1;
            if (cid >= classCount) { err = "类别索引越界"; return false; }
            lb["classId"] = cid;
            if (!writeText(lp, lb.dump(2))) { err = "标注保存失败"; return false; }
            return true;
        }

        if (task == "segment") {
            if (!body.contains("polygons") || !body["polygons"].is_array()) {
                err = "缺少 polygons 数组";
                return false;
            }
            json polys = json::array();
            for (const auto& p : body["polygons"]) {
                if (!p.is_object()) continue;
                const int cls = p.value("cls", -1);
                if (cls < 0 || (classCount > 0 && cls >= classCount)) {
                    err = "多边形的类别索引非法";
                    return false;
                }
                if (!p.contains("points") || !p["points"].is_array()) {
                    err = "多边形缺少 points 数组";
                    return false;
                }
                json pts = json::array();
                for (const auto& pt : p["points"]) {
                    if (!pt.is_array() || pt.size() < 2 ||
                        !pt[0].is_number() || !pt[1].is_number()) continue;
                    double x = pt[0].get<double>(), y = pt[1].get<double>();
                    x = std::clamp(x, 0.0, static_cast<double>(std::max(W, 1)));
                    y = std::clamp(y, 0.0, static_cast<double>(std::max(H, 1)));
                    pts.push_back(json::array({x, y}));
                }
                if (pts.size() < 3) {
                    err = "多边形至少需要 3 个点";
                    return false;
                }
                polys.push_back({{"cls", cls}, {"points", pts}});
            }
            lb["polygons"] = polys;
            if (!writeText(lp, lb.dump(2))) { err = "标注保存失败"; return false; }
            return true;
        }

        // detect（默认）
        if (!body.contains("boxes") || !body["boxes"].is_array()) {
            err = "缺少 boxes 数组";
            return false;
        }
        json boxes = json::array();
        for (const auto& b : body["boxes"]) {
            if (!b.is_object()) continue;
            const int cls = b.value("cls", -1);
            if (cls < 0 || (classCount > 0 && cls >= classCount)) {
                err = "框的类别索引非法";
                return false;
            }
            double x = b.value("x", 0.0), y = b.value("y", 0.0);
            double w = b.value("w", 0.0), h = b.value("h", 0.0);
            if (!(w > 0.5) || !(h > 0.5)) continue;
            x = std::max(0.0, x);
            y = std::max(0.0, y);
            if (W > 0) { w = std::min(w, W - x); }
            if (H > 0) { h = std::min(h, H - y); }
            if (w <= 0.5 || h <= 0.5) continue;
            boxes.push_back({{"cls", cls}, {"x", x}, {"y", y}, {"w", w}, {"h", h}});
        }
        lb["boxes"] = boxes;
        if (!writeText(lp, lb.dump(2))) { err = "标注保存失败"; return false; }
        return true;
    }

private:
    static std::string trim(const std::string& s) {
        size_t a = 0, b = s.size();
        while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
        return s.substr(a, b - a);
    }

    static std::string extOf(const std::string& name) {
        auto pos = name.find_last_of('.');
        if (pos == std::string::npos) return "";
        std::string e = name.substr(pos);
        for (auto& c : e) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return e;
    }

    static std::string mimeOfExt(const std::string& ext) {
        if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
        if (ext == ".png") return "image/png";
        if (ext == ".bmp") return "image/bmp";
        return "application/octet-stream";
    }

    std::string pathOf(const std::string& id, const std::string& rel) const {
        return dir_ + "/" + id + "/" + rel;
    }

    json readJson(const std::string& path) const {
        std::ifstream ifs(fs::u8path(path), std::ios::binary);
        if (!ifs) return nullptr;
        try {
            json j;
            ifs >> j;
            return j;
        } catch (...) {
            return nullptr;
        }
    }

    bool writeText(const std::string& path, const std::string& text) const {
        std::ofstream ofs(fs::u8path(path), std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        return static_cast<bool>(ofs);
    }

    // 返回 images 目录下 (uid, ext) 列表，按 uid 升序
    std::vector<std::pair<std::string, std::string>> imageFiles(const std::string& id) const {
        std::vector<std::pair<std::string, std::string>> out;
        std::error_code ec;
        for (const auto& e : fs::directory_iterator(fs::u8path(dir_ + "/" + id + "/images"), ec)) {
            if (ec) break;
            if (!e.is_regular_file()) continue;
            const std::string ext = e.path().extension().string();
            const std::string uid = e.path().stem().string();
            if (!validId(uid)) continue;
            out.emplace_back(uid, ext);
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    bool imageFileExists(const std::string& id, const std::string& uid,
                         std::error_code& ec) const {
        for (const auto& item : imageFiles(id)) {
            if (item.first == uid) return true;
        }
        return false;
    }

    mutable std::mutex m_;
    std::string dir_;
};

} // namespace ops
