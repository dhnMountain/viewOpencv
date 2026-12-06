#pragma once
// 平面标定：图像像素坐标 ↔ 世界/机器人平面坐标。
//
//   2 点：相似变换（平移 + 旋转 + 均匀尺度）
//   3 点：仿射
//   4 点：单应（透视）
//   N 点：最小二乘仿射/单应
//
// 标定结果保存到 data/calib/plane/<id>.json，供 calib_transform 节点使用。
// 相机内参/去畸变仍由 calibration_store.h 与 undistort_cam 负责，两者独立。

#include <nlohmann/json.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace plane_calib {

namespace fs = std::filesystem;

inline std::string nowMs() {
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    return std::to_string(ms);
}

inline std::string sanitizeId(const std::string& id) {
    std::string out;
    for (unsigned char c : id) {
        if (std::isalnum(c) || c == '-' || c == '_') out.push_back(static_cast<char>(c));
        else if (c == ' ' || c == '.') out.push_back('_');
    }
    if (out.size() > 64) out.resize(64);
    return out.empty() ? "default" : out;
}

inline bool readPointArray(const json& a, std::vector<cv::Point2d>& out) {
    out.clear();
    if (!a.is_array()) return false;
    for (const auto& p : a) {
        double x = 0.0, y = 0.0;
        if (p.is_array() && p.size() >= 2) {
            if (!p[0].is_number() || !p[1].is_number()) return false;
            x = p[0].get<double>();
            y = p[1].get<double>();
        } else if (p.is_object()) {
            x = p.value("x", 0.0);
            y = p.value("y", 0.0);
        } else {
            return false;
        }
        if (!std::isfinite(x) || !std::isfinite(y)) return false;
        out.emplace_back(x, y);
    }
    return !out.empty();
}

inline std::vector<cv::Point2f> toPtsF(const std::vector<cv::Point2d>& p) {
    std::vector<cv::Point2f> out;
    out.reserve(p.size());
    for (const auto& q : p) out.emplace_back(static_cast<float>(q.x), static_cast<float>(q.y));
    return out;
}

inline json matToArray(const cv::Mat& m) {
    json a = json::array();
    for (int r = 0; r < m.rows; ++r) {
        json row = json::array();
        for (int c = 0; c < m.cols; ++c) row.push_back(m.at<double>(r, c));
        a.push_back(std::move(row));
    }
    return a;
}

inline bool applyH(const cv::Mat& H, double u, double v, double& x, double& y) {
    if (H.rows != 3 || H.cols != 3) return false;
    const double w = H.at<double>(2, 0) * u + H.at<double>(2, 1) * v + H.at<double>(2, 2);
    if (std::abs(w) < 1e-12) return false;
    x = (H.at<double>(0, 0) * u + H.at<double>(0, 1) * v + H.at<double>(0, 2)) / w;
    y = (H.at<double>(1, 0) * u + H.at<double>(1, 1) * v + H.at<double>(1, 2)) / w;
    return std::isfinite(x) && std::isfinite(y);
}

inline bool solveSimilarity2(const std::vector<cv::Point2d>& img,
                             const std::vector<cv::Point2d>& world,
                             cv::Mat& H, double& scale, double& rotationDeg,
                             std::string& err) {
    const cv::Point2d dp = img[1] - img[0];
    const cv::Point2d dw = world[1] - world[0];
    const double lp = std::hypot(dp.x, dp.y);
    const double lw = std::hypot(dw.x, dw.y);
    if (lp < 1e-9 || lw < 1e-9) { err = "两点距离太小，无法求解尺度"; return false; }
    scale = lw / lp;
    const double theta = std::atan2(dw.y, dw.x) - std::atan2(dp.y, dp.x);
    const double c = std::cos(theta), s = std::sin(theta);
    cv::Mat R = (cv::Mat_<double>(2, 2) << c, -s, s, c);
    const cv::Point2d t = world[0] - cv::Point2d(
        scale * (R.at<double>(0, 0) * img[0].x + R.at<double>(0, 1) * img[0].y),
        scale * (R.at<double>(1, 0) * img[0].x + R.at<double>(1, 1) * img[0].y));
    H = cv::Mat::eye(3, 3, CV_64F);
    H.at<double>(0, 0) = scale * R.at<double>(0, 0);
    H.at<double>(0, 1) = scale * R.at<double>(0, 1);
    H.at<double>(0, 2) = t.x;
    H.at<double>(1, 0) = scale * R.at<double>(1, 0);
    H.at<double>(1, 1) = scale * R.at<double>(1, 1);
    H.at<double>(1, 2) = t.y;
    rotationDeg = theta * 180.0 / CV_PI;
    return true;
}

// Umeyama 相似变换（无反射），用于 3 点以上的相似标定。
inline bool solveSimilarityN(const std::vector<cv::Point2d>& img,
                             const std::vector<cv::Point2d>& world,
                             cv::Mat& H, double& scale, double& rotationDeg,
                             std::string& err) {
    const size_t n = img.size();
    cv::Point2d muP(0, 0), muW(0, 0);
    for (size_t i = 0; i < n; ++i) {
        muP += img[i]; muW += world[i];
    }
    muP *= 1.0 / static_cast<double>(n);
    muW *= 1.0 / static_cast<double>(n);
    cv::Mat sigma = cv::Mat::zeros(2, 2, CV_64F);
    double varP = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const cv::Point2d p = img[i] - muP;
        const cv::Point2d w = world[i] - muW;
        sigma.at<double>(0, 0) += w.x * p.x;
        sigma.at<double>(0, 1) += w.x * p.y;
        sigma.at<double>(1, 0) += w.y * p.x;
        sigma.at<double>(1, 1) += w.y * p.y;
        varP += p.x * p.x + p.y * p.y;
    }
    if (varP < 1e-12) { err = "图像点分布退化，无法求解相似变换"; return false; }
    cv::SVD svd(sigma, cv::SVD::FULL_UV);
    cv::Mat S = cv::Mat::eye(2, 2, CV_64F);
    if (cv::determinant(sigma) < 0.0) S.at<double>(1, 1) = -1.0;
    cv::Mat R = svd.u * S * svd.vt;
    const double traceDS = svd.w.at<double>(0) * S.at<double>(0, 0) +
                           svd.w.at<double>(1) * S.at<double>(1, 1);
    scale = traceDS / varP;
    if (!std::isfinite(scale) || scale <= 1e-12) {
        err = "相似变换尺度非法"; return false;
    }
    const cv::Point2d t = muW - cv::Point2d(
        scale * (R.at<double>(0, 0) * muP.x + R.at<double>(0, 1) * muP.y),
        scale * (R.at<double>(1, 0) * muP.x + R.at<double>(1, 1) * muP.y));
    H = cv::Mat::eye(3, 3, CV_64F);
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 2; ++c) H.at<double>(r, c) = scale * R.at<double>(r, c);
    H.at<double>(0, 2) = t.x;
    H.at<double>(1, 2) = t.y;
    rotationDeg = std::atan2(R.at<double>(1, 0), R.at<double>(0, 0)) * 180.0 / CV_PI;
    return true;
}

inline bool solveAffine(const std::vector<cv::Point2d>& img,
                        const std::vector<cv::Point2d>& world,
                        cv::Mat& H, std::string& err) {
    cv::Mat M;
    if (img.size() == 3) {
        const auto pf = toPtsF(img);
        const auto wf = toPtsF(world);
        M = cv::getAffineTransform(pf, wf);
    } else {
        M = cv::estimateAffine2D(toPtsF(img), toPtsF(world), cv::noArray(), cv::LMEDS);
    }
    if (M.empty()) { err = "仿射矩阵求解失败（点共线或退化）"; return false; }
    H = cv::Mat::eye(3, 3, CV_64F);
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 3; ++c) H.at<double>(r, c) = M.at<double>(r, c);
    return true;
}

inline bool solveHomography(const std::vector<cv::Point2d>& img,
                            const std::vector<cv::Point2d>& world,
                            cv::Mat& H, std::string& err) {
    if (img.size() == 4) {
        H = cv::getPerspectiveTransform(toPtsF(img), toPtsF(world));
    } else {
        H = cv::findHomography(toPtsF(img), toPtsF(world), 0);
    }
    if (H.empty() || H.rows != 3 || H.cols != 3) {
        err = "单应矩阵求解失败（点共线或退化）"; return false;
    }
    if (std::abs(cv::determinant(H)) < 1e-12) {
        err = "单应矩阵退化"; return false;
    }
    return true;
}

inline void localScaleRotation(const cv::Mat& H, double u, double v,
                               double& scale, double& rotationDeg) {
    double x0 = 0, y0 = 0, x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    applyH(H, u, v, x0, y0);
    applyH(H, u + 1.0, v, x1, y1);
    applyH(H, u, v + 1.0, x2, y2);
    const double dx = x1 - x0, dy = y1 - y0;
    const double ex = x2 - x0, ey = y2 - y0;
    scale = std::sqrt(std::abs(dx * ey - dy * ex));
    rotationDeg = std::atan2(dy, dx) * 180.0 / CV_PI;
}

// 求解标定。mode: auto / similarity / affine / homography。
inline json solve(const json& body) {
    std::vector<cv::Point2d> img, world;
    if (!readPointArray(body.value("imagePoints", json::array()), img) ||
        !readPointArray(body.value("worldPoints", json::array()), world)) {
        return {{"ok", false}, {"error", "图像点/世界点格式无效"}};
    }
    if (img.size() != world.size()) {
        return {{"ok", false}, {"error", "图像点与世界点数量不一致"}};
    }
    const size_t n = img.size();
    std::string mode = body.value("mode", "auto");
    std::string type = mode;
    if (mode == "auto") {
        if (n == 2) type = "similarity";
        else if (n == 3) type = "affine";
        else if (n >= 4) type = "homography";
        else return {{"ok", false}, {"error", "至少需要 2 对点"}};
    }
    if (type == "similarity" && n < 2)
        return {{"ok", false}, {"error", "相似标定至少需要 2 对点"}};
    if (type == "affine" && n < 3)
        return {{"ok", false}, {"error", "仿射标定至少需要 3 对点"}};
    if (type == "homography" && n < 4)
        return {{"ok", false}, {"error", "单应标定至少需要 4 对点"}};

    cv::Mat H;
    std::string err;
    double scale = 1.0, rotationDeg = 0.0;
    bool ok = false;
    if (type == "similarity") {
        if (n == 2) ok = solveSimilarity2(img, world, H, scale, rotationDeg, err);
        else ok = solveSimilarityN(img, world, H, scale, rotationDeg, err);
    } else if (type == "affine") {
        ok = solveAffine(img, world, H, err);
        if (ok) {
            double cu = 0, cv = 0;
            for (const auto& p : img) { cu += p.x; cv += p.y; }
            localScaleRotation(H, cu / n, cv / n, scale, rotationDeg);
        }
    } else if (type == "homography") {
        ok = solveHomography(img, world, H, err);
        if (ok) {
            double cu = 0, cv = 0;
            for (const auto& p : img) { cu += p.x; cv += p.y; }
            localScaleRotation(H, cu / n, cv / n, scale, rotationDeg);
        }
    } else {
        return {{"ok", false}, {"error", "未知标定类型: " + type}};
    }
    if (!ok) return {{"ok", false}, {"error", err.empty() ? "标定求解失败" : err}};

    json residuals = json::array();
    double sum2 = 0.0, maxRes = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double x = 0, y = 0;
        if (!applyH(H, img[i].x, img[i].y, x, y)) {
            return {{"ok", false}, {"error", "标定矩阵含非法值"}};
        }
        const double r = std::hypot(x - world[i].x, y - world[i].y);
        residuals.push_back(r);
        sum2 += r * r;
        maxRes = std::max(maxRes, r);
    }
    const double rms = std::sqrt(sum2 / static_cast<double>(n));

    return {{"ok", true},
            {"type", type},
            {"mode", mode},
            {"count", static_cast<int>(n)},
            {"matrix", matToArray(H)},
            {"rms", rms},
            {"maxResidual", maxRes},
            {"residuals", residuals},
            {"scale", scale},
            {"rotationDeg", rotationDeg},
            {"unit", body.value("unit", "mm")}};
}

inline bool matrixFromJson(const json& calib, cv::Mat& H, std::string& err);

inline json validate(const json& calib, const json& body) {
    std::vector<cv::Point2d> img, world;
    if (!readPointArray(body.value("imagePoints", json::array()), img) ||
        !readPointArray(body.value("worldPoints", json::array()), world)) {
        return {{"ok", false}, {"error", "图像点/世界点格式无效"}};
    }
    if (img.size() != world.size()) {
        return {{"ok", false}, {"error", "图像点与世界点数量不一致"}};
    }
    cv::Mat H;
    std::string err;
    if (!matrixFromJson(calib, H, err)) return {{"ok", false}, {"error", err}};
    json residuals = json::array();
    double sum2 = 0.0, maxRes = 0.0;
    for (size_t i = 0; i < img.size(); ++i) {
        double x = 0, y = 0;
        if (!applyH(H, img[i].x, img[i].y, x, y))
            return {{"ok", false}, {"error", "校验点无法变换"}};
        const double r = std::hypot(x - world[i].x, y - world[i].y);
        residuals.push_back(r);
        sum2 += r * r;
        maxRes = std::max(maxRes, r);
    }
    return {{"ok", true},
            {"count", static_cast<int>(img.size())},
            {"rms", std::sqrt(sum2 / std::max<size_t>(1, img.size()))},
            {"maxResidual", maxRes},
            {"residuals", residuals}};
}

class PlaneCalibStore {
public:
    static PlaneCalibStore& instance() {
        static PlaneCalibStore s;
        return s;
    }

    void init(const std::string& dir) {
        std::lock_guard<std::mutex> lock(mu_);
        dir_ = dir;
        std::error_code ec;
        fs::create_directories(fs::u8path(dir_), ec);
    }

    json list() const {
        std::lock_guard<std::mutex> lock(mu_);
        json arr = json::array();
        std::error_code ec;
        if (!fs::exists(fs::u8path(dir_), ec)) return arr;
        for (const auto& entry : fs::directory_iterator(fs::u8path(dir_), ec)) {
            if (ec) break;
            if (!entry.is_regular_file()) continue;
            if (entry.path().extension() != ".json") continue;
            try {
                std::ifstream ifs(entry.path());
                json j;
                ifs >> j;
                arr.push_back({{"id", entry.path().stem().u8string()},
                               {"name", j.value("name", entry.path().stem().u8string())},
                               {"type", j.value("type", "")},
                               {"rms", j.value("rms", 0.0)},
                               {"count", j.value("count", 0)},
                               {"scale", j.value("scale", 1.0)},
                               {"rotationDeg", j.value("rotationDeg", 0.0)},
                               {"createdAt", j.value("createdAt", "")},
                               {"updatedAt", j.value("updatedAt", "")}});
            } catch (...) {
            }
        }
        std::sort(arr.begin(), arr.end(), [](const json& a, const json& b) {
            return a.value("name", "") < b.value("name", "");
        });
        return arr;
    }

    bool get(const std::string& id, json& out) const {
        std::lock_guard<std::mutex> lock(mu_);
        return getUnlocked(sanitizeId(id), out);
    }

    bool save(const std::string& idIn, json data, std::string& err) {
        std::lock_guard<std::mutex> lock(mu_);
        const std::string id = sanitizeId(idIn);
        if (dir_.empty()) { err = "标定存储未初始化"; return false; }
        if (!data.is_object()) { err = "标定数据无效"; return false; }
        data["id"] = id;
        if (!data.contains("name") || data["name"].get<std::string>().empty())
            data["name"] = id;
        if (!data.contains("matrix") || !data["matrix"].is_array()) {
            err = "缺少标定矩阵"; return false;
        }
        cv::Mat H;
        try {
            H = cv::Mat::zeros(3, 3, CV_64F);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) {
                    H.at<double>(r, c) = data["matrix"][r][c].get<double>();
                    if (!std::isfinite(H.at<double>(r, c))) throw std::runtime_error("nan");
                }
        } catch (...) {
            err = "标定矩阵格式无效"; return false;
        }
        if (std::abs(cv::determinant(H)) < 1e-12) {
            err = "标定矩阵退化"; return false;
        }
        const std::string now = nowMs();
        if (!data.contains("createdAt")) data["createdAt"] = now;
        data["updatedAt"] = now;
        const fs::path file = fs::u8path(dir_) / fs::u8path(id + ".json");
        const fs::path tmp = fs::u8path(dir_) / fs::u8path(id + ".json.tmp");
        try {
            std::ofstream ofs(tmp, std::ios::binary);
            ofs << data.dump(2);
            ofs.close();
            std::error_code ec;
            fs::rename(tmp, file, ec);
            if (ec) {
                fs::remove(file, ec);
                fs::rename(tmp, file, ec);
            }
            if (ec) { err = "标定写入失败: " + ec.message(); return false; }
        } catch (const std::exception& e) {
            err = std::string("标定写入失败: ") + e.what();
            return false;
        }
        return true;
    }

    bool remove(const std::string& id, std::string& err) {
        std::lock_guard<std::mutex> lock(mu_);
        const fs::path file = fs::u8path(dir_) / fs::u8path(sanitizeId(id) + ".json");
        std::error_code ec;
        if (!fs::exists(file, ec)) { err = "标定不存在"; return false; }
        fs::remove(file, ec);
        if (ec) { err = "删除失败: " + ec.message(); return false; }
        return true;
    }

private:
    bool getUnlocked(const std::string& id, json& out) const {
        if (dir_.empty()) return false;
        const fs::path file = fs::u8path(dir_) / fs::u8path(id + ".json");
        std::error_code ec;
        if (!fs::exists(file, ec)) return false;
        try {
            std::ifstream ifs(file);
            ifs >> out;
            return out.is_object();
        } catch (...) {
            return false;
        }
    }

    mutable std::mutex mu_;
    std::string dir_;
};

inline bool matrixFromJson(const json& calib, cv::Mat& H, std::string& err) {
    if (!calib.contains("matrix") || !calib["matrix"].is_array()) {
        err = "标定缺少矩阵"; return false;
    }
    H = cv::Mat::zeros(3, 3, CV_64F);
    try {
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                H.at<double>(r, c) = calib["matrix"][r][c].get<double>();
    } catch (...) {
        err = "标定矩阵格式无效"; return false;
    }
    return true;
}

} // namespace plane_calib
