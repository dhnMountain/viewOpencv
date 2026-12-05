#pragma once
#include <opencv2/core.hpp>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>

// 给算子访问相机标定的轻量桥。几何面板把内参/畸变写到 data/calib/camera.json，
// 这里每次按需读取，标定后无需重启后端。
struct CalibrationSnapshot {
    cv::Mat K;
    cv::Mat dist;
    cv::Size size;
    bool ok() const { return !K.empty() && !dist.empty(); }
};

class CalibrationStore {
public:
    static CalibrationStore& instance() {
        static CalibrationStore s;
        return s;
    }

    void init(const std::string& dir) {
        std::lock_guard<std::mutex> lk(m_);
        dir_ = dir;
    }

    CalibrationSnapshot get() const {
        std::lock_guard<std::mutex> lk(m_);
        CalibrationSnapshot out;
        if (dir_.empty()) return out;
        std::ifstream ifs(std::filesystem::u8path(dir_ + "/camera.json"), std::ios::binary);
        if (!ifs) return out;
        try {
            nlohmann::json j;
            ifs >> j;
            const nlohmann::json K = j.value("K", nlohmann::json::array());
            const nlohmann::json D = j.value("dist", nlohmann::json::array());
            if (!K.is_array() || K.empty()) return out;
            const int rows = static_cast<int>(K.size());
            const int cols = static_cast<int>(K[0].size());
            out.K = cv::Mat(rows, cols, CV_64F);
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < cols; ++c)
                    out.K.at<double>(r, c) = K[r][c].get<double>();
            if (D.is_array() && !D.empty()) {
                const int dcols = static_cast<int>(D[0].size());
                out.dist = cv::Mat(1, dcols, CV_64F);
                for (int c = 0; c < dcols; ++c) out.dist.at<double>(0, c) = D[0][c].get<double>();
            }
            out.size = cv::Size(j.value("width", 0), j.value("height", 0));
        } catch (...) {
            return {};
        }
        return out;
    }

private:
    mutable std::mutex m_;
    std::string dir_;
};
