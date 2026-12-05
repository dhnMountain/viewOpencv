#pragma once
#include "calibration_store.h"
#include "param.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace ops {

// 相机去畸变：直接读取几何面板保存的 data/calib/camera.json，
// 可放在轮廓匹配之前，把图像先校正到理想针孔模型。
class CameraUndistortOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"undistort_cam", "相机去畸变", "几何",
                        {mkFloat("alpha", "裁剪系数", 0.0, 1.0, 0.0, 0.05, true)}};
        return i;
    }
    void setParams(const json& p) override { alpha_ = pNum(p, "alpha", 0.0, 0.0, 1.0); }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        const CalibrationSnapshot calib = CalibrationStore::instance().get();
        if (!calib.ok()) {
            out = in;
            stats["error"] = "尚未完成相机标定";
            stats["hit"] = false;
            return;
        }
        cv::Mat K = calib.K.clone();
        if (calib.size.width > 0 && calib.size.height > 0) {
            const double kx = in.cols / static_cast<double>(calib.size.width);
            const double ky = in.rows / static_cast<double>(calib.size.height);
            K.at<double>(0, 0) *= kx;
            K.at<double>(1, 1) *= ky;
            K.at<double>(0, 2) *= kx;
            K.at<double>(1, 2) *= ky;
        }
        cv::Mat Knew;
        try {
            Knew = cv::getOptimalNewCameraMatrix(K, calib.dist, in.size(), alpha_, in.size());
            cv::undistort(in, out, K, calib.dist, Knew);
        } catch (const cv::Exception& e) {
            out = in;
            stats["error"] = std::string("去畸变失败: ") + e.what();
            stats["hit"] = false;
            return;
        }
        stats["hit"] = true;
        stats["alpha"] = alpha_;
        stats["K"] = std::string(cv::format("%.2f/%.2f", K.at<double>(0, 0),
                                             K.at<double>(1, 1)));
    }

private:
    double alpha_ = 0.0;
};

inline void registerCalibOps(Registry& r) {
    r.add("undistort_cam", [] { return std::make_unique<CameraUndistortOp>(); });
}

} // namespace ops
