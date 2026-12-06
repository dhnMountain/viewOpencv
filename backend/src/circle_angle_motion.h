#pragma once
// 内置「圆角度标定 360°运动视频」示例的后端实时生成器。
// 每次绘制 360 帧、10fps：一块带大/小两个圆孔的矩形件绕中心整周旋转；
// 大圆圆心 → 小圆圆心 的向量方向作为 0~360° 角度。第 0 帧小圆在右侧，角度 0°。
#include "contour_motion.h"

#include <opencv2/geometry/2d.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace examples {

inline MotionVideoResult generateCircleAngleMotion(const std::string& dataRoot) {
    namespace fs = std::filesystem;
    MotionVideoResult res;
    constexpr int W = 1280, H = 800;
    constexpr int FRAMES = 360;
    constexpr double FPS = 10.0;
    constexpr float OFFSET = 160.0f;
    motionProgressReset(FRAMES);
    auto fail = [&](const std::string& msg) {
        res.error = msg;
        motionProgressFinish(false, msg);
        return res;
    };
    try {
        motionProgressUpdate(1, "准备输出目录");
        const fs::path root = fs::u8path(dataRoot);
        const fs::path framesDir = root / "sequences" / "circle_angle_motion_360";
        const fs::path videosDir = root / "videos";
        std::error_code ec;
        fs::create_directories(framesDir, ec);
        fs::create_directories(videosDir, ec);
        if (ec) return fail("无法创建示例输出目录: " + ec.message());
        motionProgressUpdate(2, "清理上一次的帧");
        for (const auto& e : fs::directory_iterator(framesDir, ec)) {
            if (!e.is_regular_file()) continue;
            const std::string name = e.path().filename().string();
            if (name.rfind("frame_", 0) == 0 &&
                (e.path().extension() == ".png" || e.path().extension() == ".jpg")) {
                fs::remove(e.path(), ec);
            }
        }
        for (const auto& e : fs::directory_iterator(videosDir, ec)) {
            if (!e.is_regular_file()) continue;
            const std::string name = e.path().filename().string();
            if (name.rfind("circle_angle_motion_demo_", 0) == 0 &&
                e.path().extension() == ".mp4") {
                std::error_code rec;
                fs::remove(e.path(), rec);
            }
        }

        const auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
        const std::string videoName =
            "circle_angle_motion_demo_" + std::to_string(stamp) + ".mp4";
        const fs::path videoPath = videosDir / videoName;
        cv::VideoWriter writer(videoPath.u8string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                               FPS, cv::Size(W, H));
        if (!writer.isOpened()) return fail("无法创建示例视频编码器");

        const cv::Point center(W / 2, H / 2);
        const cv::Rect body(center.x - 360, center.y - 150, 720, 300);
        const cv::Point largeC(center.x, center.y);
        const cv::Point smallC(center.x + cvRound(OFFSET), center.y);
        constexpr int R_LARGE = 64;
        constexpr int R_SMALL = 24;

        cv::Mat plate = cv::Mat::zeros(H, W, CV_8UC3);
        cv::Mat mask = cv::Mat::zeros(H, W, CV_8UC1);
        cv::rectangle(plate, body, cv::Scalar(208, 212, 218), cv::FILLED, cv::LINE_AA);
        cv::rectangle(mask, body, cv::Scalar(255), cv::FILLED, cv::LINE_AA);
        cv::circle(plate, largeC, R_LARGE, cv::Scalar(44, 46, 50), cv::FILLED, cv::LINE_AA);
        cv::circle(plate, smallC, R_SMALL, cv::Scalar(44, 46, 50), cv::FILLED, cv::LINE_AA);
        // 大/小圆孔作为两个几何圆；矩形外轮廓不会进入 HoughCircles。
        cv::Mat bg(H, W, CV_8UC3);
        cv::randu(bg, cv::Scalar(34, 36, 40), cv::Scalar(48, 50, 54));

        nlohmann::json truth;
        truth["fps"] = FPS;
        truth["width"] = W;
        truth["height"] = H;
        truth["frameCount"] = FRAMES;
        truth["angleMin"] = 0;
        truth["angleMax"] = 359;
        truth["angleKind"] = "circle_pair";
        truth["largeRadius"] = R_LARGE;
        truth["smallRadius"] = R_SMALL;
        truth["frames"] = nlohmann::json::array();

        motionProgressUpdate(6, "绘制并编码视频帧", 0);
        for (int fi = 0; fi < FRAMES; ++fi) {
            const double theta = 360.0 * fi / static_cast<double>(FRAMES);
            const cv::Mat M = cv::getRotationMatrix2D(center, theta, 1.0);
            cv::Mat rotPlate, rotMask;
            cv::warpAffine(plate, rotPlate, M, cv::Size(W, H), cv::INTER_LINEAR,
                           cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
            cv::warpAffine(mask, rotMask, M, cv::Size(W, H), cv::INTER_NEAREST,
                           cv::BORDER_CONSTANT, cv::Scalar(0));
            cv::Mat frame = bg.clone();
            rotPlate.copyTo(frame, rotMask);

            std::vector<cv::Point2f> src = {
                cv::Point2f(static_cast<float>(largeC.x), static_cast<float>(largeC.y)),
                cv::Point2f(static_cast<float>(smallC.x), static_cast<float>(smallC.y))};
            std::vector<cv::Point2f> dst;
            cv::transform(src, dst, M);
            double truthAngle = std::atan2(dst[1].y - dst[0].y,
                                           dst[1].x - dst[0].x) * 180.0 / CV_PI;
            truthAngle = std::fmod(truthAngle + 360.0, 360.0);
            if (truthAngle < 0.01 || truthAngle > 359.99) truthAngle = 0.0;

            const std::string fname = "frame_" +
                std::string(4 - std::min(4, static_cast<int>(std::to_string(fi).size())), '0') +
                std::to_string(fi) + ".png";
            cv::imwrite((framesDir / fname).u8string(), frame);
            writer.write(frame);

            nlohmann::json fj;
            fj["file"] = fname;
            fj["angle"] = std::round(truthAngle * 100.0) / 100.0;
            fj["rotation"] = std::round(theta * 100.0) / 100.0;
            fj["largeCenter"] = {dst[0].x, dst[0].y};
            fj["smallCenter"] = {dst[1].x, dst[1].y};
            truth["frames"].push_back(std::move(fj));
            motionProgressUpdate(6 + (fi + 1) * 82 / FRAMES, "绘制并编码视频帧", fi + 1);
        }
        writer.release();
        motionProgressUpdate(92, "写入真值与序列信息");

        std::ofstream tf(fs::u8path((framesDir / "ground_truth.json").u8string()),
                         std::ios::binary);
        if (tf) tf << truth.dump(2);
        nlohmann::json seq = {
            {"name", framesDir.filename().u8string()},
            {"fps", FPS}, {"width", W}, {"height", H},
            {"frameCount", FRAMES}, {"format", "png"},
            {"angleMin", 0}, {"angleMax", 359}, {"angleStep", 1},
            {"angleKind", "circle_pair"}};
        std::ofstream sf(fs::u8path((framesDir / "sequence.json").u8string()),
                         std::ios::binary);
        if (sf) sf << seq.dump(2);

        res.ok = true;
        res.videoPath = fs::absolute(videoPath).u8string();
        res.videoName = videoName;
        res.framesDir = fs::absolute(framesDir).u8string();
        res.width = W;
        res.height = H;
        res.frameCount = FRAMES;
        res.objectCount = 1;
        res.fps = FPS;
        motionProgressFinish(true);
        return res;
    } catch (const std::exception& e) {
        return fail(std::string("生成圆角度运动视频失败: ") + e.what());
    }
}

} // namespace examples
