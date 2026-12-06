#pragma once
// 内置「角度定位（角平分线 360°运动视频）」示例的后端实时生成器。
// 每次绘制 360 帧、10fps：亮 90° 楔形绕中心整周旋转；
// 两条边界是画面中最长的两条直线，角平分线随之旋转 360°。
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

inline MotionVideoResult generateBisectorMotion(const std::string& dataRoot) {
    namespace fs = std::filesystem;
    MotionVideoResult res;
    constexpr int W = 1280, H = 800;
    constexpr int FRAMES = 360;
    constexpr double FPS = 10.0;
    motionProgressReset(FRAMES);
    auto fail = [&](const std::string& msg) {
        res.error = msg;
        motionProgressFinish(false, msg);
        return res;
    };
    try {
        motionProgressUpdate(1, "准备输出目录");
        const fs::path root = fs::u8path(dataRoot);
        const fs::path framesDir = root / "sequences" / "bisector_motion_360";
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
            if (name.rfind("bisector_motion_demo_", 0) == 0 &&
                e.path().extension() == ".mp4") {
                std::error_code rec;
                fs::remove(e.path(), rec);
            }
        }

        const auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
        const std::string videoName = "bisector_motion_demo_" + std::to_string(stamp) + ".mp4";
        const fs::path videoPath = videosDir / videoName;
        cv::VideoWriter writer(videoPath.u8string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                               FPS, cv::Size(W, H));
        if (!writer.isOpened()) return fail("无法创建示例视频编码器");

        const cv::Point2f center(W / 2.0f, H / 2.0f);
        cv::Mat bg(H, W, CV_8UC3);
        cv::randu(bg, cv::Scalar(34, 36, 40), cv::Scalar(48, 50, 54));

        nlohmann::json truth;
        truth["fps"] = FPS;
        truth["width"] = W;
        truth["height"] = H;
        truth["frameCount"] = FRAMES;
        truth["angleMin"] = 0;
        truth["angleMax"] = 359;
        truth["angleKind"] = "bisector";
        truth["includedAngle"] = 90.0;
        truth["frames"] = nlohmann::json::array();

        motionProgressUpdate(6, "绘制并编码视频帧", 0);
        for (int fi = 0; fi < FRAMES; ++fi) {
            const double theta = 360.0 * fi / static_cast<double>(FRAMES);
            const double rad = theta * CV_PI / 180.0;
            const cv::Point2f d1(static_cast<float>(std::cos(rad)),
                                 static_cast<float>(std::sin(rad)));
            const cv::Point2f d2(-d1.y, d1.x);   // 与 d1 成 90°
            constexpr float L = 2400.0f;
            const cv::Point2f bis = d1 + d2;
            const double bisAngle = std::atan2(bis.y, bis.x) * 180.0 / CV_PI;
            const double truthAngle = std::fmod(bisAngle + 360.0, 360.0);

            cv::Mat frame = bg.clone();
            // 亮 90° 楔形：中心 → d1 远端 → d1+d2 远端 → d2 远端。
            std::vector<cv::Point> quad = {
                cv::Point(cvRound(center.x), cvRound(center.y)),
                cv::Point(cvRound(center.x + d1.x * L), cvRound(center.y + d1.y * L)),
                cv::Point(cvRound(center.x + (d1.x + d2.x) * L),
                          cvRound(center.y + (d1.y + d2.y) * L)),
                cv::Point(cvRound(center.x + d2.x * L), cvRound(center.y + d2.y * L))};
            cv::fillConvexPoly(frame, quad, cv::Scalar(208, 212, 218), cv::LINE_AA);
            // 亮区内的圆孔：只增加特征，不产生长直线。
            const cv::Point2f hole = center + cv::Point2f(d1.x + d2.x, d1.y + d2.y) * 220.0f;
            cv::circle(frame, cv::Point(cvRound(hole.x), cvRound(hole.y)), 48,
                       cv::Scalar(44, 46, 50), cv::FILLED, cv::LINE_AA);

            const std::string fname = "frame_" +
                std::string(4 - std::min(4, static_cast<int>(std::to_string(fi).size())), '0') +
                std::to_string(fi) + ".png";
            cv::imwrite((framesDir / fname).u8string(), frame);
            writer.write(frame);

            nlohmann::json fj;
            fj["file"] = fname;
            fj["angle"] = std::round(truthAngle * 100.0) / 100.0;
            fj["rotation"] = std::round(theta * 100.0) / 100.0;
            fj["includedAngle"] = 90.0;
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
            {"angleKind", "bisector"}, {"includedAngle", 90.0}};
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
        return fail(std::string("生成角平分线运动视频失败: ") + e.what());
    }
}

} // namespace examples
