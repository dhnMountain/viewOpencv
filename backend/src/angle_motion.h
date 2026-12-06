#pragma once
// 内置「角度定位（运动视频）」示例的后端实时生成器。
// 纯 C++/OpenCV：每次绘制 100 帧、10fps，一个绕中心左右摆动的直角件；
// 同时输出 PNG 帧、MP4 和逐帧真值，供角度定位/回归验证使用。
#include "contour_motion.h"

#include <opencv2/geometry/2d.hpp>   // OpenCV 5: getRotationMatrix2D

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace examples {

inline MotionVideoResult generateAngleMotion(const std::string& dataRoot) {
    namespace fs = std::filesystem;
    MotionVideoResult res;
    constexpr int W = 900, H = 600;
    constexpr int FRAMES = 100;
    constexpr double FPS = 10.0;
    constexpr double MAX_ANGLE = 18.0;
    motionProgressReset(FRAMES);
    auto fail = [&](const std::string& msg) {
        res.error = msg;
        motionProgressFinish(false, msg);
        return res;
    };
    try {
        motionProgressUpdate(1, "准备输出目录");
        const fs::path root = fs::u8path(dataRoot);
        const fs::path framesDir = root / "sequences" / "angle_motion_100";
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

        const auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
        const std::string videoName = "angle_motion_demo_" + std::to_string(stamp) + ".mp4";
        const fs::path videoPath = videosDir / videoName;
        cv::VideoWriter writer(videoPath.u8string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                               FPS, cv::Size(W, H));
        if (!writer.isOpened()) return fail("无法创建示例视频编码器");

        motionProgressUpdate(4, "绘制直角件");
        const cv::Point center(W / 2, H / 2);
        const cv::Rect body(center.x - 300, center.y - 90, 600, 180);
        const cv::Rect leg(center.x - 300, center.y + 90, 70, 100);

        cv::Mat plate = cv::Mat::zeros(H, W, CV_8UC3);
        cv::Mat mask = cv::Mat::zeros(H, W, CV_8UC1);
        cv::rectangle(plate, body, cv::Scalar(205, 210, 216), cv::FILLED, cv::LINE_AA);
        cv::rectangle(mask, body, cv::Scalar(255), cv::FILLED, cv::LINE_AA);
        cv::rectangle(plate, leg, cv::Scalar(205, 210, 216), cv::FILLED, cv::LINE_AA);
        cv::rectangle(mask, leg, cv::Scalar(255), cv::FILLED, cv::LINE_AA);
        // 内部孔/纹理：离上边足够远，卡尺 nearest 仍会选中上边。
        for (const auto& c : std::vector<std::pair<cv::Point, int>>{
                 {{center.x - 100, center.y + 10}, 26},
                 {{center.x + 80, center.y - 15}, 18},
                 {{center.x + 160, center.y + 25}, 22}}) {
            cv::circle(plate, c.first, c.second, cv::Scalar(58, 60, 64), cv::FILLED, cv::LINE_AA);
        }

        cv::Mat bg(H, W, CV_8UC3);
        cv::randu(bg, cv::Scalar(36, 38, 42), cv::Scalar(52, 54, 58));

        nlohmann::json truth;
        truth["fps"] = FPS;
        truth["width"] = W;
        truth["height"] = H;
        truth["frameCount"] = FRAMES;
        truth["maxAngle"] = MAX_ANGLE;
        truth["edge"] = "top";
        truth["frames"] = nlohmann::json::array();

        motionProgressUpdate(6, "绘制并编码视频帧", 0);
        for (int fi = 0; fi < FRAMES; ++fi) {
            const double phase = 2.0 * CV_PI * fi / static_cast<double>(FRAMES - 1);
            const double rot = MAX_ANGLE * std::sin(phase);
            const cv::Mat M = cv::getRotationMatrix2D(center, rot, 1.0);

            cv::Mat rotPlate, rotMask;
            cv::warpAffine(plate, rotPlate, M, cv::Size(W, H), cv::INTER_LINEAR,
                           cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
            cv::warpAffine(mask, rotMask, M, cv::Size(W, H), cv::INTER_NEAREST,
                           cv::BORDER_CONSTANT, cv::Scalar(0));
            cv::Mat frame = bg.clone();
            rotPlate.copyTo(frame, rotMask);

            // 用旋转后的上边端点计算真值角度（图像坐标，顺时针为正）。
            std::vector<cv::Point2f> src = {
                cv::Point2f(static_cast<float>(body.x), static_cast<float>(body.y)),
                cv::Point2f(static_cast<float>(body.x + body.width),
                            static_cast<float>(body.y))};
            std::vector<cv::Point2f> dst;
            cv::transform(src, dst, M);
            const double truthAngle = std::atan2(dst[1].y - dst[0].y,
                                                 dst[1].x - dst[0].x) * 180.0 / CV_PI;

            const std::string fname = "frame_" +
                std::string(4 - std::min(4, static_cast<int>(std::to_string(fi).size())), '0') +
                std::to_string(fi) + ".png";
            cv::imwrite((framesDir / fname).u8string(), frame);
            writer.write(frame);

            nlohmann::json fj;
            fj["file"] = fname;
            fj["angle"] = std::round(truthAngle * 100.0) / 100.0;
            fj["rotation"] = std::round(rot * 100.0) / 100.0;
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
            {"angleMin", -MAX_ANGLE}, {"angleMax", MAX_ANGLE}};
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
        return fail(std::string("生成角度运动视频失败: ") + e.what());
    }
}

} // namespace examples
