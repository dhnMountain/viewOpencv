#pragma once
// 内置「多目标不规则矩形特征匹配（360°运动视频）」示例的后端实时生成器。
// 每次生成 360 帧、10fps：每帧 4 个不规则四边形，角度和位置各不相同，
// 四者在整段视频中各自旋转/漂移。同时输出 PNG 帧、MP4、模板和逐帧真值。
#include "contour_motion.h"

#include <opencv2/geometry/2d.hpp>   // OpenCV 5: getRotationMatrix2D 在 geometry 模块

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace examples {

// 与静态示例 tools/gen_demo_samples.py 中的 irregular_quad() 同形：
// 190x140 深色底上的非对称亮色多边形，右侧带缺口，左上方有亮斑。
struct FeatureMark {
    cv::Mat image;
    cv::Mat mask;
};

inline FeatureMark makeFeatureMark() {
    constexpr int W = 190, H = 140;
    const std::vector<cv::Point> poly = {
        {18, 92}, {30, 24}, {96, 10}, {170, 34},
        {158, 102}, {118, 130}, {54, 116}};
    const std::vector<cv::Point> notch = {
        {120, 34}, {170, 34}, {170, 62}, {142, 58}};
    FeatureMark m;
    m.image = cv::Mat(H, W, CV_8UC3, cv::Scalar(48, 44, 42));
    m.mask = cv::Mat::zeros(H, W, CV_8UC1);
    const std::vector<std::vector<cv::Point>> polys{poly};
    cv::fillPoly(m.image, polys, cv::Scalar(214, 208, 205), cv::LINE_AA);
    cv::fillPoly(m.mask, polys, cv::Scalar(255), cv::LINE_AA);
    const std::vector<std::vector<cv::Point>> notches{notch};
    cv::fillPoly(m.image, notches, cv::Scalar(48, 44, 42), cv::LINE_AA);
    cv::polylines(m.image, poly, true, cv::Scalar(28, 24, 24), 2, cv::LINE_AA);
    cv::circle(m.image, cv::Point(46, 52), 8, cv::Scalar(244, 240, 238),
               cv::FILLED, cv::LINE_AA);
    return m;
}

inline double featureNorm360(double a) {
    a = std::fmod(a, 360.0);
    if (a < 0.0) a += 360.0;
    if (a > 359.999) a = 0.0;
    return a;
}

inline double featureNormSigned(double a) {
    a = std::fmod(a + 180.0, 360.0);
    if (a < 0.0) a += 360.0;
    return a - 180.0;
}

inline MotionVideoResult generateFeatureMotion(const std::string& dataRoot) {
    namespace fs = std::filesystem;
    MotionVideoResult res;
    constexpr int W = 1280, H = 800;
    constexpr int FRAMES = 360;
    constexpr int OBJECTS = 4;
    constexpr double FPS = 10.0;
    constexpr double ANGLE_STEP = 5.0;
    motionProgressReset(FRAMES);
    auto fail = [&](const std::string& msg) {
        res.error = msg;
        motionProgressFinish(false, msg);
        return res;
    };
    try {
        motionProgressUpdate(1, "准备输出目录");
        const fs::path root = fs::u8path(dataRoot);
        const fs::path framesDir = root / "sequences" / "feature_motion_360";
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
            if (name.rfind("feature_motion_demo_", 0) == 0 &&
                e.path().extension() == ".mp4") {
                std::error_code rec;
                fs::remove(e.path(), rec);
            }
        }

        const auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
        const std::string videoName =
            "feature_motion_demo_" + std::to_string(stamp) + ".mp4";
        const fs::path videoPath = videosDir / videoName;
        cv::VideoWriter writer(videoPath.u8string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                               FPS, cv::Size(W, H));
        if (!writer.isOpened()) return fail("无法创建示例视频编码器");

        motionProgressUpdate(4, "绘制不规则矩形模板");
        FeatureMark mark = makeFeatureMark();
        const fs::path markPath = framesDir / "mark.png";
        if (!cv::imwrite(markPath.u8string(), mark.image)) {
            return fail("无法写入特征模板: " + markPath.u8string());
        }

        // 4 个目标分居四角区域，位置做小范围漂移，互不重叠。
        const double baseX[OBJECTS] = {260.0, 1020.0, 260.0, 1020.0};
        const double baseY[OBJECTS] = {210.0, 210.0, 590.0, 590.0};
        const double orbitX[OBJECTS] = {22.0, 26.0, 24.0, 20.0};
        const double orbitY[OBJECTS] = {14.0, 16.0, 12.0, 18.0};
        const double phase[OBJECTS] = {0.0, 1.7, 3.1, 4.6};
        const double anglePhase[OBJECTS] = {0.0, 65.0, 130.0, 195.0};
        const double angleRate[OBJECTS] = {0.75, -0.50, 1.00, -1.25};

        nlohmann::json truth;
        truth["fps"] = FPS;
        truth["width"] = W;
        truth["height"] = H;
        truth["frameCount"] = FRAMES;
        truth["objectsPerFrame"] = OBJECTS;
        truth["angleStep"] = ANGLE_STEP;
        truth["angleKind"] = "multi_irregular_quad";
        truth["frames"] = nlohmann::json::array();

        const cv::Point2f markCenter(95.0f, 70.0f);
        motionProgressUpdate(6, "绘制并编码视频帧", 0);
        for (int fi = 0; fi < FRAMES; ++fi) {
            cv::Mat frame(H, W, CV_8UC3);
            cv::randu(frame, cv::Scalar(38, 40, 44), cv::Scalar(50, 52, 56));

            nlohmann::json targets = nlohmann::json::array();
            std::vector<double> usedAngles;
            for (int i = 0; i < OBJECTS; ++i) {
                const double t = 2.0 * CV_PI * fi / static_cast<double>(FRAMES);
                const double cx = baseX[i] + orbitX[i] * std::sin(2.0 * t + phase[i]);
                const double cy = baseY[i] + orbitY[i] * std::cos(3.0 * t + phase[i] * 1.3);
                double rot = std::round((anglePhase[i] + angleRate[i] * fi) / ANGLE_STEP) *
                             ANGLE_STEP;
                rot = featureNorm360(rot);
                // 保证同一帧 4 个目标的角度互不相同。
                for (double prev : usedAngles) {
                    if (std::abs(featureNormSigned(rot - prev)) < 1e-6) {
                        rot = featureNorm360(rot + ANGLE_STEP);
                    }
                }
                usedAngles.push_back(rot);

                cv::Mat M = cv::getRotationMatrix2D(markCenter, rot, 1.0);
                M.at<double>(0, 2) += cx - markCenter.x;
                M.at<double>(1, 2) += cy - markCenter.y;
                cv::Mat rotMark, rotMask;
                cv::warpAffine(mark.image, rotMark, M, cv::Size(W, H), cv::INTER_LINEAR,
                               cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
                cv::warpAffine(mark.mask, rotMask, M, cv::Size(W, H), cv::INTER_NEAREST,
                               cv::BORDER_CONSTANT, cv::Scalar(0));
                rotMark.copyTo(frame, rotMask);

                const double imageAngle = featureNormSigned(-rot);
                targets.push_back({
                    {"index", i + 1},
                    {"center", {std::round(cx * 100.0) / 100.0,
                                std::round(cy * 100.0) / 100.0}},
                    {"rotation", std::round(rot * 100.0) / 100.0},
                    {"angle", std::round(imageAngle * 100.0) / 100.0},
                    {"angle360", std::round(featureNorm360(-rot) * 100.0) / 100.0}
                });
            }

            std::ostringstream fn;
            fn << "frame_" << std::setw(4) << std::setfill('0') << fi << ".png";
            const std::string fname = fn.str();
            cv::imwrite((framesDir / fname).u8string(), frame);
            writer.write(frame);

            truth["frames"].push_back({
                {"file", fname},
                {"frameIndex", fi},
                {"targets", std::move(targets)}
            });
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
            {"objectsPerFrame", OBJECTS}, {"angleStep", ANGLE_STEP},
            {"angleKind", "multi_irregular_quad"}};
        std::ofstream sf(fs::u8path((framesDir / "sequence.json").u8string()),
                         std::ios::binary);
        if (sf) sf << seq.dump(2);

        res.ok = true;
        res.videoPath = fs::absolute(videoPath).u8string();
        res.videoName = videoName;
        res.framesDir = fs::absolute(framesDir).u8string();
        res.templatePath = fs::absolute(markPath).u8string();
        res.markTemplate = mark.image;
        res.width = W;
        res.height = H;
        res.frameCount = FRAMES;
        res.objectCount = OBJECTS;
        res.fps = FPS;
        motionProgressFinish(true);
        return res;
    } catch (const std::exception& e) {
        return fail(std::string("生成多目标特征运动视频失败: ") + e.what());
    }
}

} // namespace examples
