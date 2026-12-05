#pragma once
// 内置「轮廓匹配（运动视频）」示例的后端实时生成器。
// 纯 C++/OpenCV：每次调用重新绘制 100 帧、20 个目标，并编码为 10fps MP4。
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <opencv2/geometry/2d.hpp>   // OpenCV 5: getRotationMatrix2D 在 geometry 模块

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace examples {

struct MotionVideoResult {
    bool ok = false;
    std::string error;
    std::string videoPath;
    std::string videoName;
    std::string framesDir;
    std::string templatePath;
    cv::Mat markTemplate;
    int width = 1280;
    int height = 1024;
    int frameCount = 100;
    int objectCount = 20;
    double fps = 10.0;
};

// 生成进度：POST 生成是同步阻塞的，前端另开连接轮询这个状态画进度条。
// 生成本身由端点里的 mutex 串行化，这里只需保证读写安全。
struct MotionProgress {
    std::atomic<int> percent{0};
    std::atomic<int> frameIndex{0};
    std::atomic<int> frameCount{0};
    std::atomic<bool> running{false};
    std::atomic<bool> done{false};
    std::atomic<bool> ok{false};
    std::mutex mtx;
    std::string stage;
    std::string error;
};

inline MotionProgress& motionProgress() {
    static MotionProgress p;
    return p;
}

inline void motionProgressReset(int frames) {
    MotionProgress& p = motionProgress();
    {
        std::lock_guard<std::mutex> lk(p.mtx);
        p.stage = "准备生成";
        p.error.clear();
    }
    p.percent.store(0);
    p.frameIndex.store(0);
    p.frameCount.store(frames);
    p.running.store(true);
    p.done.store(false);
    p.ok.store(false);
}

inline void motionProgressUpdate(int percent, const std::string& stage, int frameIndex = -1) {
    MotionProgress& p = motionProgress();
    p.percent.store(std::clamp(percent, 0, 100));
    if (frameIndex >= 0) p.frameIndex.store(frameIndex);
    std::lock_guard<std::mutex> lk(p.mtx);
    p.stage = stage;
}

inline void motionProgressFinish(bool ok, const std::string& error = {}) {
    MotionProgress& p = motionProgress();
    if (ok) {
        p.percent.store(100);
        std::lock_guard<std::mutex> lk(p.mtx);
        p.stage = "生成完成";
    } else {
        std::lock_guard<std::mutex> lk(p.mtx);
        p.stage = "生成失败";
        p.error = error;
    }
    p.running.store(false);
    p.done.store(true);
    p.ok.store(ok);
}

inline nlohmann::json motionProgressJson() {
    MotionProgress& p = motionProgress();
    nlohmann::json j;
    j["percent"] = p.percent.load();
    j["frameIndex"] = p.frameIndex.load();
    j["frameCount"] = p.frameCount.load();
    j["running"] = p.running.load();
    j["done"] = p.done.load();
    j["ok"] = true;              // API 调用本身成功；生成结果看 success
    j["success"] = p.ok.load();
    std::lock_guard<std::mutex> lk(p.mtx);
    j["stage"] = p.stage;
    j["error"] = p.error;
    return j;
}

inline double motionNormAngle(double a) {
    a = std::fmod(a + 180.0, 360.0);
    if (a < 0.0) a += 360.0;
    return a - 180.0;
}

// 与静态示例一致的圆角阶梯物体：100px 黑体 + 中心 40px 白圆。
// 先画 4 倍超采样多边形，再用高斯模糊 + 阈值做圆角。
inline cv::Mat makeMotionMark() {
    constexpr int AA = 4;
    constexpr int SIDE = 100;
    constexpr int MARGIN = 2;
    constexpr int FOOT = SIDE + MARGIN * 2;   // 104
    constexpr int ROUND = 6;
    const int s = FOOT * AA;
    cv::Mat mask(s, s, CV_8UC1, cv::Scalar(255));
    const int m = MARGIN * AA;
    const int left = m;
    const int right = m + SIDE * AA;
    const int split = left + (SIDE / 2) * AA;
    const int top = m;
    const int bottom = m + SIDE * AA;
    const int mid1 = m + 25 * AA;
    const int mid2 = m + 75 * AA;
    std::vector<cv::Point> poly = {
        {left, top}, {split, top}, {split, mid1}, {right, mid1},
        {right, mid2}, {split, mid2}, {split, bottom}, {left, bottom}};
    std::vector<std::vector<cv::Point>> polys{poly};
    cv::fillPoly(mask, polys, cv::Scalar(0), cv::LINE_AA);
    cv::GaussianBlur(mask, mask, cv::Size(0, 0), ROUND * AA);
    cv::threshold(mask, mask, 128, 255, cv::THRESH_BINARY);
    cv::Mat out;
    cv::cvtColor(mask, out, cv::COLOR_GRAY2BGR);
    const int c = s / 2;
    const int r = 20 * AA;
    cv::circle(out, cv::Point(c, c), r, cv::Scalar(255, 255, 255), -1, cv::LINE_AA);
    return out;
}

// 与视频帧同一渲染管线的模板图（104×104，物体中心在 52,52）。
// 必须由后端一并生成，否则与静态示例模板的圆角/边缘细节不一致，
// 高 minScore（如 0.9）时会明显漏检。
inline cv::Mat makeMotionTemplate() {
    constexpr int AA = 4;
    cv::Mat tpl;
    cv::resize(makeMotionMark(), tpl, cv::Size(104, 104), 0, 0, cv::INTER_LANCZOS4);
    return tpl;
}

inline MotionVideoResult generateContourMotion(const std::string& dataRoot) {
    namespace fs = std::filesystem;
    MotionVideoResult res;
    constexpr int W = 1280, H = 1024;
    constexpr int FRAMES = 100;
    constexpr double FPS = 10.0;
    constexpr int OBJ_COUNT = 20;
    motionProgressReset(FRAMES);
    auto fail = [&](const std::string& msg) {
        res.error = msg;
        motionProgressFinish(false, msg);
        return res;
    };
    try {
        motionProgressUpdate(1, "准备输出目录");
        const fs::path root = fs::u8path(dataRoot);
        const fs::path framesDir = root / "sequences" / "contour_motion_100";
        const fs::path videosDir = root / "videos";
        std::error_code ec;
        fs::create_directories(framesDir, ec);
        fs::create_directories(videosDir, ec);
        if (ec) {
            return fail("无法创建示例输出目录: " + ec.message());
        }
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
        const std::string videoName = "contour_motion_demo_" + std::to_string(stamp) + ".mp4";
        const fs::path videoPath = videosDir / videoName;

        cv::VideoWriter writer(videoPath.u8string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                               FPS, cv::Size(W, H));
        if (!writer.isOpened()) {
            return fail("无法创建示例视频编码器");
        }

        motionProgressUpdate(3, "生成同源模板");
        const cv::Mat base = makeMotionMark();
        const cv::Mat tplMark = makeMotionTemplate();
        const fs::path tplPath = videosDir / "contour_motion_mark.png";
        if (!cv::imwrite(tplPath.u8string(), tplMark)) {
            return fail("无法写入示例模板图");
        }
        res.markTemplate = tplMark;
        res.templatePath = fs::absolute(tplPath).u8string();
        std::mt19937 rng(2026);
        std::uniform_real_distribution<double> uni01(0.0, 1.0);
        auto uniform = [&](double lo, double hi) { return lo + (hi - lo) * uni01(rng); };

        struct Obj {
            int id = 0;
            double bx = 0, by = 0;
            double x = 0, y = 0;
            double vx = 0, vy = 0;
            double angle = 0, omega = 0;
        };
        constexpr int COLS = 5, ROWS = 4;
        constexpr double STEP = 220.0, AMP = 28.0;
        const double x0 = (W - (COLS - 1) * STEP) / 2.0;
        const double y0 = (H - (ROWS - 1) * STEP) / 2.0;
        std::vector<Obj> objs;
        objs.reserve(OBJ_COUNT);
        for (int i = 0; i < OBJ_COUNT; ++i) {
            const int c = i % COLS, r = i / COLS;
            Obj o;
            o.id = i;
            o.bx = x0 + c * STEP;
            o.by = y0 + r * STEP;
            o.x = o.bx + uniform(-AMP, AMP);
            o.y = o.by + uniform(-AMP, AMP);
            o.vx = uniform(25.0, 65.0) * (i % 2 == 0 ? 1.0 : -1.0);
            o.vy = uniform(25.0, 65.0) * ((i / 3) % 2 == 0 ? 1.0 : -1.0);
            o.angle = motionNormAngle(-180.0 + (i * 137) % 360);
            o.omega = (25.0 + (i * 7) % 35) * (i % 3 ? 1.0 : -1.0);
            objs.push_back(o);
        }

        const double dt = 1.0 / FPS;
        nlohmann::json truth;
        truth["fps"] = FPS;
        truth["width"] = W;
        truth["height"] = H;
        truth["frameCount"] = FRAMES;
        truth["objectsPerFrame"] = OBJ_COUNT;
        truth["template"] = "示例·运动视频轮廓";
        truth["objectSize"] = 100;
        truth["frames"] = nlohmann::json::array();

        const cv::Size canvasSize(600, 600);
        const cv::Size patchSize(150, 150);
        motionProgressUpdate(5, "绘制并编码视频帧", 0);
        for (int fi = 0; fi < FRAMES; ++fi) {
            cv::Mat frame(H, W, CV_8UC3, cv::Scalar(255, 255, 255));
            nlohmann::json frameJson;
            frameJson["file"] = "frame_" + std::string(4 - std::min(4, static_cast<int>(std::to_string(fi).size())), '0') +
                                std::to_string(fi) + ".png";
            frameJson["objects"] = nlohmann::json::array();

            for (Obj& o : objs) {
                if (fi > 0) {
                    o.x += o.vx * dt;
                    o.y += o.vy * dt;
                    if (o.x < o.bx - AMP) { o.x = 2 * (o.bx - AMP) - o.x; o.vx = -o.vx; }
                    if (o.x > o.bx + AMP) { o.x = 2 * (o.bx + AMP) - o.x; o.vx = -o.vx; }
                    if (o.y < o.by - AMP) { o.y = 2 * (o.by - AMP) - o.y; o.vy = -o.vy; }
                    if (o.y > o.by + AMP) { o.y = 2 * (o.by + AMP) - o.y; o.vy = -o.vy; }
                    o.angle = motionNormAngle(o.angle + o.omega * dt);
                }

                cv::Mat M = cv::getRotationMatrix2D(cv::Point2f(208.0f, 208.0f),
                                                    static_cast<double>(o.angle), 1.0);
                M.at<double>(0, 2) += 300.0 - 208.0;
                M.at<double>(1, 2) += 300.0 - 208.0;
                cv::Mat rotated;
                cv::warpAffine(base, rotated, M, canvasSize, cv::INTER_CUBIC,
                               cv::BORDER_CONSTANT, cv::Scalar(255, 255, 255));
                cv::Mat patch;
                cv::resize(rotated, patch, patchSize, 0, 0, cv::INTER_LANCZOS4);
                const int px = cvRound(o.x - patchSize.width / 2.0);
                const int py = cvRound(o.y - patchSize.height / 2.0);
                patch.copyTo(frame(cv::Rect(px, py, patchSize.width, patchSize.height)));

                nlohmann::json j;
                j["id"] = o.id;
                j["x"] = std::round(o.x * 100.0) / 100.0;
                j["y"] = std::round(o.y * 100.0) / 100.0;
                j["angle"] = std::round(o.angle * 100.0) / 100.0;
                j["scale"] = 1.0;
                j["w"] = patchSize.width;
                j["h"] = patchSize.height;
                frameJson["objects"].push_back(std::move(j));
            }

            const std::string fname = "frame_" + std::string(4 - std::min(4, static_cast<int>(std::to_string(fi).size())), '0') +
                                      std::to_string(fi) + ".png";
            cv::imwrite((framesDir / fname).u8string(), frame);
            writer.write(frame);
            truth["frames"].push_back(std::move(frameJson));
            motionProgressUpdate(5 + (fi + 1) * 80 / FRAMES, "绘制并编码视频帧", fi + 1);
        }
        motionProgressUpdate(88, "收尾视频编码");
        writer.release();
        motionProgressUpdate(92, "写入真值与序列信息");

        std::ofstream tf(fs::u8path((framesDir / "ground_truth.json").u8string()),
                         std::ios::binary);
        if (tf) tf << truth.dump(2);
        nlohmann::json seq = {
            {"name", framesDir.filename().u8string()},
            {"fps", FPS}, {"width", W}, {"height", H},
            {"frameCount", FRAMES}, {"objectsPerFrame", OBJ_COUNT},
            {"format", "png"}};
        std::ofstream sf(fs::u8path((framesDir / "sequence.json").u8string()),
                         std::ios::binary);
        if (sf) sf << seq.dump(2);

        motionProgressUpdate(98, "整理输出文件");
        res.ok = true;
        res.videoPath = fs::absolute(videoPath).u8string();
        res.videoName = videoName;
        res.framesDir = framesDir.u8string();
        motionProgressFinish(true);
        return res;
    } catch (const std::exception& e) {
        return fail(std::string("生成运动视频失败: ") + e.what());
    }
}

} // namespace examples
