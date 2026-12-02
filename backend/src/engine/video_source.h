#pragma once
#include <opencv2/opencv.hpp>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// 视频播放器：独立读取线程，按 fps 节拍取帧；落后则自然丢帧
class VideoPlayer {
public:
    ~VideoPlayer() { close(); }

    bool open(const std::string& path, std::string& err) {
        close();
        cv::VideoCapture cap;
        if (!cap.open(path, cv::CAP_FFMPEG)) {
            cap.open(path);
        }
        if (!cap.isOpened()) {
            err = "无法打开视频: " + path;
            return false;
        }
        double fps = cap.get(cv::CAP_PROP_FPS);
        if (!(fps > 0.5 && fps < 240)) fps = 25.0;
        int count = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));

        cv::Mat first;
        cap.read(first);
        if (first.empty()) {
            err = "视频没有可读帧: " + path;
            return false;
        }

        {
            std::lock_guard<std::mutex> lk(m_);
            cap_ = std::move(cap);
            latest_ = first;
            idx_ = 0;
            count_ = count > 0 ? count : 1;
            fps_ = fps;
            path_ = path;
            open_ = true;
        }
        playing_ = true;
        loop_ = true;
        run_ = true;
        th_ = std::thread(&VideoPlayer::loop, this);
        return true;
    }

    // 图片序列模式：复用同一套播放/暂停/seek 节拍，只把取帧换成读文件。
    // 这样 VideoBar 与 /api/source/control 全都无需改动。
    bool openSequence(const std::vector<std::string>& files, double fps, const std::string& label,
                      std::string& err) {
        close();
        if (files.empty()) {
            err = "序列为空";
            return false;
        }
        cv::Mat first = cv::imread(files.front());
        if (first.empty()) {
            err = "首帧读取失败: " + files.front();
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            seq_ = files;
            seqMode_ = true;
            latest_ = first;
            idx_ = 0;
            count_ = static_cast<int>(files.size());
            fps_ = (fps > 0.5 && fps < 240) ? fps : 4.0;
            path_ = label;
            open_ = true;
        }
        playing_ = true;
        loop_ = true;
        run_ = true;
        th_ = std::thread(&VideoPlayer::loop, this);
        return true;
    }

    bool isSequence() const { return seqMode_.load(); }
    const std::vector<std::string>& files() const { return seq_; }

    void close() {
        run_ = false;
        playing_ = false;
        if (th_.joinable()) th_.join();
        std::lock_guard<std::mutex> lk(m_);
        if (cap_.isOpened()) cap_.release();
        seq_.clear();
        seqMode_ = false;
        open_ = false;
        latest_.release();
    }

    bool isOpen() const { return open_.load(); }
    bool playing() const { return playing_.load(); }
    void play() { playing_ = true; }
    void pause() { playing_ = false; }
    void setLoop(bool v) { loop_ = v; }

    void seek(int frame) {
        int target = std::clamp(frame, 0, std::max(0, count_.load() - 1));
        seekReq_ = target;
    }
    void step(int delta) { stepReq_ = delta; }

    cv::Mat latest(int& index) {
        std::lock_guard<std::mutex> lk(m_);
        index = idx_;
        return latest_;
    }

    int frameIndex() const { return idx_; }
    int frameCount() const { return count_; }
    double fps() const { return fps_; }

    json state() const {
        json j;
        j["type"] = seqMode_.load() ? "sequence" : "video";
        j["playing"] = playing_.load();
        j["loop"] = loop_.load();
        j["frameIndex"] = idx_.load();
        j["frameCount"] = count_.load();
        j["fps"] = fps_.load();
        {
            std::lock_guard<std::mutex> lk(m_);
            j["path"] = path_;   // path_ 非原子，读取移入锁内
            if (!latest_.empty()) {
                j["width"] = latest_.cols;
                j["height"] = latest_.rows;
            }
        }
        return j;
    }

private:
    void loop() {
        using clock = std::chrono::steady_clock;
        auto nextTick = clock::now();

        while (run_) {
            const bool playing = playing_.load();
            const int seek = seekReq_.exchange(-1);
            const int step = stepReq_.exchange(0);

            if (!playing && seek < 0 && step == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }

            cv::Mat frame;
            {
                std::lock_guard<std::mutex> lk(m_);

                if (seqMode_) {
                    const int n = static_cast<int>(seq_.size());
                    int target = idx_.load();
                    if (seek >= 0) target = seek;
                    else if (step != 0) target = idx_.load() + step;
                    else target = idx_.load() + 1;   // 播放推进一帧

                    if (target >= n) {
                        if (loop_.load() && playing) target = 0;
                        else { playing_ = false; continue; }
                    }
                    target = std::clamp(target, 0, std::max(0, n - 1));
                    frame = cv::imread(seq_[target]);
                    if (frame.empty()) { playing_ = false; continue; }
                    latest_ = frame;
                    idx_ = target;
                } else {
                if (!cap_.isOpened()) break;
                if (seek >= 0) {
                    cap_.set(cv::CAP_PROP_POS_FRAMES, seek);
                } else if (step != 0) {
                    int target = std::max(0, idx_.load() + step);
                    cap_.set(cv::CAP_PROP_POS_FRAMES, target);
                }
                if (!cap_.read(frame) || frame.empty()) {
                    if (loop_.load() && playing) {
                        cap_.set(cv::CAP_PROP_POS_FRAMES, 0);
                        continue;
                    }
                    playing_ = false;
                    continue;
                }
                latest_ = frame;
                int pos = static_cast<int>(cap_.get(cv::CAP_PROP_POS_FRAMES)) - 1;
                idx_ = std::clamp(pos, 0, std::max(0, count_.load() - 1));
                }
            }

            if (!playing) continue;   // 单步/seek 只出一帧

            double intervalMs = 1000.0 / std::max(1.0, fps_.load());
            nextTick += std::chrono::microseconds(static_cast<long long>(intervalMs * 1000.0));
            auto now = clock::now();
            if (nextTick > now) {
                std::this_thread::sleep_until(nextTick);
            } else if (now - nextTick > std::chrono::milliseconds(200)) {
                nextTick = now;   // 落后太多则重新对齐，避免追帧
            }
        }
    }

    mutable std::mutex m_;
    cv::VideoCapture cap_;
    cv::Mat latest_;
    std::thread th_;
    std::atomic<bool> run_{false}, playing_{false}, loop_{true}, open_{false};
    std::atomic<int> idx_{0}, count_{0}, seekReq_{-1}, stepReq_{0};
    std::atomic<double> fps_{25.0};
    std::atomic<bool> seqMode_{false};
    std::vector<std::string> seq_;
    std::string path_;
};
