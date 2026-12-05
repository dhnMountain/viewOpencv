#include "session.h"
#include "system.h"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cctype>
#include <filesystem>

Session::Session() {
    graph_ = json::parse(R"({
      "nodes": [
        {"id":"n1","op":"gray"},
        {"id":"n2","op":"gaussian","params":{"ksize":5,"sigma":1.2}},
        {"id":"n3","op":"canny","params":{"low":100,"high":200}}
      ],
      "edges": [
        {"source":"n1","target":"n2"},
        {"source":"n2","target":"n3"}
      ]
    })");
    std::string err;
    pipe_.compile(graph_, err);
}

void Session::setImage(const cv::Mat& image, const std::string& name) {
    // 旧播放器的 close() 含线程 join（可能阻塞在文件 IO/解码），
    // 必须在锁外做，否则换源期间全部请求在 m_ 上排队
    std::unique_ptr<VideoPlayer> old;
    {
        std::lock_guard<std::mutex> lk(m_);
        old = std::move(video_);
        src_ = image.clone();
        lastOut_.release();
        frameId_ = 0;
        sourceName_ = name;
    }
    if (old) old->close();   // 锁外 join，析构随 unique_ptr 完成
}

bool Session::openVideo(const std::string& path, std::string& err) {
    auto player = std::make_unique<VideoPlayer>();
    if (!player->open(path, err)) return false;
    std::lock_guard<std::mutex> lk(m_);
    video_ = std::move(player);
    src_.release();
    lastOut_.release();
    frameId_ = 0;
    sourceName_ = path;
    return true;
}

// 文件夹图片序列：按文件名排序后当作序列帧，复用视频的播放/暂停/seek
bool Session::openSequence(const std::string& dir, double fps, std::string& err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(fs::u8path(dir), ec)) {
        err = "目录不存在: " + dir;
        return false;
    }
    std::vector<std::string> files;
    for (const auto& e : fs::directory_iterator(fs::u8path(dir), ec)) {
        if (!e.is_regular_file()) continue;
        std::string ext = e.path().extension().string();
        for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp")
            files.push_back(e.path().string());
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        err = "目录里没有图片: " + dir;
        return false;
    }

    auto player = std::make_unique<VideoPlayer>();
    if (!player->openSequence(files, fps, "sequence:" + dir, err)) return false;
    // close() 含 join，放锁外（与 setImage 同理），锁内只做指针替换
    std::unique_ptr<VideoPlayer> old;
    {
        std::lock_guard<std::mutex> lk(m_);
        old = std::move(video_);
        video_ = std::move(player);
        src_.release();
        lastOut_.release();
        frameId_ = 0;
        sourceName_ = "sequence:" + dir;
    }
    if (old) old->close();
    return true;
}

bool Session::isSequence() const {
    std::lock_guard<std::mutex> lk(m_);
    return video_ && video_->isOpen() && video_->isSequence();
}

bool Session::isVideo() const {
    std::lock_guard<std::mutex> lk(m_);
    return video_ && video_->isOpen();
}

bool Session::hasSource() const {
    std::lock_guard<std::mutex> lk(m_);
    if (video_ && video_->isOpen()) return true;
    return !src_.empty();
}

bool Session::videoPlaying() const {
    std::lock_guard<std::mutex> lk(m_);
    return video_ && video_->isOpen() && video_->playing();
}

double Session::videoFps() const {
    std::lock_guard<std::mutex> lk(m_);
    return video_ ? video_->fps() : 0.0;
}

json Session::sourceState() const {
    std::lock_guard<std::mutex> lk(m_);
    if (video_ && video_->isOpen()) {
        json j = video_->state();
        j["name"] = sourceName_;
        return j;
    }
    if (!src_.empty()) {
        return {{"type", "image"}, {"width", src_.cols}, {"height", src_.rows},
                {"channels", src_.channels()}, {"name", sourceName_}};
    }
    return {{"type", "none"}};
}

std::string Session::control(const std::string& action, const json& body) {
    std::lock_guard<std::mutex> lk(m_);
    if (!video_ || !video_->isOpen()) {
        if (action == "reprocess") return {};
        return "当前不是视频源";
    }
    if (action == "play") video_->play();
    else if (action == "pause") video_->pause();
    else if (action == "toggle") {
        if (video_->playing()) video_->pause();
        else video_->play();
    } else if (action == "seek") {
        video_->seek(body.value("frame", 0));
    } else if (action == "step") {
        video_->step(body.value("delta", 1));
    } else if (action == "loop") {
        video_->setLoop(body.value("loop", true));
    } else if (action == "reprocess") {
        // 交给调用方推帧
    } else {
        return "未知 action: " + action;
    }
    return {};
}

cv::Mat Session::sourceImage() {
    std::lock_guard<std::mutex> lk(m_);
    if (video_ && video_->isOpen()) {
        int idx = 0;
        return video_->latest(idx);
    }
    return src_;
}

std::string Session::setGraph(const json& graph) {
    Pipeline next;
    std::string err;
    if (!next.compile(graph, err)) return err;
    // 预览节点只影响“推给前端的图像”，不影响管线终点和下游执行。
    // 节点被删除/改名后静默回退到真实终点。
    std::string preview = graph.value("previewNode", "");
    if (!preview.empty() && !next.hasNode(preview)) preview.clear();
    std::lock_guard<std::mutex> lk(m_);
    pipe_ = std::move(next);
    graph_ = graph;
    previewNode_ = std::move(preview);
    lastStats_ = json::object();
    return {};
}

std::string Session::patchParams(const std::string& nodeId, const json& params) {
    std::lock_guard<std::mutex> lk(m_);
    Node* node = pipe_.find(nodeId);
    if (!node) return "节点不存在: " + nodeId;

    if (graph_.contains("nodes")) {
        for (auto& n : graph_["nodes"]) {
            if (n.value("id", "") == nodeId) {
                if (!n.contains("params") || !n["params"].is_object()) n["params"] = json::object();
                for (auto it = params.begin(); it != params.end(); ++it) n["params"][it.key()] = it.value();
                node->setParams(n["params"]);
                break;
            }
        }
    }
    return {};
}

json Session::graph() const {
    std::lock_guard<std::mutex> lk(m_);
    return graph_;
}

json Session::lastStats() const {
    std::lock_guard<std::mutex> lk(m_);
    return lastStats_;
}

bool Session::encodeFrame(std::string& jpeg, json& stats, std::string& err) {
    std::lock_guard<std::mutex> lk(m_);
    err.clear();

    cv::Mat frame;
    bool isVid = false;
    int vIdx = 0;
    if (video_ && video_->isOpen()) {
        frame = video_->latest(vIdx);
        isVid = true;
    } else {
        frame = src_;
    }
    if (frame.empty()) {
        err = "尚未加载图像或视频";
        return false;
    }

    // OpenCL 开关是线程局部的，处理线程需要按当前设置重新下发
    sysinfo::applyOpenCLToCurrentThread();

    cv::Mat sinkOut;
    json st;
    std::string runErr;
    if (!pipe_.run(frame, sinkOut, st, runErr)) {
        err = runErr;
        return false;
    }

    // 完整管线照常执行到终点；这里只把“推给前端的图像”换成被选中的中间节点。
    cv::Mat out = sinkOut;
    if (!previewNode_.empty()) {
        cv::Mat pv = pipe_.outputOf(previewNode_);
        if (!pv.empty()) out = pv;
    }

    std::vector<uchar> buf;
    std::vector<int> params{cv::IMWRITE_JPEG_QUALITY, 85};
    if (!cv::imencode(".jpg", out, buf, params) || buf.empty()) {
        err = "JPEG 编码失败";
        return false;
    }

    jpeg.assign(reinterpret_cast<const char*>(buf.data()), buf.size());
    lastOut_ = out;
    ++frameId_;
    st["frameId"] = frameId_;
    st["previewNode"] = previewNode_;
    st["width"] = out.cols;
    st["height"] = out.rows;
    st["srcWidth"] = frame.cols;
    st["srcHeight"] = frame.rows;
    st["channels"] = out.channels();
    st["jpegBytes"] = static_cast<int>(buf.size());
    st["source"] = isVid ? "video" : "image";
    if (isVid) st["frameIndex"] = vIdx;
    lastStats_ = st;
    stats = st;
    return true;
}

cv::Mat Session::lastOutput() const {
    std::lock_guard<std::mutex> lk(m_);
    return lastOut_;
}

cv::Mat Session::lastNodeOutput(const std::string& nodeId) {
    std::lock_guard<std::mutex> lk(m_);
    return pipe_.outputOf(nodeId);
}
