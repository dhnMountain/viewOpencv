#pragma once
#include "engine/pipeline.h"
#include "engine/video_source.h"

#include <memory>
#include <mutex>
#include <string>

class Session {
public:
    Session();

    // ---- 数据源 ----
    void setImage(const cv::Mat& image, const std::string& name = "image");
    bool openVideo(const std::string& path, std::string& err);
    bool openSequence(const std::string& dir, double fps, std::string& err);
    bool isSequence() const;
    bool isVideo() const;
    bool hasSource() const;
    json sourceState() const;
    std::string control(const std::string& action, const json& body);
    cv::Mat sourceImage();          // 原图 / 视频当前帧
    bool videoPlaying() const;
    double videoFps() const;

    // ---- 管线 ----
    std::string setGraph(const json& graph);
    std::string patchParams(const std::string& nodeId, const json& params);
    json graph() const;
    json lastStats() const;

    bool encodeFrame(std::string& jpeg, json& stats, std::string& err);
    cv::Mat lastOutput() const;
    cv::Mat lastNodeOutput(const std::string& nodeId);   // 最近一帧某节点的缓存输出

private:
    mutable std::mutex m_;
    cv::Mat src_;
    std::unique_ptr<VideoPlayer> video_;
    cv::Mat lastOut_;
    Pipeline pipe_;
    json graph_;
    json lastStats_ = json::object();
    int frameId_ = 0;
    std::string sourceName_;
    std::string previewNode_;   // 空 = 预览管线终点；否则预览该中间节点输出
};
