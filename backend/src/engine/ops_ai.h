#pragma once

#include "node.h"
#include "param.h"
#include "yolo_models.h"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace ops {

// YOLOv11 / Ultralytics 导出的 ONNX 目标检测（detect 版式 [1, 4+nc, N]）。
// 预处理按 Ultralytics letterbox（等比缩放 + 114 灰边），后处理手动解码 + 按类别 NMS。
// 推理走 OpenCV DNN（零新增依赖），模型由 YoloModelStore 提供并缓存。
class YoloDetectOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"yolo_detect", "YOLO 目标检测", "识别",
                        {mkModel("aiModel", "模型"),
                         mkFloat("conf", "置信度阈值", 0.05, 0.95, 0.25, 0.05, true),
                         mkFloat("iou", "NMS IoU", 0.05, 0.95, 0.45, 0.05),
                         mkInt("imgsz", "输入尺寸", 320, 1280, 640, "int", "number"),
                         mkInt("maxCount", "最多目标数", 1, 200, 50),
                         mkStr("classFilter", "类别过滤（逗号分隔）", ""),
                         mkBool("draw", "绘制检测框", true)}};
        return i;
    }

    void setParams(const json& p) override {
        model_ = pStr(p, "aiModel", "");
        conf_ = pNum(p, "conf", 0.25, 0.01, 0.99);
        iou_ = pNum(p, "iou", 0.45, 0.01, 0.99);
        imgsz_ = pInt(p, "imgsz", 640, 160, 1280);
        maxCount_ = pInt(p, "maxCount", 50, 1, 200);
        draw_ = pBool(p, "draw", true);
        filter_.clear();
        const std::string raw = pStr(p, "classFilter", "");
        std::string cur;
        const auto flush = [&]() {
            if (cur.empty()) return;
            std::transform(cur.begin(), cur.end(), cur.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            filter_.push_back(cur);
            cur.clear();
        };
        for (char c : raw) {
            if (c == ',' || c == ';' || c == '，') flush();
            else if (c != ' ' && c != '\t') cur.push_back(c);
        }
        flush();
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        out = in;
        if (in.empty()) return;
        if (model_.empty()) {
            stats["error"] = "未选择 YOLO 模型";
            stats["hit"] = false;
            return;
        }

        YoloModelStore::Item item;
        std::string err;
        if (!YoloModelStore::instance().get(model_, item, err)) {
            stats["error"] = err;
            stats["hit"] = false;
            return;
        }
        auto net = YoloModelStore::instance().net(model_, err);
        if (!net) {
            stats["error"] = err;
            stats["hit"] = false;
            return;
        }

        cv::Mat src = (in.channels() == 3) ? in : asBGR(in);
        const int srcW = src.cols, srcH = src.rows;
        const int imgsz = imgsz_;
        const double r = std::min(imgsz / static_cast<double>(srcW),
                                  imgsz / static_cast<double>(srcH));
        const int nw = std::max(1, static_cast<int>(std::lround(srcW * r)));
        const int nh = std::max(1, static_cast<int>(std::lround(srcH * r)));
        const int padL = (imgsz - nw) / 2;
        const int padT = (imgsz - nh) / 2;

        cv::Mat canvas(imgsz, imgsz, CV_8UC3, cv::Scalar(114, 114, 114));
        {
            cv::Mat resized;
            cv::resize(src, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
            resized.copyTo(canvas(cv::Rect(padL, padT, nw, nh)));
        }
        cv::Mat blob;
        cv::dnn::blobFromImage(canvas, blob, 1.0 / 255.0, cv::Size(imgsz, imgsz),
                               cv::Scalar(), true, false);

        cv::Mat raw;
        try {
            net->setInput(blob);
            raw = net->forward();
        } catch (const std::exception& e) {
            stats["error"] = std::string("推理失败（请确认输入尺寸与模型导出一致）: ") + e.what();
            stats["hit"] = false;
            return;
        }
        if (raw.empty() || (raw.dims != 3 && raw.dims != 2)) {
            stats["error"] = "模型输出维度异常：需要 YOLO detect 导出格式 [1, 4+nc, N]";
            stats["hit"] = false;
            return;
        }
        if (raw.dims == 3 && raw.size[1] > raw.size[2]) {
            stats["error"] = "检测到端到端导出（nms=True），请用 nms=False 重新导出 ONNX";
            stats["hit"] = false;
            return;
        }
        if (raw.type() != CV_32F) {
            cv::Mat f;
            raw.convertTo(f, CV_32F);
            raw = f;
        }
        if (!raw.isContinuous()) raw = raw.clone();

        const int C = raw.dims == 3 ? raw.size[1] : raw.size[0];
        const int N = raw.dims == 3 ? raw.size[2] : raw.size[1];
        if (C < 5) {
            stats["error"] = "模型输出通道数异常（C=" + std::to_string(C) + "）";
            stats["hit"] = false;
            return;
        }
        const int nc = C - 4;

        std::vector<std::string> names = item.classes;
        if (static_cast<int>(names.size()) != nc) names.resize(nc);
        for (int c = 0; c < nc; ++c) {
            if (names[c].empty()) names[c] = "class" + std::to_string(c);
        }
        std::vector<char> allow(nc, 1);
        if (!filter_.empty()) {
            for (int c = 0; c < nc; ++c) {
                const std::string idx = std::to_string(c);
                std::string nm = names[c];
                std::transform(nm.begin(), nm.end(), nm.begin(),
                               [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
                allow[c] = 0;
                for (const auto& f : filter_) {
                    if (f == idx || f == nm) { allow[c] = 1; break; }
                }
            }
        }

        struct Det { int cls; float score; cv::Rect box; };
        std::vector<Det> dets;
        const float* base = raw.ptr<float>();
        const float confT = static_cast<float>(conf_);
        for (int i = 0; i < N; ++i) {
            int bestC = -1;
            float bestS = -1.f;
            for (int c = 0; c < nc; ++c) {
                if (!allow[c]) continue;
                const float s = base[static_cast<size_t>(4 + c) * N + i];
                if (s > bestS) { bestS = s; bestC = c; }
            }
            if (bestC < 0 || bestS < confT) continue;
            const float cx = base[static_cast<size_t>(0) * N + i];
            const float cy = base[static_cast<size_t>(1) * N + i];
            const float w  = base[static_cast<size_t>(2) * N + i];
            const float h  = base[static_cast<size_t>(3) * N + i];
            float x1 = static_cast<float>((cx - w / 2.0 - padL) / r);
            float y1 = static_cast<float>((cy - h / 2.0 - padT) / r);
            float x2 = static_cast<float>((cx + w / 2.0 - padL) / r);
            float y2 = static_cast<float>((cy + h / 2.0 - padT) / r);
            x1 = std::clamp(x1, 0.f, static_cast<float>(srcW));
            y1 = std::clamp(y1, 0.f, static_cast<float>(srcH));
            x2 = std::clamp(x2, 0.f, static_cast<float>(srcW));
            y2 = std::clamp(y2, 0.f, static_cast<float>(srcH));
            const int bx = static_cast<int>(std::lround(x1));
            const int by = static_cast<int>(std::lround(y1));
            const int bw = static_cast<int>(std::lround(x2 - x1));
            const int bh = static_cast<int>(std::lround(y2 - y1));
            if (bw < 1 || bh < 1) continue;
            dets.push_back({bestC, bestS, cv::Rect(bx, by, bw, bh)});
        }

        // 按类别分别 NMS，避免不同类别的重叠框互相抑制
        std::map<int, std::vector<std::pair<cv::Rect, float>>> byClass;
        for (const auto& d : dets) byClass[d.cls].push_back({d.box, d.score});
        const float iouT = static_cast<float>(iou_);
        std::vector<Det> kept;
        for (auto& kv : byClass) {
            std::vector<cv::Rect> boxes;
            std::vector<float> scores;
            for (auto& b : kv.second) {
                boxes.push_back(b.first);
                scores.push_back(b.second);
            }
            std::vector<int> idx;
            cv::dnn::NMSBoxes(boxes, scores, confT, iouT, idx);
            for (int k : idx) kept.push_back({kv.first, scores[k], boxes[k]});
        }
        std::sort(kept.begin(), kept.end(),
                  [](const Det& a, const Det& b) { return a.score > b.score; });
        if (static_cast<int>(kept.size()) > maxCount_) kept.resize(maxCount_);

        json byCls = json::object();
        float best = 0.f;
        json boxes = json::array();
        for (const auto& d : kept) {
            byCls[names[d.cls]] = byCls.value(names[d.cls], 0) + 1;
            best = std::max(best, d.score);
            boxes.push_back({{"cls", names[d.cls]}, {"conf", d.score},
                             {"x", d.box.x}, {"y", d.box.y},
                             {"w", d.box.width}, {"h", d.box.height}});
        }
        stats["count"] = static_cast<int>(kept.size());
        stats["hit"] = !kept.empty();
        stats["best"] = best;
        stats["classes"] = byCls;
        stats["boxes"] = boxes;
        stats["model"] = item.name;

        cv::Mat outImg = src.clone();
        if (draw_) {
            for (const auto& d : kept) {
                const cv::Scalar col = colorOf(d.cls);
                cv::rectangle(outImg, d.box, col, 2, cv::LINE_AA);
                std::ostringstream oss;
                oss << names[d.cls] << " " << static_cast<int>(std::lround(d.score * 100));
                const std::string label = oss.str();
                int baseline = 0;
                const double fs = 0.5;
                const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, fs, 1, &baseline);
                int ly = d.box.y - 5;
                if (ly - ts.height < 0) ly = d.box.y + ts.height + 6;
                const int lx = std::clamp(d.box.x, 0, std::max(0, outImg.cols - ts.width - 10));
                cv::rectangle(outImg,
                              cv::Rect(lx, ly - ts.height - 5, ts.width + 8, ts.height + 7),
                              col, cv::FILLED);
                cv::putText(outImg, label, cv::Point(lx + 4, ly - 2), cv::FONT_HERSHEY_SIMPLEX,
                            fs, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
            }
            drawTag(outImg, cv::Point(12, 26),
                    "YOLO " + std::to_string(kept.size()) + " obj", accentColor(), 0.6);
        }
        out = outImg;
    }

private:
    static cv::Scalar colorOf(int cls) {
        static const std::vector<cv::Scalar> palette = {
            cv::Scalar(80, 220, 120), cv::Scalar(74, 158, 255), cv::Scalar(255, 165, 80),
            cv::Scalar(230, 120, 200), cv::Scalar(70, 210, 230), cv::Scalar(255, 110, 110),
            cv::Scalar(160, 220, 60), cv::Scalar(200, 160, 255), cv::Scalar(60, 190, 240),
            cv::Scalar(240, 200, 90)};
        const int n = static_cast<int>(palette.size());
        return palette[((cls % n) + n) % n];
    }

    std::string model_;
    double conf_ = 0.25;
    double iou_ = 0.45;
    int imgsz_ = 640;
    int maxCount_ = 50;
    bool draw_ = true;
    std::vector<std::string> filter_;
};

inline void registerAiOps(Registry& r) {
    r.add("yolo_detect", [] { return std::make_unique<YoloDetectOp>(); });
}

} // namespace ops
