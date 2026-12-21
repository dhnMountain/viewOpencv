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

inline bool hasNonAscii(const std::string& s) {
    for (unsigned char c : s) if (c >= 0x80) return true;
    return false;
}

inline std::string lowerCopy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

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
                         mkInt("imgsz", "输入尺寸", 320, 1280, 448, "int", "number"),
                         mkInt("maxCount", "最多目标数", 1, 200, 50),
                         mkStr("classFilter", "类别过滤（逗号分隔）", ""),
                         mkBool("draw", "绘制检测框", true),
                         mkBool("drawCenter", "绘制中心与编号", false)}};
        return i;
    }

    void setParams(const json& p) override {
        model_ = pStr(p, "aiModel", "");
        conf_ = pNum(p, "conf", 0.25, 0.01, 0.99);
        iou_ = pNum(p, "iou", 0.45, 0.01, 0.99);
        imgsz_ = pInt(p, "imgsz", 448, 160, 1280);
        maxCount_ = pInt(p, "maxCount", 50, 1, 200);
        draw_ = pBool(p, "draw", true);
        drawCenter_ = pBool(p, "drawCenter", false);
        filter_.clear();
        const std::string raw = pStr(p, "classFilter", "");
        std::string cur;
        const auto flush = [&]() {
            if (cur.empty()) return;
            filter_.push_back(lowerCopy(cur));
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

        // names = 模型类别名（用于英文绘制），labels = 显示名（中文优先，用于 stats）
        std::vector<std::string> names = item.classes;
        if (static_cast<int>(names.size()) != nc) names.resize(nc);
        for (int c = 0; c < nc; ++c) {
            if (names[c].empty()) names[c] = "class" + std::to_string(c);
            if (hasNonAscii(names[c])) names[c] = "class" + std::to_string(c);
        }
        std::vector<std::string> labels = item.labels;
        if (static_cast<int>(labels.size()) != nc) labels.resize(nc);
        for (int c = 0; c < nc; ++c) {
            if (labels[c].empty()) labels[c] = names[c];
        }

        std::vector<char> allow(nc, 1);
        if (!filter_.empty()) {
            for (int c = 0; c < nc; ++c) {
                const std::string idx = std::to_string(c);
                const std::string nm = lowerCopy(names[c]);
                const std::string lb = lowerCopy(labels[c]);
                allow[c] = 0;
                for (const auto& f : filter_) {
                    if (f == idx || f == nm || f == lb) { allow[c] = 1; break; }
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
        // 目标定位场景按左上→右下排序更直观，其它场景按置信度降序
        if (drawCenter_) {
            std::sort(kept.begin(), kept.end(), [](const Det& a, const Det& b) {
                if (a.box.y != b.box.y) return a.box.y < b.box.y;
                return a.box.x < b.box.x;
            });
        } else {
            std::sort(kept.begin(), kept.end(),
                      [](const Det& a, const Det& b) { return a.score > b.score; });
        }
        if (static_cast<int>(kept.size()) > maxCount_) kept.resize(maxCount_);

        json byCls = json::object();
        float best = 0.f;
        json boxes = json::array();
        for (const auto& d : kept) {
            const std::string& disp = labels[d.cls];
            byCls[disp] = byCls.value(disp, 0) + 1;
            best = std::max(best, d.score);
            boxes.push_back({{"cls", disp}, {"conf", d.score},
                             {"x", d.box.x}, {"y", d.box.y},
                             {"w", d.box.width}, {"h", d.box.height},
                             {"cx", d.box.x + d.box.width / 2},
                             {"cy", d.box.y + d.box.height / 2}});
        }
        stats["count"] = static_cast<int>(kept.size());
        stats["hit"] = !kept.empty();
        stats["best"] = best;
        stats["classes"] = byCls;
        stats["boxes"] = boxes;
        stats["model"] = item.name;

        cv::Mat outImg = src.clone();
        if (draw_) {
            int idx = 0;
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
                if (drawCenter_) {
                    const cv::Point c(d.box.x + d.box.width / 2, d.box.y + d.box.height / 2);
                    cv::drawMarker(outImg, c, cv::Scalar(0, 255, 255), cv::MARKER_CROSS, 16, 1,
                                   cv::LINE_AA);
                    cv::putText(outImg, "#" + std::to_string(idx + 1),
                                cv::Point(c.x + 7, c.y - 6), cv::FONT_HERSHEY_SIMPLEX,
                                0.5, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
                }
                ++idx;
            }
            std::string head = "YOLO " + std::to_string(kept.size()) + " obj";
            if (!kept.empty() && !labels.empty()) {
                // 顶部给一个主类别提示
                const std::string& top = labels[kept.front().cls];
                if (!hasNonAscii(top)) head += " (" + names[kept.front().cls] + ")";
            }
            drawTag(outImg, cv::Point(12, 26), head, accentColor(), 0.6);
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
    int imgsz_ = 448;
    int maxCount_ = 50;
    bool draw_ = true;
    bool drawCenter_ = false;
    std::vector<std::string> filter_;
};

// YOLOv11 / Ultralytics 导出的 ONNX 图像分类（输出 [1, nc] 概率或 logits）。
// 预处理与 Ultralytics classify_transforms 对齐：短边缩放到 imgsz + 中心裁剪 +
// RGB + ImageNet 均值/方差归一化；后处理取 top1，可设期望类别做 OK/NG 判定。
class YoloClsOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"yolo_cls", "YOLO 图像分类", "识别",
                        {mkModel("aiModel", "模型"),
                         mkStr("expected", "期望类别", "正面"),
                         mkFloat("minConf", "置信度阈值", 0.05, 0.99, 0.5, 0.05, true),
                         mkBool("draw", "绘制结果", true)}};
        return i;
    }

    void setParams(const json& p) override {
        model_ = pStr(p, "aiModel", "");
        expected_ = pStr(p, "expected", "");
        minConf_ = pNum(p, "minConf", 0.5, 0.01, 0.99);
        draw_ = pBool(p, "draw", true);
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
        const int imgsz = std::max(64, item.imgsz > 0 ? item.imgsz : 224);

        // Ultralytics classify_transforms: 短边缩放到 imgsz → CenterCrop(imgsz)
        const double r = imgsz / static_cast<double>(std::min(src.cols, src.rows));
        const int nw = std::max(imgsz, static_cast<int>(std::lround(src.cols * r)));
        const int nh = std::max(imgsz, static_cast<int>(std::lround(src.rows * r)));
        cv::Mat resized;
        cv::resize(src, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
        const int cx0 = (nw - imgsz) / 2;
        const int cy0 = (nh - imgsz) / 2;
        cv::Mat crop = resized(cv::Rect(cx0, cy0, imgsz, imgsz)).clone();

        // 预处理与 Ultralytics classify_transforms 对齐：RGB + float/255
        // （当前版本默认 mean=0、std=1，不做 ImageNet 归一化）
        cv::Mat rgb;
        cv::cvtColor(crop, rgb, cv::COLOR_BGR2RGB);
        cv::Mat f;
        rgb.convertTo(f, CV_32FC3, 1.0 / 255.0);
        cv::Mat blob;
        cv::dnn::blobFromImage(f, blob, 1.0, cv::Size(imgsz, imgsz), cv::Scalar(), false, false);

        cv::Mat raw;
        try {
            net->setInput(blob);
            raw = net->forward();
        } catch (const std::exception& e) {
            stats["error"] = std::string("推理失败（请确认输入尺寸与模型导出一致）: ") + e.what();
            stats["hit"] = false;
            return;
        }
        if (raw.empty() || raw.total() < 2) {
            stats["error"] = "模型输出维度异常：需要 YOLO 分类导出格式 [1, nc]";
            stats["hit"] = false;
            return;
        }
        if (raw.type() != CV_32F) {
            cv::Mat ff;
            raw.convertTo(ff, CV_32F);
            raw = ff;
        }
        if (!raw.isContinuous()) raw = raw.clone();

        std::vector<std::string> classes = item.classes;
        std::vector<std::string> labels = item.labels;
        int nc = static_cast<int>(raw.total());
        if (!classes.empty() && static_cast<int>(classes.size()) != nc) {
            stats["error"] = "模型输出类别数(" + std::to_string(nc) + ")与元数据类别数(" +
                             std::to_string(classes.size()) + ")不一致";
            stats["hit"] = false;
            return;
        }
        if (classes.empty()) {
            classes.resize(nc);
            for (int i = 0; i < nc; ++i) classes[i] = "class" + std::to_string(i);
        }
        if (static_cast<int>(labels.size()) != nc) labels = classes;
        for (int i = 0; i < nc; ++i) {
            if (labels[i].empty()) labels[i] = classes[i];
        }

        const float* p = raw.ptr<float>();
        std::vector<double> probs(nc, 0.0);
        bool looksProb = true;
        double sum = 0.0;
        for (int i = 0; i < nc; ++i) {
            const double v = p[i];
            if (v < -1e-4 || v > 1.0001) looksProb = false;
            sum += v;
        }
        if (looksProb && std::fabs(sum - 1.0) < 0.05) {
            for (int i = 0; i < nc; ++i) probs[i] = p[i];
        } else {
            double mx = -1e30;
            for (int i = 0; i < nc; ++i) mx = std::max(mx, static_cast<double>(p[i]));
            double s = 0.0;
            for (int i = 0; i < nc; ++i) {
                probs[i] = std::exp(static_cast<double>(p[i]) - mx);
                s += probs[i];
            }
            for (int i = 0; i < nc; ++i) probs[i] /= std::max(1e-12, s);
        }
        int bestIdx = 0;
        for (int i = 1; i < nc; ++i) if (probs[i] > probs[bestIdx]) bestIdx = i;
        const double conf = probs[bestIdx];

        int expIdx = -1;
        if (!expected_.empty()) {
            const std::string want = lowerCopy(expected_);
            for (int i = 0; i < nc; ++i) {
                if (want == lowerCopy(labels[i]) || want == lowerCopy(classes[i]) ||
                    want == std::to_string(i)) { expIdx = i; break; }
            }
            if (expIdx < 0) {
                stats["error"] = "期望类别不在模型类别中: " + expected_;
                stats["hit"] = false;
                return;
            }
        }
        const bool hit = (expIdx >= 0 ? bestIdx == expIdx : true) && conf >= minConf_;
        stats["class"] = labels[bestIdx];
        stats["confidence"] = conf;
        stats["hit"] = hit;
        if (!expected_.empty()) stats["expected"] = expected_;
        stats["model"] = item.name;

        cv::Mat outImg = src.clone();
        if (draw_) {
            const std::string clsAscii = hasNonAscii(classes[bestIdx]) ? ("cls" + std::to_string(bestIdx)) : classes[bestIdx];
            const std::string tag = clsAscii + " " + std::to_string(static_cast<int>(std::lround(conf * 100))) + "%";
            int baseline = 0;
            const double fs = 0.7;
            const cv::Size ts = cv::getTextSize(tag, cv::FONT_HERSHEY_SIMPLEX, fs, 2, &baseline);
            const cv::Scalar col = hit ? cv::Scalar(80, 220, 120) : cv::Scalar(60, 60, 255);
            cv::rectangle(outImg, cv::Rect(10, 10, ts.width + 16, ts.height + 14), col, cv::FILLED);
            cv::putText(outImg, tag, cv::Point(18, 10 + ts.height + 4), cv::FONT_HERSHEY_SIMPLEX,
                        fs, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
        }
        out = outImg;
    }

private:
    std::string model_;
    std::string expected_;
    double minConf_ = 0.5;
    bool draw_ = true;
};

inline void registerAiOps(Registry& r) {
    r.add("yolo_detect", [] { return std::make_unique<YoloDetectOp>(); });
    r.add("yolo_cls", [] { return std::make_unique<YoloClsOp>(); });
}

} // namespace ops
