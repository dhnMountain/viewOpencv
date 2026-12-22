#pragma once

#include "node.h"
#include "param.h"
#include "yolo_models.h"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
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

// ---- 位置 / 角度绘制辅助（各 YOLO 算子共用；参考轮廓匹配的 drawCenter / drawAngle / drawIndex 开关）----
inline void drawHudText(cv::Mat& img, const std::string& text, cv::Point org, cv::Scalar col,
                        double scale = 0.46) {
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(8, 10, 14), 3,
                cv::LINE_AA);
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, col, 1, cv::LINE_AA);
}

inline cv::Point2f dirDegFast(double deg) {
    const double a = deg * CV_PI / 180.0;
    return cv::Point2f(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
}

inline double normDeg180(double deg) {
    // 归一到 (-90, 90]（与 OBB 角度展示一致；170° 与 -10° 等价时取等价角）
    double d = std::fmod(deg + 90.0, 180.0);
    if (d < 0) d += 180.0;
    return d - 90.0;
}

// 掩膜质心（图像坐标）与主轴角度（最小外接矩形长边，归一到 (-90,90]）
inline void segMaskCenterAngle(const cv::Mat& bin, const cv::Rect& box, double& ccx, double& ccy,
                               double& angleDeg) {
    ccx = box.x + box.width / 2.0;
    ccy = box.y + box.height / 2.0;
    angleDeg = 0.0;
    const cv::Moments mm = cv::moments(bin, true);
    if (mm.m00 > 1e-6) {
        ccx = box.x + mm.m10 / mm.m00;
        ccy = box.y + mm.m01 / mm.m00;
    }
    std::vector<std::vector<cv::Point>> cs;
    cv::findContours(bin.clone(), cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    int best = -1;
    double bestArea = 0.0;
    for (int i = 0; i < static_cast<int>(cs.size()); ++i) {
        const double a = cv::contourArea(cs[i]);
        if (a > bestArea) {
            bestArea = a;
            best = i;
        }
    }
    if (best >= 0 && cs[best].size() >= 3) {
        const cv::RotatedRect rr = cv::minAreaRect(cs[best]);
        cv::Point2f p[4];
        rr.points(p);
        const double d01 = std::hypot(p[1].x - p[0].x, p[1].y - p[0].y);
        const double d12 = std::hypot(p[2].x - p[1].x, p[2].y - p[1].y);
        const cv::Point2f a = d01 >= d12 ? p[0] : p[1];
        const cv::Point2f b = d01 >= d12 ? p[1] : p[2];
        angleDeg = normDeg180(std::atan2(b.y - a.y, b.x - a.x) * 180.0 / CV_PI);
    }
}

// 以 p 为顶点，绘制从 q 方向到 t 方向的圆弧（角度可视化）
inline void drawAngleArc(cv::Mat& img, cv::Point2f p, cv::Point2f q, cv::Point2f t,
                         cv::Scalar col, int rad = 34) {
    const double a1 = std::atan2(q.y - p.y, q.x - p.x) * 180.0 / CV_PI;
    const double a2 = std::atan2(t.y - p.y, t.x - p.x) * 180.0 / CV_PI;
    double diff = a2 - a1;
    while (diff > 180.0) diff -= 360.0;
    while (diff < -180.0) diff += 360.0;
    cv::ellipse(img,
                cv::Point(static_cast<int>(std::lround(p.x)), static_cast<int>(std::lround(p.y))),
                cv::Size(rad, rad), 0, a1, a1 + diff, col, 2, cv::LINE_AA);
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
                         mkBool("drawCenter", "绘制中心与坐标", false),
                         mkBool("drawIndex", "绘制序号", false),
                         mkBool("estimateAngle", "轮廓角度估计（旋转框）", false),
                         mkBool("drawAngle", "绘制角度", false)}};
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
        drawIndex_ = pBool(p, "drawIndex", false);
        estimateAngle_ = pBool(p, "estimateAngle", false);
        drawAngle_ = pBool(p, "drawAngle", false);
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
        if (drawCenter_ || drawIndex_) {
            std::sort(kept.begin(), kept.end(), [](const Det& a, const Det& b) {
                if (a.box.y != b.box.y) return a.box.y < b.box.y;
                return a.box.x < b.box.x;
            });
        } else {
            std::sort(kept.begin(), kept.end(),
                      [](const Det& a, const Det& b) { return a.score > b.score; });
        }
        if (static_cast<int>(kept.size()) > maxCount_) kept.resize(maxCount_);

        std::vector<AngleEst> est(kept.size());
        int angleCount = 0;
        if (estimateAngle_) {
            for (size_t i = 0; i < kept.size(); ++i) {
                est[i] = estimateBoxAngle(src, kept[i].box);
                if (est[i].ok) ++angleCount;
            }
        }

        json byCls = json::object();
        float best = 0.f;
        json boxes = json::array();
        for (size_t i = 0; i < kept.size(); ++i) {
            const auto& d = kept[i];
            const std::string& disp = labels[d.cls];
            byCls[disp] = byCls.value(disp, 0) + 1;
            best = std::max(best, d.score);
            const double aabbCx = d.box.x + d.box.width / 2.0;
            const double aabbCy = d.box.y + d.box.height / 2.0;
            json jb = {{"cls", disp}, {"conf", d.score},
                       {"x", d.box.x}, {"y", d.box.y},
                       {"w", d.box.width}, {"h", d.box.height},
                       {"cx", est[i].ok ? est[i].cx : aabbCx},
                       {"cy", est[i].ok ? est[i].cy : aabbCy}};
            if (est[i].ok) {
                jb["angle"] = est[i].angle;
                jb["rotW"] = est[i].w;
                jb["rotH"] = est[i].h;
            }
            boxes.push_back(jb);
        }
        stats["count"] = static_cast<int>(kept.size());
        stats["hit"] = !kept.empty();
        stats["best"] = best;
        stats["classes"] = byCls;
        stats["boxes"] = boxes;
        stats["model"] = item.name;
        if (estimateAngle_) stats["angleCount"] = angleCount;

        cv::Mat outImg = src.clone();
        if (draw_) {
            int idx = 0;
            for (size_t di = 0; di < kept.size(); ++di) {
                const auto& d = kept[di];
                const auto& ea = est[di];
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
                const int ccx = static_cast<int>(std::lround(
                    ea.ok ? ea.cx : d.box.x + d.box.width / 2.0));
                const int ccy = static_cast<int>(std::lround(
                    ea.ok ? ea.cy : d.box.y + d.box.height / 2.0));
                const cv::Point c(ccx, ccy);
                const cv::Scalar infoCol(0, 255, 255);
                if (estimateAngle_ && drawAngle_ && ea.ok) {
                    cv::Point2f cs[4];
                    detCornersDeg(ea.cx, ea.cy, ea.w, ea.h, ea.angle, cs);
                    std::vector<cv::Point> poly;
                    for (int k = 0; k < 4; ++k)
                        poly.emplace_back(static_cast<int>(std::lround(cs[k].x)),
                                          static_cast<int>(std::lround(cs[k].y)));
                    cv::polylines(outImg, poly, true, infoCol, 2, cv::LINE_AA);
                    // 长轴方向线 + 角度弧（0° → angle）
                    const cv::Point2f dir = dirDegFast(ea.angle);
                    const cv::Point tip(
                        static_cast<int>(std::lround(ea.cx + dir.x * (ea.w / 2.0 + 14.0))),
                        static_cast<int>(std::lround(ea.cy + dir.y * (ea.w / 2.0 + 14.0))));
                    cv::line(outImg, c, tip, infoCol, 2, cv::LINE_AA);
                    cv::circle(outImg, tip, 4, infoCol, cv::FILLED, cv::LINE_AA);
                    const cv::Point2f q(static_cast<float>(ea.cx + 26.0),
                                        static_cast<float>(ea.cy));
                    const cv::Point2f t(
                        static_cast<float>(ea.cx + 26.0 * std::cos(ea.angle * CV_PI / 180.0)),
                        static_cast<float>(ea.cy + 26.0 * std::sin(ea.angle * CV_PI / 180.0)));
                    drawAngleArc(outImg, cv::Point2f(static_cast<float>(ea.cx),
                                                     static_cast<float>(ea.cy)),
                                 q, t, infoCol, 26);
                }
                if (drawCenter_) {
                    cv::drawMarker(outImg, c, infoCol, cv::MARKER_CROSS, 16, 1, cv::LINE_AA);
                }
                // 坐标/尺寸/角度统一放在检测框下方两行，不压在中心与旋转框上
                const bool hasAng = estimateAngle_ && drawAngle_ && ea.ok;
                if (drawCenter_ || hasAng) {
                    int ty = d.box.y + d.box.height + 18;
                    if (ty > outImg.rows - 24) ty = std::max(14, outImg.rows - 26);
                    const int tx = std::clamp(d.box.x, 0, std::max(0, outImg.cols - 170));
                    if (drawCenter_) {
                        std::ostringstream l1, l2;
                        l1 << "X " << c.x << "  Y " << c.y;
                        l2 << "W " << d.box.width << "  H " << d.box.height;
                        if (hasAng) {
                            l2 << "  A " << std::fixed << std::setprecision(1) << ea.angle
                               << " deg";
                        }
                        drawHudText(outImg, l1.str(), cv::Point(tx, ty), infoCol, 0.44);
                        const int ty2 = std::min(ty + 16, outImg.rows - 6);
                        drawHudText(outImg, l2.str(), cv::Point(tx, ty2), infoCol, 0.42);
                    } else if (hasAng) {
                        std::ostringstream l1;
                        l1 << "A " << std::fixed << std::setprecision(1) << ea.angle << " deg";
                        drawHudText(outImg, l1.str(), cv::Point(tx, ty), infoCol, 0.44);
                    }
                }
                if (drawIndex_) {
                    drawHudText(outImg, "#" + std::to_string(idx + 1),
                                cv::Point(d.box.x + 4, d.box.y + 16), infoCol, 0.5);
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
    struct AngleEst {
        bool ok = false;
        double cx = 0, cy = 0, w = 0, h = 0, angle = 0;
    };

    static void detCornersDeg(double cx, double cy, double w, double h, double deg,
                              cv::Point2f out[4]) {
        const double a = deg * CV_PI / 180.0;
        const double c = std::cos(a), s = std::sin(a);
        const double dxw = w / 2.0 * c, dyw = w / 2.0 * s;
        const double dxh = -h / 2.0 * s, dyh = h / 2.0 * c;
        out[0] = cv::Point2f(static_cast<float>(cx + dxw + dxh), static_cast<float>(cy + dyw + dyh));
        out[1] = cv::Point2f(static_cast<float>(cx + dxw - dxh), static_cast<float>(cy + dyw - dyh));
        out[2] = cv::Point2f(static_cast<float>(cx - dxw - dxh), static_cast<float>(cy - dyw - dyh));
        out[3] = cv::Point2f(static_cast<float>(cx - dxw + dxh), static_cast<float>(cy - dyw + dyh));
    }

    // 检测框 ROI 内轮廓角度估计：Otsu → 开运算 → 最大/含中心轮廓 → minAreaRect 长边方向
    // 输出：angle ∈ (-90,90]，rotW≥rotH（长/短边），中心为旋转框中心；失败返回 ok=false（回退原框）
    static AngleEst estimateBoxAngle(const cv::Mat& bgr, const cv::Rect& box) {
        AngleEst e;
        if (bgr.empty() || box.width < 10 || box.height < 10) return e;
        const int rx0 = std::max(0, box.x - 4);
        const int ry0 = std::max(0, box.y - 4);
        const int rx1 = std::min(bgr.cols, box.x + box.width + 4);
        const int ry1 = std::min(bgr.rows, box.y + box.height + 4);
        if (rx1 - rx0 < 8 || ry1 - ry0 < 8) return e;
        const cv::Rect roiRect(rx0, ry0, rx1 - rx0, ry1 - ry0);
        cv::Mat gray, bin;
        if (bgr.channels() == 3) cv::cvtColor(bgr(roiRect), gray, cv::COLOR_BGR2GRAY);
        else gray = bgr(roiRect);
        cv::GaussianBlur(gray, gray, cv::Size(3, 3), 0);
        cv::threshold(gray, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        cv::morphologyEx(bin, bin, cv::MORPH_OPEN, kernel);
        const cv::Point ctr((box.x + box.width / 2) - rx0, (box.y + box.height / 2) - ry0);
        const double boxArea = static_cast<double>(box.width) * box.height;
        const double maxSpan = std::hypot(static_cast<double>(box.width),
                                          static_cast<double>(box.height));
        double bestScore = -1.0;
        cv::RotatedRect bestRR;
        bool found = false;
        for (int inv = 0; inv < 2; ++inv) {
            cv::Mat m = inv ? ~bin : bin;
            std::vector<std::vector<cv::Point>> cs;
            cv::findContours(m.clone(), cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            for (const auto& c : cs) {
                if (c.size() < 4) continue;
                const double area = cv::contourArea(c);
                if (area < 0.20 * boxArea || area > 1.15 * boxArea) continue;
                const bool contains = cv::pointPolygonTest(c, ctr, false) >= 0;
                const double score = (contains ? 1e9 : 0.0) + area;
                if (score <= bestScore) continue;
                const cv::RotatedRect rr = cv::minAreaRect(c);
                const double rw = std::max(rr.size.width, rr.size.height);
                const double rh = std::min(rr.size.width, rr.size.height);
                if (rw < 8.0 || rh < 6.0 || rw > maxSpan + 4.0) continue;
                bestScore = score;
                bestRR = rr;
                found = true;
            }
        }
        if (!found) return e;
        cv::Point2f p[4];
        bestRR.points(p);
        const double d01 = std::hypot(p[1].x - p[0].x, p[1].y - p[0].y);
        const double d12 = std::hypot(p[2].x - p[1].x, p[2].y - p[1].y);
        const cv::Point2f a = d01 >= d12 ? p[0] : p[1];
        const cv::Point2f b = d01 >= d12 ? p[1] : p[2];
        double ang = std::atan2(b.y - a.y, b.x - a.x) * 180.0 / CV_PI;
        ang = std::fmod(ang + 90.0, 180.0);
        if (ang < 0.0) ang += 180.0;
        ang -= 90.0;  // (-90, 90]
        double ccx = bestRR.center.x + rx0;
        double ccy = bestRR.center.y + ry0;
        if (ccx < box.x - 8 || ccx > box.x + box.width + 8 ||
            ccy < box.y - 8 || ccy > box.y + box.height + 8) return e;
        ccx = std::clamp(ccx, 0.0, static_cast<double>(bgr.cols - 1));
        ccy = std::clamp(ccy, 0.0, static_cast<double>(bgr.rows - 1));
        e.ok = true;
        e.angle = ang;
        e.w = std::max(bestRR.size.width, bestRR.size.height);
        e.h = std::min(bestRR.size.width, bestRR.size.height);
        e.cx = ccx;
        e.cy = ccy;
        return e;
    }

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
    bool drawIndex_ = false;
    bool estimateAngle_ = false;
    bool drawAngle_ = false;
    std::vector<std::string> filter_;
};

// YOLO11-seg / Ultralytics 实例分割 ONNX：
//   output0: [1, 4+nc+32, N]（框 + 类别分数 + 32 维掩膜系数）
//   output1: [1, 32, H/4, W/4]（掩膜原型）
// 预处理同 detect（letterbox 114），后处理：框 NMS → 掩膜 = sigmoid(coeff · proto) →
// 按框裁剪/缩放/阈值 → 像素面积、占比与半透明叠加绘制。
class YoloSegOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"yolo_seg", "YOLO 实例分割", "识别",
                        {mkModel("aiModel", "模型"),
                         mkFloat("conf", "置信度阈值", 0.05, 0.95, 0.25, 0.05, true),
                         mkFloat("iou", "NMS IoU", 0.05, 0.95, 0.45, 0.05),
                         mkInt("imgsz", "输入尺寸", 320, 1280, 448, "int", "number"),
                         mkInt("maxCount", "最多目标数", 1, 200, 20),
                         mkStr("classFilter", "类别过滤（逗号分隔）", ""),
                         mkFloat("maskThresh", "掩膜阈值", 0.05, 0.95, 0.5, 0.05),
                         mkInt("minArea", "最小面积 px²", 0, 1000000, 0),
                         mkBool("draw", "绘制掩膜与框", true),
                         mkBool("drawCenter", "绘制质心与面积", false),
                         mkBool("drawAngle", "绘制主轴角度", false),
                         mkBool("drawIndex", "绘制序号", false)}};
        return i;
    }

    void setParams(const json& p) override {
        model_ = pStr(p, "aiModel", "");
        conf_ = pNum(p, "conf", 0.25, 0.01, 0.99);
        iou_ = pNum(p, "iou", 0.45, 0.01, 0.99);
        imgsz_ = pInt(p, "imgsz", 448, 160, 1280);
        maxCount_ = pInt(p, "maxCount", 20, 1, 200);
        maskThresh_ = pNum(p, "maskThresh", 0.5, 0.01, 0.99);
        minArea_ = pInt(p, "minArea", 0, 0, 1000000);
        draw_ = pBool(p, "draw", true);
        drawCenter_ = pBool(p, "drawCenter", false);
        drawAngle_ = pBool(p, "drawAngle", false);
        drawIndex_ = pBool(p, "drawIndex", false);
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
        const double scl = std::min(imgsz / static_cast<double>(srcW),
                                    imgsz / static_cast<double>(srcH));
        const int nw = std::max(1, static_cast<int>(std::lround(srcW * scl)));
        const int nh = std::max(1, static_cast<int>(std::lround(srcH * scl)));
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

        std::vector<cv::Mat> outs;
        try {
            net->setInput(blob);
            std::vector<cv::String> outNames = net->getUnconnectedOutLayersNames();
            net->forward(outs, outNames);
        } catch (const std::exception& e) {
            stats["error"] = std::string("推理失败（请确认输入尺寸与模型导出一致）: ") + e.what();
            stats["hit"] = false;
            return;
        }
        if (outs.size() < 2) {
            stats["error"] = "分割模型需要两路输出（预测 + 掩膜原型），请确认为 YOLO-seg 导出";
            stats["hit"] = false;
            return;
        }
        cv::Mat detRaw, protoRaw;
        for (auto& o : outs) {
            if (o.empty()) continue;
            if (o.dims == 3 && detRaw.empty() && o.size[1] >= 5 && o.size[1] <= o.size[2]) detRaw = o;
            else if (o.dims == 4 && o.size[1] == 32 && protoRaw.empty()) protoRaw = o;
        }
        if (detRaw.empty() || protoRaw.empty()) {
            stats["error"] = "分割模型输出格式异常：需要 [1, 4+nc+32, N] 与 [1, 32, H/4, W/4]";
            stats["hit"] = false;
            return;
        }
        if (detRaw.type() != CV_32F) { cv::Mat f; detRaw.convertTo(f, CV_32F); detRaw = f; }
        if (protoRaw.type() != CV_32F) { cv::Mat f; protoRaw.convertTo(f, CV_32F); protoRaw = f; }
        if (!detRaw.isContinuous()) detRaw = detRaw.clone();
        if (!protoRaw.isContinuous()) protoRaw = protoRaw.clone();

        const int C = detRaw.size[1];
        const int N = detRaw.size[2];
        const int nMasks = 32;
        if (C <= 4 + nMasks) {
            stats["error"] = "分割模型输出通道数异常（C=" + std::to_string(C) + "）";
            stats["hit"] = false;
            return;
        }
        const int nc = C - 4 - nMasks;
        const int ph = protoRaw.size[2];
        const int pw = protoRaw.size[3];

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

        struct Det { int cls; float score; cv::Rect box; int anchor; };
        std::vector<Det> dets;
        const float* base = detRaw.ptr<float>();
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
            float x1 = static_cast<float>((cx - w / 2.0 - padL) / scl);
            float y1 = static_cast<float>((cy - h / 2.0 - padT) / scl);
            float x2 = static_cast<float>((cx + w / 2.0 - padL) / scl);
            float y2 = static_cast<float>((cy + h / 2.0 - padT) / scl);
            x1 = std::clamp(x1, 0.f, static_cast<float>(srcW));
            y1 = std::clamp(y1, 0.f, static_cast<float>(srcH));
            x2 = std::clamp(x2, 0.f, static_cast<float>(srcW));
            y2 = std::clamp(y2, 0.f, static_cast<float>(srcH));
            const int bx = static_cast<int>(std::lround(x1));
            const int by = static_cast<int>(std::lround(y1));
            const int bw = static_cast<int>(std::lround(x2 - x1));
            const int bh = static_cast<int>(std::lround(y2 - y1));
            if (bw < 1 || bh < 1) continue;
            dets.push_back({bestC, bestS, cv::Rect(bx, by, bw, bh), i});
        }

        std::map<int, std::vector<Det>> byClass;
        for (const auto& d : dets) byClass[d.cls].push_back(d);
        const float iouT = static_cast<float>(iou_);
        std::vector<Det> kept;
        for (auto& kv : byClass) {
            std::vector<cv::Rect> boxes;
            std::vector<float> scores;
            for (auto& d : kv.second) { boxes.push_back(d.box); scores.push_back(d.score); }
            std::vector<int> idx;
            cv::dnn::NMSBoxes(boxes, scores, confT, iouT, idx);
            for (int k : idx) kept.push_back(kv.second[k]);
        }
        std::sort(kept.begin(), kept.end(),
                  [](const Det& a, const Det& b) { return a.score > b.score; });
        if (static_cast<int>(kept.size()) > maxCount_) kept.resize(maxCount_);

        const float* proto = protoRaw.ptr<float>();
        const float mThresh = static_cast<float>(maskThresh_);
        cv::Mat outImg = src.clone();
        json byCls = json::object();
        json boxes = json::array();
        float best = 0.f;
        double maxAreaRatio = 0.0;
        long long totalArea = 0;
        int count = 0;

        for (const auto& d : kept) {
            // 框在输入画布（letterbox 后）的坐标 → 映射到原型网格
            const float bxIn1 = static_cast<float>((d.box.x) * scl + padL);
            const float byIn1 = static_cast<float>((d.box.y) * scl + padT);
            const float bxIn2 = static_cast<float>((d.box.x + d.box.width) * scl + padL);
            const float byIn2 = static_cast<float>((d.box.y + d.box.height) * scl + padT);
            const double kx = pw / static_cast<double>(imgsz);
            const double ky = ph / static_cast<double>(imgsz);
            int px1 = std::clamp(static_cast<int>(std::floor(bxIn1 * kx)), 0, pw - 1);
            int py1 = std::clamp(static_cast<int>(std::floor(byIn1 * ky)), 0, ph - 1);
            int px2 = std::clamp(static_cast<int>(std::ceil(bxIn2 * kx)), px1 + 1, pw);
            int py2 = std::clamp(static_cast<int>(std::ceil(byIn2 * ky)), py1 + 1, ph);
            const int mw = px2 - px1;
            const int mh = py2 - py1;

            // 掩膜 logits = Σ coeff_k · proto_k → sigmoid
            cv::Mat mf(mh, mw, CV_32F);
            for (int y = 0; y < mh; ++y) {
                float* row = mf.ptr<float>(y);
                const int gy = py1 + y;
                for (int x = 0; x < mw; ++x) {
                    const int gx = px1 + x;
                    float s = 0.f;
                    for (int k = 0; k < nMasks; ++k) {
                        const float coef = base[static_cast<size_t>(4 + nc + k) * N + d.anchor];
                        s += coef * proto[static_cast<size_t>(k) * ph * pw + gy * pw + gx];
                    }
                    row[x] = 1.0f / (1.0f + std::exp(-s));
                }
            }
            // 缩放到框大小并二值化（先转 8U，findContours/overlay 需要单通道 8 位）
            cv::Mat mres;
            cv::resize(mf, mres, cv::Size(d.box.width, d.box.height), 0, 0, cv::INTER_LINEAR);
            cv::Mat mres8;
            mres.convertTo(mres8, CV_8U, 255.0);
            cv::Mat bin;
            cv::threshold(mres8, bin, static_cast<double>(mThresh) * 255.0, 255, cv::THRESH_BINARY);
            const int area = cv::countNonZero(bin);
            if (area < minArea_) continue;
            const double areaRatio = static_cast<double>(area) /
                                     std::max(1.0, static_cast<double>(srcW) * srcH);
            ++count;
            best = std::max(best, d.score);
            maxAreaRatio = std::max(maxAreaRatio, areaRatio);
            totalArea += area;
            const std::string& disp = labels[d.cls];
            byCls[disp] = byCls.value(disp, 0) + 1;
            double ccx = 0.0, ccy = 0.0, axisAngle = 0.0;
            segMaskCenterAngle(bin, d.box, ccx, ccy, axisAngle);
            boxes.push_back({{"cls", disp}, {"conf", d.score},
                             {"x", d.box.x}, {"y", d.box.y},
                             {"w", d.box.width}, {"h", d.box.height},
                             {"cx", d.box.x + d.box.width / 2},
                             {"cy", d.box.y + d.box.height / 2},
                             {"ccx", ccx}, {"ccy", ccy}, {"angle", axisAngle},
                             {"area", area}, {"areaRatio", areaRatio}});
            if (draw_) {
                const cv::Scalar col = segColorOf(d.cls);
                // 半透明掩膜叠加
                cv::Rect roi = d.box & cv::Rect(0, 0, outImg.cols, outImg.rows);
                if (roi.width == d.box.width && roi.height == d.box.height) {
                    cv::Mat roiMat = outImg(roi);
                    for (int y = 0; y < roi.height; ++y) {
                        const uchar* mrow = bin.ptr<uchar>(y);
                        cv::Vec3b* prow = roiMat.ptr<cv::Vec3b>(y);
                        for (int x = 0; x < roi.width; ++x) {
                            if (!mrow[x]) continue;
                            prow[x][0] = static_cast<uchar>(prow[x][0] * 0.55 + col[0] * 0.45);
                            prow[x][1] = static_cast<uchar>(prow[x][1] * 0.55 + col[1] * 0.45);
                            prow[x][2] = static_cast<uchar>(prow[x][2] * 0.55 + col[2] * 0.45);
                        }
                    }
                    std::vector<std::vector<cv::Point>> cs;
                    cv::findContours(bin.clone(), cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
                    cv::drawContours(outImg, cs, -1, col, 2, cv::LINE_AA, cv::noArray(), INT_MAX,
                                     cv::Point(d.box.x, d.box.y));
                }
                cv::rectangle(outImg, d.box, col, 1, cv::LINE_AA);
                std::ostringstream oss;
                oss << names[d.cls] << " " << static_cast<int>(std::lround(d.score * 100))
                    << "% " << area << "px";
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
                const cv::Point cc(static_cast<int>(std::lround(ccx)),
                                   static_cast<int>(std::lround(ccy)));
                const cv::Scalar infoCol(0, 255, 255);
                if (drawCenter_) {
                    cv::drawMarker(outImg, cc, infoCol, cv::MARKER_CROSS, 16, 1, cv::LINE_AA);
                    std::ostringstream coss;
                    coss << "(" << cc.x << "," << cc.y << ") " << area << "px";
                    drawHudText(outImg, coss.str(), cv::Point(cc.x + 7, cc.y + 16), infoCol, 0.42);
                }
                if (drawAngle_) {
                    const double arad = axisAngle * CV_PI / 180.0;
                    const cv::Point2f dir(static_cast<float>(std::cos(arad)),
                                          static_cast<float>(std::sin(arad)));
                    const float len = 0.42f * static_cast<float>(
                        std::max(d.box.width, d.box.height));
                    cv::Point p1(static_cast<int>(std::lround(ccx - dir.x * len)),
                                 static_cast<int>(std::lround(ccy - dir.y * len)));
                    cv::Point p2(static_cast<int>(std::lround(ccx + dir.x * len)),
                                 static_cast<int>(std::lround(ccy + dir.y * len)));
                    cv::line(outImg, p1, p2, infoCol, 2, cv::LINE_AA);
                    cv::circle(outImg, p2, 4, infoCol, cv::FILLED, cv::LINE_AA);
                    std::ostringstream aoss;
                    aoss << "ang " << std::fixed << std::setprecision(1) << axisAngle << " deg";
                    drawHudText(outImg, aoss.str(),
                                cv::Point(std::clamp(cc.x + 6, 0,
                                                     std::max(0, outImg.cols - 110)),
                                          std::clamp(cc.y - 4, 14, outImg.rows - 6)),
                                infoCol, 0.44);
                }
                if (drawIndex_) {
                    drawHudText(outImg, "#" + std::to_string(count),
                                cv::Point(d.box.x + 4, d.box.y + 15), infoCol, 0.5);
                }
            }
        }

        stats["count"] = count;
        stats["hit"] = count > 0;
        stats["best"] = best;
        stats["classes"] = byCls;
        stats["boxes"] = boxes;
        stats["maxAreaRatio"] = maxAreaRatio;
        stats["totalArea"] = totalArea;
        stats["model"] = item.name;
        if (draw_) {
            const std::string head = "YOLO seg " + std::to_string(count) + " obj";
            drawTag(outImg, cv::Point(12, 26), head, accentColor(), 0.6);
        }
        out = outImg;
    }

private:
    static cv::Scalar segColorOf(int cls) {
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
    int maxCount_ = 20;
    double maskThresh_ = 0.5;
    int minArea_ = 0;
    bool draw_ = true;
    bool drawCenter_ = false;
    bool drawAngle_ = false;
    bool drawIndex_ = false;
    std::vector<std::string> filter_;
};

// YOLO11-pose ONNX：输出 [1, 4+nc+3K, N]（框 + 类别分数 + K 个关键点 x,y,conf）。
// 预处理同 detect；NMS 后解析关键点（letterbox 输入坐标 → 原图坐标），
// 3 点及以上时用 kpt0 为轴心、kpt2 为基准、kpt1 为目标计算夹角。
class YoloPoseOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"yolo_pose", "YOLO 姿态关键点", "识别",
                        {mkModel("aiModel", "模型"),
                         mkFloat("conf", "置信度阈值", 0.05, 0.95, 0.25, 0.05, true),
                         mkFloat("iou", "NMS IoU", 0.05, 0.95, 0.45, 0.05),
                         mkInt("imgsz", "输入尺寸", 320, 1280, 448, "int", "number"),
                         mkInt("maxCount", "最多目标数", 1, 200, 20),
                         mkStr("classFilter", "类别过滤（逗号分隔）", ""),
                         mkFloat("kptConf", "关键点阈值", 0.05, 0.95, 0.5, 0.05),
                         mkBool("draw", "绘制骨架与框", true),
                         mkBool("drawCenter", "绘制关键点坐标", false),
                         mkBool("drawAngle", "绘制角度弧线与数值", true),
                         mkBool("drawIndex", "绘制序号", false)}};
        return i;
    }

    void setParams(const json& p) override {
        model_ = pStr(p, "aiModel", "");
        conf_ = pNum(p, "conf", 0.25, 0.01, 0.99);
        iou_ = pNum(p, "iou", 0.45, 0.01, 0.99);
        imgsz_ = pInt(p, "imgsz", 448, 160, 1280);
        maxCount_ = pInt(p, "maxCount", 20, 1, 200);
        kptConf_ = pNum(p, "kptConf", 0.5, 0.01, 0.99);
        draw_ = pBool(p, "draw", true);
        drawCenter_ = pBool(p, "drawCenter", false);
        drawAngle_ = pBool(p, "drawAngle", true);
        drawIndex_ = pBool(p, "drawIndex", false);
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
        const double scl = std::min(imgsz / static_cast<double>(srcW),
                                    imgsz / static_cast<double>(srcH));
        const int nw = std::max(1, static_cast<int>(std::lround(srcW * scl)));
        const int nh = std::max(1, static_cast<int>(std::lround(srcH * scl)));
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
            stats["error"] = "模型输出维度异常：需要 YOLO pose 导出格式 [1, 4+nc+3K, N]";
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
        const int nc = static_cast<int>(item.classes.size());
        if (nc <= 0 || C < 4 + nc + 3 || (C - 4 - nc) % 3 != 0) {
            stats["error"] = "姿态模型通道数异常（C=" + std::to_string(C) +
                             "，类别数=" + std::to_string(nc) + "）";
            stats["hit"] = false;
            return;
        }
        const int K = (C - 4 - nc) / 3;
        std::vector<std::string> kptNames = item.kptNames;
        if (static_cast<int>(kptNames.size()) != K) kptNames.resize(K);
        for (int k = 0; k < K; ++k) {
            if (kptNames[k].empty()) kptNames[k] = "kpt" + std::to_string(k + 1);
        }

        std::vector<std::string> names = item.classes;
        for (int c = 0; c < nc; ++c) {
            if (names[c].empty()) names[c] = "class" + std::to_string(c);
            if (hasNonAscii(names[c])) names[c] = "class" + std::to_string(c);
        }
        std::vector<std::string> labels = item.labels;
        if (static_cast<int>(labels.size()) != nc) labels = item.classes;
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

        struct Det { int cls; float score; cv::Rect box; int anchor; };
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
            float x1 = static_cast<float>((cx - w / 2.0 - padL) / scl);
            float y1 = static_cast<float>((cy - h / 2.0 - padT) / scl);
            float x2 = static_cast<float>((cx + w / 2.0 - padL) / scl);
            float y2 = static_cast<float>((cy + h / 2.0 - padT) / scl);
            x1 = std::clamp(x1, 0.f, static_cast<float>(srcW));
            y1 = std::clamp(y1, 0.f, static_cast<float>(srcH));
            x2 = std::clamp(x2, 0.f, static_cast<float>(srcW));
            y2 = std::clamp(y2, 0.f, static_cast<float>(srcH));
            const int bx = static_cast<int>(std::lround(x1));
            const int by = static_cast<int>(std::lround(y1));
            const int bw = static_cast<int>(std::lround(x2 - x1));
            const int bh = static_cast<int>(std::lround(y2 - y1));
            if (bw < 1 || bh < 1) continue;
            dets.push_back({bestC, bestS, cv::Rect(bx, by, bw, bh), i});
        }

        std::map<int, std::vector<Det>> byClass;
        for (const auto& d : dets) byClass[d.cls].push_back(d);
        const float iouT = static_cast<float>(iou_);
        std::vector<Det> kept;
        for (auto& kv : byClass) {
            std::vector<cv::Rect> boxes;
            std::vector<float> scores;
            for (auto& d : kv.second) { boxes.push_back(d.box); scores.push_back(d.score); }
            std::vector<int> idx;
            cv::dnn::NMSBoxes(boxes, scores, confT, iouT, idx);
            for (int k : idx) kept.push_back(kv.second[k]);
        }
        std::sort(kept.begin(), kept.end(),
                  [](const Det& a, const Det& b) { return a.score > b.score; });
        if (static_cast<int>(kept.size()) > maxCount_) kept.resize(maxCount_);

        const float kT = static_cast<float>(kptConf_);
        cv::Mat outImg = src.clone();
        json byCls = json::object();
        json boxes = json::array();
        float best = 0.f;
        double firstAngle = -1e9;
        const double rad2deg = 180.0 / CV_PI;
        int idx = 0;
        for (const auto& d : kept) {
            const std::string& disp = labels[d.cls];
            byCls[disp] = byCls.value(disp, 0) + 1;
            best = std::max(best, d.score);
            json kpts = json::array();
            std::vector<cv::Point2f> pts(K);
            std::vector<float> kcs(K, 0.f);
            for (int k = 0; k < K; ++k) {
                const float kx = base[static_cast<size_t>(4 + nc + 3 * k) * N + d.anchor];
                const float ky = base[static_cast<size_t>(4 + nc + 3 * k + 1) * N + d.anchor];
                const float kc = base[static_cast<size_t>(4 + nc + 3 * k + 2) * N + d.anchor];
                const float sx = std::clamp(static_cast<float>((kx - padL) / scl),
                                            0.f, static_cast<float>(srcW));
                const float sy = std::clamp(static_cast<float>((ky - padT) / scl),
                                            0.f, static_cast<float>(srcH));
                pts[k] = cv::Point2f(sx, sy);
                kcs[k] = kc;
                kpts.push_back(json::array({sx, sy, kc}));
            }
            double angleDeg = -1e9;
            if (K >= 3 && kcs[0] >= kT && kcs[1] >= kT && kcs[2] >= kT) {
                const cv::Point2f vTip = pts[1] - pts[0];
                const cv::Point2f vRef = pts[2] - pts[0];
                const double cross = static_cast<double>(vRef.x) * vTip.y -
                                     static_cast<double>(vRef.y) * vTip.x;
                const double dot = static_cast<double>(vRef.x) * vTip.x +
                                   static_cast<double>(vRef.y) * vTip.y;
                angleDeg = std::fabs(std::atan2(cross, dot)) * rad2deg;
                if (firstAngle < -1e8) firstAngle = angleDeg;
            }
            json jb = {{"cls", disp}, {"conf", d.score},
                       {"x", d.box.x}, {"y", d.box.y},
                       {"w", d.box.width}, {"h", d.box.height},
                       {"cx", d.box.x + d.box.width / 2},
                       {"cy", d.box.y + d.box.height / 2},
                       {"kpts", kpts}};
            if (angleDeg > -1e8) jb["angle"] = angleDeg;
            boxes.push_back(std::move(jb));

            if (draw_) {
                const cv::Scalar col = poseColorOf(d.cls);
                cv::rectangle(outImg, d.box, col, 2, cv::LINE_AA);
                // 骨架连线（相邻关键点，且两端都达到阈值）
                for (int k = 0; k + 1 < K; ++k) {
                    if (kcs[k] >= kT && kcs[k + 1] >= kT) {
                        cv::line(outImg, pts[k], pts[k + 1], col, 2, cv::LINE_AA);
                    }
                }
                for (int k = 0; k < K; ++k) {
                    if (kcs[k] < kT) continue;
                    cv::circle(outImg, pts[k], 4, col, cv::FILLED, cv::LINE_AA);
                    cv::circle(outImg, pts[k], 5, cv::Scalar(20, 22, 28), 1, cv::LINE_AA);
                    cv::putText(outImg, std::to_string(k + 1),
                                cv::Point(static_cast<int>(pts[k].x) + 6,
                                          static_cast<int>(pts[k].y) - 6),
                                cv::FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv::LINE_AA);
                    if (drawCenter_) {
                        std::ostringstream koss;
                        koss << k + 1 << ":(" << static_cast<int>(std::lround(pts[k].x)) << ","
                             << static_cast<int>(std::lround(pts[k].y)) << ")";
                        drawHudText(outImg, koss.str(),
                                    cv::Point(std::clamp(static_cast<int>(pts[k].x) + 6, 0,
                                                         std::max(0, outImg.cols - 90)),
                                              std::clamp(static_cast<int>(pts[k].y) + 16, 12,
                                                         outImg.rows - 6)),
                                    cv::Scalar(0, 255, 255), 0.4);
                    }
                }
                if (drawIndex_) {
                    drawHudText(outImg, "#" + std::to_string(idx + 1),
                                cv::Point(d.box.x + 4, d.box.y + 15), cv::Scalar(0, 255, 255),
                                0.5);
                }
                std::ostringstream oss;
                oss << names[d.cls] << " " << static_cast<int>(std::lround(d.score * 100)) << "%";
                const std::string label = oss.str();
                int baseline = 0;
                const double fs = 0.5;
                const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, fs, 1, &baseline);
                int ly = d.box.y - 5;
                if (ly - ts.height < 0) ly = d.box.y + ts.height + 6;
                const int lx = std::clamp(d.box.x, 0, std::max(0, outImg.cols - ts.width - 10));
                cv::rectangle(outImg, cv::Rect(lx, ly - ts.height - 5, ts.width + 8, ts.height + 7),
                              col, cv::FILLED);
                cv::putText(outImg, label, cv::Point(lx + 4, ly - 2), cv::FONT_HERSHEY_SIMPLEX,
                            fs, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
                if (angleDeg > -1e8 && drawAngle_) {
                    if (kcs[0] >= kT && kcs[1] >= kT && kcs[2] >= kT) {
                        drawAngleArc(outImg, pts[0], pts[2], pts[1], col, 34);
                    }
                    std::ostringstream aoss;
                    aoss << "ang " << std::fixed << std::setprecision(1) << angleDeg << " deg";
                    drawHudText(outImg, aoss.str(),
                                cv::Point(std::clamp(d.box.x, 0, std::max(0, outImg.cols - 120)),
                                          std::min(outImg.rows - 8, d.box.y + d.box.height + 18)),
                                col, 0.5);
                }
            }
            ++idx;
        }

        stats["count"] = static_cast<int>(kept.size());
        stats["hit"] = !kept.empty();
        stats["best"] = best;
        stats["classes"] = byCls;
        stats["boxes"] = boxes;
        stats["kptNames"] = kptNames;
        if (firstAngle > -1e8) stats["angle"] = firstAngle;
        stats["model"] = item.name;
        if (draw_) {
            const std::string head = "YOLO pose " + std::to_string(kept.size()) + " obj";
            drawTag(outImg, cv::Point(12, 26), head, accentColor(), 0.6);
        }
        out = outImg;
    }

private:
    static cv::Scalar poseColorOf(int cls) {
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
    int maxCount_ = 20;
    double kptConf_ = 0.5;
    bool draw_ = true;
    bool drawCenter_ = false;
    bool drawAngle_ = true;
    bool drawIndex_ = false;
    std::vector<std::string> filter_;
};

// YOLO11-obb ONNX：输出 [1, 4+nc+1, N]（cx,cy,w,h + 类别分数 + 角度弧度）。
// 角度与 Ultralytics xywhr2xyxyxyxy 同约定；按类别做旋转框 IoU NMS；
// 输出 angle 归一到 (-90, 90]（度）与四角点，绘制旋转框。
class YoloObbOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"yolo_obb", "YOLO 旋转框", "识别",
                        {mkModel("aiModel", "模型"),
                         mkFloat("conf", "置信度阈值", 0.05, 0.95, 0.25, 0.05, true),
                         mkFloat("iou", "NMS IoU", 0.05, 0.95, 0.45, 0.05),
                         mkInt("imgsz", "输入尺寸", 320, 1280, 448, "int", "number"),
                         mkInt("maxCount", "最多目标数", 1, 200, 50),
                         mkStr("classFilter", "类别过滤（逗号分隔）", ""),
                         mkBool("draw", "绘制旋转框", true),
                         mkBool("drawCenter", "绘制中心与坐标", false),
                         mkBool("drawAngle", "绘制方向线与角度", true),
                         mkBool("drawIndex", "绘制序号", false)}};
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
        drawAngle_ = pBool(p, "drawAngle", true);
        drawIndex_ = pBool(p, "drawIndex", false);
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
        const double scl = std::min(imgsz / static_cast<double>(srcW),
                                    imgsz / static_cast<double>(srcH));
        const int nw = std::max(1, static_cast<int>(std::lround(srcW * scl)));
        const int nh = std::max(1, static_cast<int>(std::lround(srcH * scl)));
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
            stats["error"] = "模型输出维度异常：需要 YOLO OBB 导出格式 [1, 4+nc+1, N]";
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
        const int nc = C - 5;
        if (nc < 1) {
            stats["error"] = "旋转框模型输出通道数异常（C=" + std::to_string(C) + "）";
            stats["hit"] = false;
            return;
        }
        std::vector<std::string> names = item.classes;
        if (static_cast<int>(names.size()) != nc) names.resize(nc);
        for (int c = 0; c < nc; ++c) {
            if (names[c].empty()) names[c] = "class" + std::to_string(c);
            if (hasNonAscii(names[c])) names[c] = "class" + std::to_string(c);
        }
        std::vector<std::string> labels = item.labels;
        if (static_cast<int>(labels.size()) != nc) labels = names;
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

        struct Det {
            int cls;
            float score;
            double cx, cy, w, h;
            double angleRad;
            double angleDeg;     // 归一化展示角 (-90, 90]
            cv::Point2f corners[4];
            cv::RotatedRect rr;
        };
        std::vector<Det> dets;
        const float* base = raw.ptr<float>();
        const float confT = static_cast<float>(conf_);
        const int angCh = 4 + nc;
        for (int i = 0; i < N; ++i) {
            int bestC = -1;
            float bestS = -1.f;
            for (int c = 0; c < nc; ++c) {
                if (!allow[c]) continue;
                const float s = base[static_cast<size_t>(4 + c) * N + i];
                if (s > bestS) { bestS = s; bestC = c; }
            }
            if (bestC < 0 || bestS < confT) continue;
            const float cxIn = base[static_cast<size_t>(0) * N + i];
            const float cyIn = base[static_cast<size_t>(1) * N + i];
            const float wIn = base[static_cast<size_t>(2) * N + i];
            const float hIn = base[static_cast<size_t>(3) * N + i];
            const double angleRad = base[static_cast<size_t>(angCh) * N + i];
            Det d;
            d.cls = bestC;
            d.score = bestS;
            d.cx = (cxIn - padL) / scl;
            d.cy = (cyIn - padT) / scl;
            d.w = wIn / scl;
            d.h = hIn / scl;
            d.angleRad = angleRad;
            d.angleDeg = normAngleDeg(angleRad * 180.0 / CV_PI);
            if (!(d.w > 1.0) || !(d.h > 1.0)) continue;
            d.cx = std::clamp(d.cx, 0.0, static_cast<double>(srcW));
            d.cy = std::clamp(d.cy, 0.0, static_cast<double>(srcH));
            obbCorners(d.cx, d.cy, d.w, d.h, angleRad, d.corners);
            d.rr = cv::minAreaRect(std::vector<cv::Point2f>(d.corners, d.corners + 4));
            dets.push_back(d);
        }

        // 按类别旋转框 IoU NMS（按置信度降序贪心）
        std::map<int, std::vector<Det>> byClass;
        for (const auto& d : dets) byClass[d.cls].push_back(d);
        const double iouT = iou_;
        std::vector<Det> kept;
        for (auto& kv : byClass) {
            auto& arr = kv.second;
            std::sort(arr.begin(), arr.end(),
                      [](const Det& a, const Det& b) { return a.score > b.score; });
            std::vector<char> dead(arr.size(), 0);
            for (size_t a = 0; a < arr.size(); ++a) {
                if (dead[a]) continue;
                kept.push_back(arr[a]);
                for (size_t b = a + 1; b < arr.size(); ++b) {
                    if (dead[b]) continue;
                    if (obbIoU(arr[a].rr, arr[b].rr) > iouT) dead[b] = 1;
                }
            }
        }
        std::sort(kept.begin(), kept.end(),
                  [](const Det& a, const Det& b) { return a.score > b.score; });
        if (static_cast<int>(kept.size()) > maxCount_) kept.resize(maxCount_);

        cv::Mat outImg = src.clone();
        json byCls = json::object();
        json boxes = json::array();
        float best = 0.f;
        int idx = 0;
        for (const auto& d : kept) {
            const std::string& disp = labels[d.cls];
            byCls[disp] = byCls.value(disp, 0) + 1;
            best = std::max(best, d.score);
            json pts = json::array();
            std::vector<cv::Point> poly;
            for (int k = 0; k < 4; ++k) {
                const float px = std::clamp(d.corners[k].x, 0.f, static_cast<float>(srcW));
                const float py = std::clamp(d.corners[k].y, 0.f, static_cast<float>(srcH));
                pts.push_back(json::array({px, py}));
                poly.emplace_back(static_cast<int>(std::lround(px)),
                                  static_cast<int>(std::lround(py)));
            }
            boxes.push_back({{"cls", disp}, {"conf", d.score},
                             {"cx", d.cx}, {"cy", d.cy},
                             {"w", d.w}, {"h", d.h},
                             {"angle", d.angleDeg},
                             {"points", pts}});
            if (draw_) {
                const cv::Scalar col = obbColorOf(d.cls);
                cv::polylines(outImg, poly, true, col, 2, cv::LINE_AA);
                // 中心标记
                const cv::Point c(static_cast<int>(std::lround(d.cx)),
                                  static_cast<int>(std::lround(d.cy)));
                cv::circle(outImg, c, 3, col, cv::FILLED, cv::LINE_AA);
                const cv::Scalar infoCol(0, 255, 255);
                if (drawCenter_) {
                    cv::drawMarker(outImg, c, infoCol, cv::MARKER_CROSS, 16, 1, cv::LINE_AA);
                    std::ostringstream coss;
                    coss << "(" << c.x << "," << c.y << ") "
                         << static_cast<int>(std::lround(d.w)) << "x"
                         << static_cast<int>(std::lround(d.h));
                    drawHudText(outImg, coss.str(), cv::Point(c.x + 7, c.y + 16), infoCol, 0.42);
                }
                if (drawAngle_) {
                    // 方向线沿旋转框宽度方向 + 角度弧（0° → angleDeg）
                    const cv::Point2f dir =
                        dirDegFast(d.angleDeg);
                    const cv::Point tip(static_cast<int>(std::lround(d.cx + dir.x * (d.w / 2 + 16))),
                                        static_cast<int>(std::lround(d.cy + dir.y * (d.w / 2 + 16))));
                    cv::line(outImg, c, tip, infoCol, 2, cv::LINE_AA);
                    cv::circle(outImg, tip, 4, infoCol, cv::FILLED, cv::LINE_AA);
                    const cv::Point2f q(static_cast<float>(d.cx + 26.0),
                                        static_cast<float>(d.cy));
                    const cv::Point2f t(static_cast<float>(d.cx + 26.0 * std::cos(d.angleDeg * CV_PI / 180.0)),
                                        static_cast<float>(d.cy + 26.0 * std::sin(d.angleDeg * CV_PI / 180.0)));
                    drawAngleArc(outImg, cv::Point2f(static_cast<float>(d.cx), static_cast<float>(d.cy)),
                                 q, t, infoCol, 26);
                    std::ostringstream aoss;
                    aoss << "ang " << std::fixed << std::setprecision(1) << d.angleDeg << " deg";
                    drawHudText(outImg, aoss.str(),
                                cv::Point(std::clamp(c.x + 7, 0, std::max(0, outImg.cols - 100)),
                                          std::clamp(c.y - 8, 12, outImg.rows - 6)),
                                infoCol, 0.44);
                }
                if (drawIndex_) {
                    drawHudText(outImg, "#" + std::to_string(idx + 1),
                                cv::Point(std::clamp(c.x + 8, 0, std::max(0, outImg.cols - 40)),
                                          std::clamp(c.y - 24, 12, outImg.rows - 6)),
                                infoCol, 0.5);
                }
                std::ostringstream oss;
                oss << names[d.cls] << " " << static_cast<int>(std::lround(d.score * 100)) << "%";
                const std::string label = oss.str();
                int baseline = 0;
                const double fs = 0.5;
                const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, fs, 1, &baseline);
                int tx = static_cast<int>(d.cx) - ts.width / 2;
                tx = std::clamp(tx, 0, std::max(0, outImg.cols - ts.width - 10));
                int ty = static_cast<int>(std::min({d.corners[0].y, d.corners[1].y,
                                                    d.corners[2].y, d.corners[3].y})) - 6;
                if (ty - ts.height < 0) ty = ts.height + 8;
                cv::rectangle(outImg, cv::Rect(tx - 3, ty - ts.height - 4, ts.width + 8, ts.height + 7),
                              col, cv::FILLED);
                cv::putText(outImg, label, cv::Point(tx + 1, ty), cv::FONT_HERSHEY_SIMPLEX,
                            fs, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
            }
            ++idx;
        }

        stats["count"] = static_cast<int>(kept.size());
        stats["hit"] = !kept.empty();
        stats["best"] = best;
        stats["classes"] = byCls;
        stats["boxes"] = boxes;
        stats["model"] = item.name;
        if (draw_) {
            const std::string head = "YOLO obb " + std::to_string(kept.size()) + " obj";
            drawTag(outImg, cv::Point(12, 26), head, accentColor(), 0.6);
        }
        out = outImg;
    }

private:
    // 与 Ultralytics xywhr2xyxyxyxy 一致的四角顺序
    static void obbCorners(double cx, double cy, double w, double h, double angleRad,
                           cv::Point2f out[4]) {
        const double c = std::cos(angleRad), s = std::sin(angleRad);
        const double dxw = w / 2.0 * c, dyw = w / 2.0 * s;
        const double dxh = -h / 2.0 * s, dyh = h / 2.0 * c;
        out[0] = cv::Point2f(static_cast<float>(cx + dxw + dxh), static_cast<float>(cy + dyw + dyh));
        out[1] = cv::Point2f(static_cast<float>(cx + dxw - dxh), static_cast<float>(cy + dyw - dyh));
        out[2] = cv::Point2f(static_cast<float>(cx - dxw - dxh), static_cast<float>(cy - dyw - dyh));
        out[3] = cv::Point2f(static_cast<float>(cx - dxw + dxh), static_cast<float>(cy - dyw + dyh));
    }

    static double normAngleDeg(double deg) {
        double d = std::fmod(deg + 90.0, 180.0);
        if (d < 0) d += 180.0;
        return d - 90.0;
    }

    static double obbIoU(const cv::RotatedRect& a, const cv::RotatedRect& b) {
        std::vector<cv::Point2f> inter;
        const int t = cv::rotatedRectangleIntersection(a, b, inter);
        if (t == cv::INTERSECT_NONE || inter.size() < 3) return 0.0;
        std::vector<cv::Point2f> hull;
        cv::convexHull(inter, hull);
        const double interArea = std::fabs(cv::contourArea(hull));
        const double areaA = static_cast<double>(a.size.width) * a.size.height;
        const double areaB = static_cast<double>(b.size.width) * b.size.height;
        const double uni = areaA + areaB - interArea;
        if (interArea <= 0.0 || uni <= 1e-6) return 0.0;
        return interArea / uni;
    }

    static cv::Scalar obbColorOf(int cls) {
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
    bool drawAngle_ = true;
    bool drawIndex_ = false;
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
                         mkBool("draw", "绘制结果", true),
                         mkBool("drawProb", "绘制 Top-2 概率条", false)}};
        return i;
    }

    void setParams(const json& p) override {
        model_ = pStr(p, "aiModel", "");
        expected_ = pStr(p, "expected", "");
        minConf_ = pNum(p, "minConf", 0.5, 0.01, 0.99);
        draw_ = pBool(p, "draw", true);
        drawProb_ = pBool(p, "drawProb", false);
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
            if (drawProb_) {
                // Top-2 概率条
                std::vector<int> order(nc);
                for (int i = 0; i < nc; ++i) order[i] = i;
                std::sort(order.begin(), order.end(),
                          [&probs](int a, int b) { return probs[a] > probs[b]; });
                int by = 10 + ts.height + 24;
                const int barW = 190, barH = 14;
                for (int k = 0; k < std::min(2, nc); ++k) {
                    const int ci = order[k];
                    const cv::Rect bar(12, by, barW, barH);
                    cv::rectangle(outImg, bar, cv::Scalar(30, 34, 40), cv::FILLED);
                    cv::rectangle(outImg, bar, cv::Scalar(96, 102, 110), 1, cv::LINE_AA);
                    const int fw = static_cast<int>(std::clamp(probs[ci] * barW, 0.0, (double)barW));
                    cv::rectangle(outImg, cv::Rect(12, by, fw, barH),
                                  ci == bestIdx ? cv::Scalar(80, 220, 120)
                                                : cv::Scalar(74, 158, 255),
                                  cv::FILLED);
                    std::ostringstream poss;
                    poss << (hasNonAscii(classes[ci]) ? "cls" : classes[ci]) << ci << " "
                         << static_cast<int>(std::lround(probs[ci] * 100)) << "%";
                    drawHudText(outImg, poss.str(), cv::Point(12 + barW + 8, by + 11),
                                cv::Scalar(255, 255, 255), 0.42);
                    by += barH + 10;
                }
            }
        }
        out = outImg;
    }

private:
    std::string model_;
    std::string expected_;
    double minConf_ = 0.5;
    bool draw_ = true;
    bool drawProb_ = false;
};

inline void registerAiOps(Registry& r) {
    r.add("yolo_detect", [] { return std::make_unique<YoloDetectOp>(); });
    r.add("yolo_cls", [] { return std::make_unique<YoloClsOp>(); });
    r.add("yolo_seg", [] { return std::make_unique<YoloSegOp>(); });
    r.add("yolo_pose", [] { return std::make_unique<YoloPoseOp>(); });
    r.add("yolo_obb", [] { return std::make_unique<YoloObbOp>(); });
}

} // namespace ops
