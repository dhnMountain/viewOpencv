#pragma once
// 序列算子：需要「一组按序的图」而不是「一张图」。
//
// 与视频算子（帧差/背景建模）的区别：那些是逐帧递推，任意帧都能出结果；
// 这两个要攒够 N 帧才能算一次，属于批处理语义。所以它们配合文件夹序列源使用。

#include "param.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>

#include <algorithm>

namespace ops {
namespace sequence {

// ---------- HDR 合成 ----------
// 一组不同曝光的图 → 相机响应曲线 → 辐射图 → 色调映射回 8U。
// 四个 photo 的 HDR 工厂（CalibrateDebevec/Robertson、MergeDebevec/Robertson）
// 都在这里落地，用 method 枚举切换实现。
class HdrMergeOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"hdr_merge", "HDR 合成", "序列",
                        {mkEnum("method", "合成算法", {"debevec", "robertson"}, "debevec", true),
                         mkInt("frames", "收集帧数", 2, 9, 3, "int", "slider", true),
                         mkFloat("gamma", "色调映射 γ", 0.3, 2.5, 1.0, 0.05),
                         mkBool("align", "多曝光对齐", true)}};
        return i;
    }

    void setParams(const json& p) override {
        method_ = pStr(p, "method", "debevec");
        frames_ = pInt(p, "frames", 3, 2, 9);
        gamma_ = pNum(p, "gamma", 1.0, 0.3, 2.5);
        align_ = pBool(p, "align", true);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        if (in.empty()) return;

        // 尺寸变了说明换了一组素材，重新收集
        if (!imgs_.empty() && imgs_.front().size() != in.size()) {
            imgs_.clear();
            times_.clear();
        }
        imgs_.push_back(in.clone());
        // 曝光时间按 2 倍递减：1/60、1/120、1/240……真实素材应按 EXIF 填
        times_.push_back(1.0f / static_cast<float>(60 << (imgs_.size() - 1)));

        if (static_cast<int>(imgs_.size()) < frames_) {
            out = in;
            stats["collecting"] = static_cast<int>(imgs_.size());
            stats["need"] = frames_;
            return;
        }

        std::vector<cv::Mat> src = imgs_;
        try {
            if (align_) {
                std::vector<cv::Mat> aligned;
                cv::Ptr<cv::AlignMTB> mtb = cv::createAlignMTB();
                mtb->process(src, aligned);
                src.swap(aligned);
                stats["aligned"] = true;
            }

            cv::Mat hdr;
            if (method_ == "robertson") {
                cv::Ptr<cv::CalibrateRobertson> cal = cv::createCalibrateRobertson();
                cv::Mat response;
                cal->process(src, response, times_);
                cv::Ptr<cv::MergeRobertson> merge = cv::createMergeRobertson();
                merge->process(src, hdr, times_);
                stats["responseChannels"] = response.channels();
            } else {
                cv::Ptr<cv::CalibrateDebevec> cal = cv::createCalibrateDebevec();
                cv::Mat response;
                cal->process(src, response, times_);
                cv::Ptr<cv::MergeDebevec> merge = cv::createMergeDebevec();
                merge->process(src, hdr, times_, response);
                stats["responseChannels"] = response.channels();
            }

            cv::Ptr<cv::Tonemap> tm = cv::createTonemap(static_cast<float>(gamma_));
            cv::Mat ldr;
            tm->process(hdr, ldr);
            ldr.convertTo(out, CV_8U, 255.0);
            stats["merged"] = static_cast<int>(src.size());
            stats["hdrType"] = hdr.type();
        } catch (const cv::Exception& e) {
            // 帧数不足或曝光差异过小时标定会失败，退化成均值合成，不让链路断掉
            cv::Mat acc = cv::Mat::zeros(in.size(), CV_32FC(in.channels()));
            for (const auto& m : src) {
                cv::Mat f;
                m.convertTo(f, CV_32F);
                acc += f;
            }
            acc.convertTo(out, CV_8U, 1.0 / std::max<size_t>(1, src.size()));
            stats["fallback"] = std::string(e.what()).substr(0, 120);
        }

        imgs_.clear();
        times_.clear();
    }

private:
    std::string method_ = "debevec";
    int frames_ = 3;
    double gamma_ = 1.0;
    bool align_ = true;
    std::vector<cv::Mat> imgs_;
    std::vector<float> times_;
};

// ---------- 多帧去噪 ----------
// 单帧非局部均值在噪点多时会把细节一起抹掉；多帧版本利用时间维度的冗余，
// 保留细节的同时压噪。代价是要多等 N 帧。
class NlmeansMultiOp : public Node {
public:
    const OpInfo& info() const override {
        static OpInfo i{"nlmeans_multi", "多帧去噪", "序列",
                        {mkInt("frames", "窗口帧数", 2, 9, 3, "int", "slider", true),
                         mkFloat("h", "强度", 1.0, 50.0, 8.0, 0.5, true),
                         mkBool("color", "彩色模式", false)}};
        return i;
    }

    void setParams(const json& p) override {
        frames_ = pInt(p, "frames", 3, 2, 9);
        h_ = pNum(p, "h", 8.0, 1.0, 50.0);
        color_ = pBool(p, "color", false);
    }

    void apply(const cv::Mat& in, cv::Mat& out, json& stats) override {
        if (in.empty()) return;
        if (!imgs_.empty() && imgs_.front().size() != in.size()) imgs_.clear();

        imgs_.push_back(in.clone());
        while (static_cast<int>(imgs_.size()) > frames_)
            imgs_.erase(imgs_.begin(), imgs_.begin() + (imgs_.size() - frames_));

        if (static_cast<int>(imgs_.size()) < frames_) {
            out = in;
            stats["collecting"] = static_cast<int>(imgs_.size());
            return;
        }

        const int mid = static_cast<int>(imgs_.size()) / 2;
        if (color_ && in.channels() == 3) {
            cv::fastNlMeansDenoisingColoredMulti(imgs_, out, mid, frames_,
                                                 static_cast<float>(h_),
                                                 static_cast<float>(h_), 7, 21);
        } else {
            cv::fastNlMeansDenoisingMulti(imgs_, out, mid, frames_,
                                          static_cast<float>(h_), 7, 21);
        }
        stats["window"] = static_cast<int>(imgs_.size());
        stats["mid"] = mid;
    }

private:
    int frames_ = 3;
    double h_ = 8.0;
    bool color_ = false;
    std::vector<cv::Mat> imgs_;
};

inline void registerSequenceOps(Registry& r) {
    r.add("hdr_merge",     [] { return std::make_unique<HdrMergeOp>(); });
    r.add("nlmeans_multi", [] { return std::make_unique<NlmeansMultiOp>(); });
}

}   // namespace sequence
}   // namespace ops
