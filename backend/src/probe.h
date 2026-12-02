#pragma once
// 能力自检（probe）：对没有用户路径的函数跑一次最小可运行调用。
//
// 这些函数分三类：
//   1. 数学/线性代数（PCA、SVD、gemm、solve）—— 输入是矩阵不是图像，做节点只是计算器
//   2. 内部工具（getDerivKernels 之外的 ellipse2Poly 等）—— 已被节点内部调用
//   3. 需要额外数据（色差标定系数、Charuco 板、广义霍夫模板）
//
// probe 的价值不是凑覆盖率，而是换机器/换 OpenCV 版本时能直接回答
// 「这个能力在当前环境到底能不能用」。

#include <nlohmann/json.hpp>
#include <opencv2/calib.hpp>
#include <opencv2/core.hpp>
#include <opencv2/features.hpp>
#include <opencv2/geometry/2d.hpp>
#include <opencv2/geometry/3d.hpp>
#include <opencv2/geometry/mst.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/objdetect/aruco_dictionary.hpp>
#include <opencv2/objdetect/charuco_detector.hpp>
#include <opencv2/photo.hpp>
#include <opencv2/photo/ccm.hpp>
#include <opencv2/video/tracking.hpp>

#include <chrono>
#include <cstdio>
#include <string>

namespace probe {

// 异常信息只留第一行，避免 JSON 里塞进整段 OpenCV 调用栈
inline std::string brief(const std::string& s) {
    const auto nl = s.find('\n');
    return nl == std::string::npos ? s : s.substr(0, nl);
}

#define PROBE(NAME, ...)                                                          \
    do {                                                                          \
        const auto _t0 = std::chrono::high_resolution_clock::now();               \
        try {                                                                     \
            __VA_ARGS__;                                                          \
            const double _ms = std::chrono::duration<double, std::milli>(         \
                                   std::chrono::high_resolution_clock::now() - _t0) \
                                   .count();                                      \
            out[NAME] = {{"ok", true}, {"ms", _ms}};                              \
        } catch (const cv::Exception& _e) {                                       \
            out[NAME] = {{"ok", false}, {"error", brief(_e.what())}};             \
        } catch (const std::exception& _e) {                                      \
            out[NAME] = {{"ok", false}, {"error", brief(_e.what())}};             \
        }                                                                         \
    } while (0)

inline nlohmann::json run() {
    using nlohmann::json;
    json out = json::object();

    // ---------------- 公共素材 ----------------
    cv::Mat samples = (cv::Mat_<float>(6, 3) << 1, 2, 3, 4, 5, 6, 7, 8, 9,
                                                2, 1, 0, 9, 8, 7, 3, 3, 3);
    cv::Mat m3 = (cv::Mat_<float>(3, 3) << 2, 0, 1, 0, 3, 0, 1, 0, 4);
    cv::Mat eye3 = cv::Mat::eye(3, 3, CV_32F);

    // ---------------- 线性代数 / 矩阵 ----------------
    PROBE("PCACompute", {
        cv::Mat mean, eig;
        cv::PCACompute(samples, mean, eig, 2);
    });
    PROBE("PCAProject", {
        cv::Mat mean, eig;
        cv::PCACompute(samples, mean, eig, 2);
        cv::Mat proj;
        cv::PCAProject(samples, mean, eig, proj);
    });
    PROBE("PCABackProject", {
        cv::Mat mean, eig;
        cv::PCACompute(samples, mean, eig, 2);
        cv::Mat proj, back;
        cv::PCAProject(samples, mean, eig, proj);
        cv::PCABackProject(proj, mean, eig, back);
    });
    PROBE("SVDecomp", {
        cv::Mat w, u, vt;
        cv::SVDecomp(samples, w, u, vt);
    });
    PROBE("SVBackSubst", {
        cv::Mat w, u, vt;
        cv::SVDecomp(samples, w, u, vt);
        cv::Mat rhs = cv::Mat::ones(samples.rows, 1, CV_32F), dst;
        cv::SVBackSubst(w, u, vt, rhs, dst);
    });
    PROBE("eigen", {
        cv::Mat vals, vecs;
        cv::eigen(m3, vals, vecs);
    });
    PROBE("eigenNonSymmetric", {
        cv::Mat vals, vecs;
        cv::eigenNonSymmetric(m3, vals, vecs);
    });
    PROBE("solve", {
        cv::Mat dst;
        cv::solve(m3, eye3, dst, cv::DECOMP_LU);
    });
    PROBE("solveCubic", {
        cv::Mat coeffs = (cv::Mat_<float>(4, 1) << 1, -6, 11, -6), roots;
        cv::solveCubic(coeffs, roots);
    });
    PROBE("solvePoly", {
        cv::Mat coeffs = (cv::Mat_<float>(4, 1) << 1, -6, 11, -6), roots;
        cv::solvePoly(coeffs, roots, 100);
    });
    PROBE("gemm", {
        cv::Mat dst;
        cv::gemm(m3, eye3, 1.0, cv::noArray(), 0.0, dst);
    });
    PROBE("determinant", {
        volatile double d = cv::determinant(m3);
        (void)d;
    });
    PROBE("invert", {
        cv::Mat dst;
        volatile double rc = cv::invert(m3, dst, cv::DECOMP_LU);
        (void)rc;
    });
    PROBE("trace", {
        volatile cv::Scalar t = cv::trace(m3);
        (void)t;
    });
    PROBE("calcCovarMatrix", {
        cv::Mat covar, mean;
        cv::calcCovarMatrix(samples, covar, mean, cv::COVAR_ROWS | cv::COVAR_NORMAL, CV_32F);
    });
    PROBE("Mahalanobis", {
        cv::Mat covar, mean;
        cv::calcCovarMatrix(samples, covar, mean, cv::COVAR_ROWS | cv::COVAR_NORMAL, CV_32F);
        cv::Mat icovar;
        cv::invert(covar, icovar, cv::DECOMP_SVD);
        volatile double d = cv::Mahalanobis(samples.row(0), samples.row(1), icovar);
        (void)d;
    });
    PROBE("batchDistance", {
        cv::Mat dist, nidx;
        cv::batchDistance(samples, samples, dist, CV_32F, nidx, cv::NORM_L2, 3);
    });
    PROBE("mulTransposed", {
        cv::Mat dst;
        cv::mulTransposed(samples, dst, true);
    });
    PROBE("completeSymm", {
        cv::Mat m = m3.clone();
        cv::completeSymm(m, false);
    });
    PROBE("setIdentity", {
        cv::Mat m = cv::Mat::zeros(3, 3, CV_32F);
        cv::setIdentity(m, cv::Scalar(2));
    });
    PROBE("checkRange", {
        volatile bool ok = cv::checkRange(m3, true, nullptr, 0.0, 10.0);
        (void)ok;
    });
    PROBE("finiteMask", {
        cv::Mat mask;
        cv::finiteMask(m3, mask);
    });
    PROBE("hasNonZero", {
        volatile bool b = cv::hasNonZero(m3);
        (void)b;
    });
    PROBE("patchNaNs", {
        cv::Mat m = m3.clone();
        cv::patchNaNs(m, 0.0);
    });
    PROBE("borderInterpolate", {
        volatile int v = cv::borderInterpolate(-1, 10, cv::BORDER_REFLECT_101);
        (void)v;
    });
    PROBE("broadcast", {
        cv::Mat src = (cv::Mat_<float>(1, 3) << 1, 2, 3), dst;
        cv::Mat shape = (cv::Mat_<int>(1, 2) << 4, 3);
        cv::broadcast(src, shape, dst);
    });
    PROBE("flipND", {
        cv::Mat dst;
        cv::flipND(m3, dst, 0);
    });
    PROBE("transposeND", {
        cv::Mat dst;
        cv::transposeND(m3, std::vector<int>{1, 0}, dst);
    });
    PROBE("copyTo", {
        cv::Mat dst;
        cv::copyTo(m3, dst, cv::noArray());
    });
    PROBE("repeat", {
        cv::Mat dst;
        cv::repeat(m3, 2, 2, dst);
    });
    PROBE("sort", {
        cv::Mat dst;
        cv::sort(m3, dst, cv::SORT_EVERY_ROW | cv::SORT_ASCENDING);
    });
    PROBE("sortIdx", {
        cv::Mat dst;
        cv::sortIdx(m3, dst, cv::SORT_EVERY_ROW | cv::SORT_ASCENDING);
    });
    PROBE("randShuffle", {
        cv::Mat m = m3.clone();
        cv::randShuffle(m, 1.0);
    });
    PROBE("setRNGSeed", {
        cv::setRNGSeed(12345);
        cv::theRNG().state = cv::getTickCount();
    });

    // ---------------- 频域与点集变换 ----------------
    PROBE("mulSpectrums", {
        cv::Mat a = cv::Mat::zeros(16, 16, CV_32FC2), b = cv::Mat::zeros(16, 16, CV_32FC2);
        a.at<cv::Vec2f>(0, 0) = cv::Vec2f(1, 0);
        b.at<cv::Vec2f>(0, 0) = cv::Vec2f(2, 0);
        cv::Mat c;
        cv::mulSpectrums(a, b, c, 0, false);
    });
    PROBE("divSpectrums", {
        cv::Mat a = cv::Mat::zeros(16, 16, CV_32FC2), b = cv::Mat::ones(16, 16, CV_32FC2);
        cv::Mat c;
        cv::divSpectrums(a, b, c, 0, false);
    });
    PROBE("polarToCart", {
        cv::Mat mag = (cv::Mat_<float>(1, 4) << 1, 2, 3, 4);
        cv::Mat ang = (cv::Mat_<float>(1, 4) << 0.1f, 0.2f, 0.3f, 0.4f);
        cv::Mat x, y;
        cv::polarToCart(mag, ang, x, y, false);
    });
    PROBE("transform", {
        // 单通道输入要 1×2 矩阵（scn+1 == m.cols），dst = a*src + b
        cv::Mat M = (cv::Mat_<float>(1, 2) << 1.5f, 10.f);
        cv::Mat dst;
        cv::transform(m3, dst, M);
    });
    PROBE("perspectiveTransform", {
        // 2 通道点需要 3 列变换矩阵；用 1×3 CV_32FC2，m 是 3×3
        cv::Mat src = (cv::Mat_<cv::Vec2f>(1, 3) <<
                       cv::Vec2f(1, 1), cv::Vec2f(2, 2), cv::Vec2f(3, 3));
        cv::Mat M = (cv::Mat_<double>(3, 3) << 1, 0, 2, 0, 1, 3, 0, 0, 1);
        cv::Mat dst;
        cv::perspectiveTransform(src, dst, M);
    });

    // ---------------- 形态学与绘制（直接调用，不经 morphologyEx/drawContours） ----------------
    PROBE("erode", {
        cv::Mat img = cv::Mat::zeros(64, 64, CV_8UC1), dst;
        cv::rectangle(img, cv::Rect(16, 16, 32, 32), cv::Scalar(255), cv::FILLED);
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        cv::erode(img, dst, kernel);
    });
    PROBE("fillPoly", {
        cv::Mat img = cv::Mat::zeros(64, 64, CV_8UC3);
        std::vector<std::vector<cv::Point>> pts{{{10, 10}, {50, 10}, {30, 50}}};
        cv::fillPoly(img, pts, cv::Scalar(0, 200, 120));
    });
    PROBE("fillConvexPoly", {
        cv::Mat img = cv::Mat::zeros(64, 64, CV_8UC3);
        std::vector<cv::Point> pts{{10, 10}, {50, 10}, {30, 50}};
        cv::fillConvexPoly(img, pts, cv::Scalar(0, 200, 120));
    });

    // ---------------- 形状 / 变换 ----------------
    PROBE("boxPoints", {
        cv::RotatedRect r(cv::Point2f(32, 32), cv::Size2f(20, 12), 15.f);
        cv::Mat pts;
        cv::boxPoints(r, pts);
    });
    PROBE("getClosestEllipsePoints", {
        cv::RotatedRect r(cv::Point2f(32, 32), cv::Size2f(20, 12), 15.f);
        cv::Mat pts = (cv::Mat_<cv::Vec2f>(4, 1) <<
                       cv::Vec2f(0, 0), cv::Vec2f(64, 0),
                       cv::Vec2f(0, 64), cv::Vec2f(64, 64));
        cv::Mat closest;
        cv::getClosestEllipsePoints(r, pts, closest);
    });
    PROBE("getAffineTransform", {
        cv::Point2f src[3] = {{0, 0}, {64, 0}, {0, 64}};
        cv::Point2f dst[3] = {{0, 0}, {60, 4}, {4, 60}};
        cv::Mat M = cv::getAffineTransform(src, dst);
    });
    PROBE("invertAffineTransform", {
        cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0.1, 2, 0, 1, 3), iM;
        cv::invertAffineTransform(M, iM);
    });

    // ---------------- 广义霍夫：只创建，不检测（Guil 在 1280×1024 上会跑几十秒） ----------------
    PROBE("createGeneralizedHoughBallard", { cv::createGeneralizedHoughBallard(); });
    PROBE("createGeneralizedHoughGuil", { cv::createGeneralizedHoughGuil(); });

    // ---------------- 特殊输入 ----------------
    PROBE("cvtColorTwoPlane", {
        cv::Mat y = cv::Mat::zeros(64, 64, CV_8UC1);
        cv::Mat uv = cv::Mat::zeros(32, 32, CV_8UC2);
        cv::Mat dst;
        cv::cvtColorTwoPlane(y, uv, dst, cv::COLOR_YUV2BGR_NV12);
    });
    PROBE("find4QuadCornerSubpix", {
        cv::Mat img = cv::Mat::zeros(200, 200, CV_8UC1);
        for (int r = 0; r < 500; r += 50)
            for (int c = 0; c < 500; c += 50)
                if (((r / 50) + (c / 50)) % 2 == 0)
                    cv::rectangle(img, cv::Rect(c, r, 50, 50), cv::Scalar(255), cv::FILLED);
        std::vector<cv::Point2f> corners{{50, 50}, {100, 50}, {150, 50}};
        cv::find4QuadCornerSubpix(img, corners, cv::Size(5, 5));
    });

    // ---------------- 标定板 ----------------
    PROBE("extendDictionary", {
        cv::aruco::Dictionary base =
            cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50);
        volatile int rows = cv::aruco::extendDictionary(10, 4, base, 0).bytesList.rows;
        (void)rows;
    });
    PROBE("buildMST", {
        std::vector<cv::MSTEdge> edges;
        edges.push_back({0, 1, 1.0});
        edges.push_back({1, 2, 2.0});
        edges.push_back({0, 2, 5.0});
        std::vector<cv::MSTEdge> result;
        cv::buildMST(3, edges, result, cv::MST_PRIM, 0);
    });

    // ---------------- Charuco ----------------
    PROBE("drawDetectedCornersCharuco", {
        cv::aruco::Dictionary dict =
            cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50);
        cv::aruco::CharucoBoard board(cv::Size(5, 7), 0.04f, 0.02f, dict);
        cv::aruco::CharucoDetector detector(board);
        cv::Mat img(240, 320, CV_8UC3, cv::Scalar::all(255));
        std::vector<cv::Point2f> corners;
        std::vector<int> ids;
        detector.detectBoard(img, corners, ids);
        cv::aruco::drawDetectedCornersCharuco(img, corners, ids);
    });
    PROBE("drawDetectedDiamonds", {
        cv::Mat img(240, 320, CV_8UC3, cv::Scalar::all(255));
        std::vector<std::vector<cv::Point2f>> diamondCorners{
            {{10, 10}, {60, 10}, {60, 60}, {10, 60}}};
        std::vector<int> diamondIds{7};
        std::vector<cv::Vec4i> ids4{cv::Vec4i(7, 0, 0, 0)};
        cv::aruco::drawDetectedDiamonds(img, diamondCorners, ids4);
    });

    // ---------------- 相机几何补漏（两个已知坑，probe 如实记录本机行为） ----------------
    // 本机 OpenCV 5.0 的 decomposeProjectionMatrix 内部 3x4 拆 3x3+3x1 会触发
    // core/matmul 的 total_sz 断言；P2 已用 RQDecomp3x3 替代。这里保留最小调用，
    // 让换机器/换版本后能一眼看到它是否已修好。
    PROBE("decomposeProjectionMatrix", {
        cv::Mat P = (cv::Mat_<double>(3, 4) << 800, 0, 320, 0, 0, 800, 240, 0, 0, 0, 1, 100);
        cv::Mat K, R, t, rotMtx, euler;
        cv::decomposeProjectionMatrix(P, K, R, t, rotMtx, euler);
    });
    // sampsonDistance 的量级随 F 归一化方式浮动，UI 展示用内点率更直观，
    // 所以只进 probe 验证函数可用。
    PROBE("sampsonDistance", {
        cv::Mat F = (cv::Mat_<double>(3, 3) << 0, 0, 0.001, 0, 0, -0.002, -0.001, 0.002, 0);
        cv::Mat p1 = (cv::Mat_<double>(1, 2) << 100, 120);
        cv::Mat p2 = (cv::Mat_<double>(1, 2) << 110, 125);
        volatile double d = cv::sampsonDistance(p1, p2, F);
        (void)d;
    });

    // ---------------- photo 特殊参数 ----------------
    PROBE("gammaCorrection", {
        cv::Mat img = cv::Mat::zeros(64, 64, CV_8UC3), dst;
        cv::ccm::gammaCorrection(img, dst, 2.2);
    });
    PROBE("correctChromaticAberration", {
        // 系数是 4×N CV_32F（行 0/1 = 蓝通道 dx/dy，行 2/3 = 红通道 dx/dy）；
        // 一次多项式 N=3，全零表示无色差，只验证函数可调用
        cv::Mat img(64, 64, CV_8UC3, cv::Scalar::all(120));
        cv::Mat coeff = cv::Mat::zeros(4, 3, CV_32F), dst;
        cv::correctChromaticAberration(img, coeff, dst, img.size(), 1);
    });
    PROBE("loadChromaticAberrationParams", {
        // 用内存 FileStorage 写一段最小合法标定（degree=1 → 每通道 3 个系数），
        // 再读回验证 parser；避免用空节点做负面测试导致误报失败
        const std::string yamlPath = "data/.probe_ca_calib.yml";
        {
            cv::FileStorage fs(yamlPath, cv::FileStorage::WRITE);
            fs << "image_width" << 64 << "image_height" << 64;
            fs << "red_channel" << "{"
               << "coeffs_x" << "[" << 0.0 << 0.0 << 0.0 << "]"
               << "coeffs_y" << "[" << 0.0 << 0.0 << 0.0 << "]" << "}";
            fs << "blue_channel" << "{"
               << "coeffs_x" << "[" << 0.0 << 0.0 << 0.0 << "]"
               << "coeffs_y" << "[" << 0.0 << 0.0 << 0.0 << "]" << "}";
        }
        cv::FileStorage fs(yamlPath, cv::FileStorage::READ);
        cv::Mat coeff;
        cv::Size calibSize;
        int degree = 0;
        cv::loadChromaticAberrationParams(fs.root(), coeff, calibSize, degree);
        fs.release();
        std::remove(yamlPath.c_str());
    });

    // ---------------- 视频 ----------------
    PROBE("computeECC", {
        cv::Mat a(64, 64, CV_8UC1, cv::Scalar(100)), b(64, 64, CV_8UC1, cv::Scalar(110));
        volatile double v = cv::computeECC(a, b);
        (void)v;
    });
    PROBE("buildOpticalFlowPyramid", {
        cv::Mat img(128, 128, CV_8UC1, cv::Scalar(90));
        std::vector<cv::Mat> pyr;
        volatile int levels = cv::buildOpticalFlowPyramid(img, pyr, cv::Size(21, 21), 3);
        (void)levels;
    });

    return out;
}

#undef PROBE

}   // namespace probe
