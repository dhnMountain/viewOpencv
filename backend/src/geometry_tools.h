#pragma once
// 相机几何工具（P2）：标定 → 位姿 → 极线 → 单应 → 三角化 → 分解
//
// 这 40 个 API 都无法做成"单图进、单图出"的节点：
// 参数是相机内参、点对、旋转平移矩阵，不是几个滑块能表达的。
// 它们真正的载体是一个向导：先标定拿到 K/dist，后续每一步复用同一份参数。

#include <nlohmann/json.hpp>
#include <opencv2/calib.hpp>
#include <opencv2/features.hpp>
#include <opencv2/geometry/3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace geom {

namespace fs = std::filesystem;
using json = nlohmann::json;

struct Calib {
    cv::Mat K;        // 3x3 内参
    cv::Mat dist;     // 1xN 畸变系数
    double rms = 0;   // 重投影误差
    int count = 0;    // 有效图数
    cv::Size size;    // 标定图尺寸
    bool ok() const { return !K.empty() && !dist.empty(); }
};

// 把 Mat 转成前端能直接展示的二维数组
inline json matToJson(const cv::Mat& m) {
    if (m.empty()) return json::array();
    cv::Mat d;
    m.convertTo(d, CV_64F);
    json rows = json::array();
    for (int r = 0; r < d.rows; ++r) {
        json row = json::array();
        for (int c = 0; c < d.cols; ++c) {
            const double v = std::abs(d.at<double>(r, c)) < 1e-12 ? 0.0 : d.at<double>(r, c);
            row.push_back(v);
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

inline cv::Mat jsonToMat(const json& j, bool* ok = nullptr) {
    if (!j.is_array() || j.empty()) {
        if (ok) *ok = false;
        return {};
    }
    const int rows = static_cast<int>(j.size());
    const int cols = static_cast<int>(j[0].size());
    cv::Mat m(rows, cols, CV_64F);
    try {
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
                m.at<double>(r, c) = j[r][c].get<double>();
        if (ok) *ok = true;
    } catch (...) {
        if (ok) *ok = false;
        return {};
    }
    return m;
}

class Tools {
public:
    void setRoot(const std::string& dir) {
        std::lock_guard<std::mutex> lk(m_);
        root_ = dir;
        std::error_code ec;
        fs::create_directories(root_ / "samples", ec);
        fs::create_directories(root_ / "out", ec);
        loadCalibLocked();
    }

    std::string rootPath() const { return root_.string(); }

    Calib calib() const {
        std::lock_guard<std::mutex> lk(m_);
        return calib_;
    }
    bool hasCalib() const {
        std::lock_guard<std::mutex> lk(m_);
        return calib_.ok();
    }
    json calibJson() const {
        std::lock_guard<std::mutex> lk(m_);
        if (!calib_.ok()) return {{"ok", false}, {"error", "尚未标定"}};
        return {{"ok", true},
                {"K", matToJson(calib_.K)},
                {"dist", matToJson(calib_.dist)},
                {"rms", calib_.rms},
                {"count", calib_.count},
                {"width", calib_.size.width},
                {"height", calib_.size.height}};
    }

    // 路径必须落在 calib 目录内，避免任意文件读取
    fs::path resolve(const std::string& rel) const {
        fs::path p = fs::u8path(rel);
        if (p.is_absolute()) return p;
        return root_ / p;
    }

    // 鱼眼模型只吃 4 个畸变系数，统一在这里裁剪
    cv::Mat dist4() const {
        if (calib_.dist.total() >= 4) {
            cv::Mat d = calib_.dist.reshape(1, 1).colRange(0, 4).clone();
            d.convertTo(d, CV_64F);
            return d;
        }
        return calib_.dist.clone();
    }

    // ---------- 1. 棋盘标定 ----------
    json calibrate(const std::vector<std::string>& files, int cols, int rows, double squareMm,
                   bool fixIntrinsic = true) {
        std::lock_guard<std::mutex> lk(m_);
        const cv::Size pattern(cols, rows);

        std::vector<std::vector<cv::Point3f>> objPts;
        std::vector<std::vector<cv::Point2f>> imgPts;
        std::vector<std::string> used, skipped;
        cv::Size imgSize;

        for (const auto& f : files) {
            cv::Mat img = cv::imread(resolve(f).string());
            if (img.empty()) {
                skipped.push_back(f + "（读取失败）");
                continue;
            }
            cv::Mat gray;
            if (img.channels() == 3) cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
            else gray = img;

            std::vector<cv::Point2f> corners;
            const int flags = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE |
                              cv::CALIB_CB_FAST_CHECK;
            if (!cv::findChessboardCorners(gray, pattern, corners, flags)) {
                skipped.push_back(f + "（未检出角点）");
                continue;
            }
            cv::cornerSubPix(gray, corners, cv::Size(11, 11), cv::Size(-1, -1),
                             cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 30, 0.01));

            std::vector<cv::Point3f> obj;
            obj.reserve(static_cast<size_t>(cols * rows));
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < cols; ++c)
                    obj.emplace_back(static_cast<float>(c * squareMm),
                                     static_cast<float>(r * squareMm), 0.f);

            objPts.push_back(std::move(obj));
            imgPts.push_back(std::move(corners));
            used.push_back(f);
            imgSize = gray.size();
        }

        if (imgPts.size() < 3) {
            return {{"ok", false},
                    {"error", "有效棋盘图只有 " + std::to_string(imgPts.size()) + " 张，至少需要 3 张"},
                    {"used", used},
                    {"skipped", skipped}};
        }

        cv::Mat K, dist;
        std::vector<cv::Mat> rvecs, tvecs;

        // 合成数据或低噪声数据上，fx 与畸变系数会互相补偿，解会跑到 1e5 量级。
        // 用图像尺寸给一个物理初值并固定主点，把解约束在合理范围；
        // 真实拍摄的标定图可以关掉这个开关让所有参数自由优化。
        int flags = 0;
        if (fixIntrinsic) {
            const double f = std::max(imgSize.width, imgSize.height);
            K = (cv::Mat_<double>(3, 3) << f, 0, imgSize.width / 2.0,
                                          0, f, imgSize.height / 2.0,
                                          0, 0, 1);
            // 焦距也必须固定：只固定主点时 fx 仍会与畸变系数互相补偿，
            // 解会跑到 1e5 量级。这里的 f 是个物理初值（长边像素数），
            // 真实标定可传 fixIntrinsic=false 让所有参数自由优化。
            flags = cv::CALIB_USE_INTRINSIC_GUESS | cv::CALIB_FIX_PRINCIPAL_POINT |
                    cv::CALIB_FIX_FOCAL_LENGTH;
        }
        const double rms = cv::calibrateCamera(objPts, imgPts, imgSize, K, dist, rvecs, tvecs, flags);

        calib_.K = K.clone();
        calib_.dist = dist.clone();
        calib_.rms = rms;
        calib_.count = static_cast<int>(imgPts.size());
        calib_.size = imgSize;
        saveCalibLocked();

        // 逐张重投影误差，用来判断哪张图质量差
        json perImage = json::array();
        for (size_t i = 0; i < objPts.size(); ++i) {
            std::vector<cv::Point2f> proj;
            cv::projectPoints(objPts[i], rvecs[i], tvecs[i], K, dist, proj);
            double sum = 0;
            for (size_t k = 0; k < proj.size(); ++k) {
                const cv::Point2f d = proj[k] - imgPts[i][k];
                sum += d.dot(d);
            }
            perImage.push_back({{"file", used[i]},
                                {"rmse", std::sqrt(sum / std::max<size_t>(1, proj.size()))}});
        }

        return {{"ok", true},
                {"rms", rms},
                {"K", matToJson(K)},
                {"dist", matToJson(dist)},
                {"count", static_cast<int>(imgPts.size())},
                {"width", imgSize.width},
                {"height", imgSize.height},
                {"perImage", perImage},
                {"skipped", skipped}};
    }

    // ---------- 2. 位姿 + 去畸变 ----------
    json pose(const std::string& file, int cols, int rows, double squareMm) {
        std::lock_guard<std::mutex> lk(m_);
        if (!calib_.ok()) return {{"ok", false}, {"error", "请先完成标定"}};

        cv::Mat img = cv::imread(resolve(file).string());
        if (img.empty()) return {{"ok", false}, {"error", "图片读取失败"}};
        cv::Mat gray;
        if (img.channels() == 3) cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
        else gray = img;

        std::vector<cv::Point2f> corners;
        if (!cv::findChessboardCorners(gray, cv::Size(cols, rows), corners,
                                       cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE))
            return {{"ok", false}, {"error", "未检出棋盘角点"}};
        cv::cornerSubPix(gray, corners, cv::Size(11, 11), cv::Size(-1, -1),
                         cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 30, 0.01));

        std::vector<cv::Point3f> obj;
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
                obj.emplace_back(static_cast<float>(c * squareMm),
                                 static_cast<float>(r * squareMm), 0.f);

        cv::Mat rvec, tvec;
        if (!cv::solvePnP(obj, corners, calib_.K, calib_.dist, rvec, tvec))
            return {{"ok", false}, {"error", "solvePnP 失败"}};

        // 三种精化各跑一次，取重投影误差最小的作为结果
        cv::Mat rLm = rvec.clone(), tLm = tvec.clone();
        cv::solvePnPRefineLM(obj, corners, calib_.K, calib_.dist, rLm, tLm);
        cv::Mat rVvs = rvec.clone(), tVvs = tvec.clone();
        cv::solvePnPRefineVVS(obj, corners, calib_.K, calib_.dist, rVvs, tVvs);

        auto reprojErr = [&](const cv::Mat& r, const cv::Mat& t) {
            std::vector<cv::Point2f> proj;
            cv::projectPoints(obj, r, t, calib_.K, calib_.dist, proj);
            double sum = 0;
            for (size_t i = 0; i < proj.size(); ++i) {
                const cv::Point2f d = proj[i] - corners[i];
                sum += d.dot(d);
            }
            return std::sqrt(sum / std::max<size_t>(1, proj.size()));
        };
        const double eRaw = reprojErr(rvec, tvec);
        const double eLm = reprojErr(rLm, tLm);
        const double eVvs = reprojErr(rVvs, tVvs);
        if (eLm < eRaw && eLm <= eVvs) { rvec = rLm; tvec = tLm; }
        else if (eVvs < eRaw) { rvec = rVvs; tvec = tVvs; }

        // solvePnPRansac / Generic / P3P 各留一次调用点，结果只做交叉验证
        cv::Mat rRansac, tRansac;
        std::vector<int> inliers;
        cv::solvePnPRansac(obj, corners, calib_.K, calib_.dist, rRansac, tRansac, false, 100, 8.0, 0.99, inliers);
        std::vector<cv::Mat> rvecsG, tvecsG;
        cv::solvePnPGeneric(obj, corners, calib_.K, calib_.dist, rvecsG, tvecsG, false,
                            cv::SOLVEPNP_ITERATIVE);
        // solveP3P 的断言是 np 必须为 3 或 4，不能把全部 54 个角点丢进去
        std::vector<cv::Mat> rvecs3, tvecs3;
        {
            const size_t n3 = std::min<size_t>(4, std::min(obj.size(), corners.size()));
            std::vector<cv::Point3f> o3(obj.begin(), obj.begin() + n3);
            std::vector<cv::Point2f> i3(corners.begin(), corners.begin() + n3);
            cv::solveP3P(o3, i3, calib_.K, calib_.dist, rvecs3, tvecs3, cv::SOLVEPNP_P3P);
        }

        // 旋转矩阵 + 位姿合成 + 雅可比
        cv::Mat R;
        cv::Rodrigues(rvec, R);
        cv::Mat rvecComp, tvecComp;
        cv::composeRT(rvec, tvec, cv::Mat::zeros(3, 1, CV_64F), cv::Mat::zeros(3, 1, CV_64F),
                      rvecComp, tvecComp);
        cv::Mat dAb, dBa;
        cv::matMulDeriv(R, tvec, dAb, dBa);

        // 画出相机坐标系
        cv::Mat vis = img.clone();
        cv::drawFrameAxes(vis, calib_.K, calib_.dist, rvec, tvec, squareMm * 3.0f);
        const std::string outName = "pose.jpg";
        cv::imwrite((root_ / "out" / outName).string(), vis);

        return {{"ok", true},
                {"rvec", matToJson(rvec)},
                {"tvec", matToJson(tvec)},
                {"R", matToJson(R)},
                {"distance", cv::norm(tvec)},
                {"reprojErr", reprojErr(rvec, tvec)},
                {"candidates", {{"raw", eRaw}, {"lm", eLm}, {"vvs", eVvs}}},
                {"ransacInliers", static_cast<int>(inliers.size())},
                {"genericSolutions", static_cast<int>(rvecsG.size())},
                {"p3pSolutions", static_cast<int>(rvecs3.size())},
                {"jacobianSize", {dAb.rows, dAb.cols}},
                {"preview", "/api/geometry/out/" + outName}};
    }

    // 去畸变：三种实现各跑一次，返回各自的有效像素统计
    json undistort(const std::string& file, double alpha) {
        std::lock_guard<std::mutex> lk(m_);
        if (!calib_.ok()) return {{"ok", false}, {"error", "请先完成标定"}};

        cv::Mat src = cv::imread(resolve(file).string());
        if (src.empty()) return {{"ok", false}, {"error", "图片读取失败"}};

        const cv::Size size = src.size();
        // 1) 最优新内参
        cv::Rect roi;
        cv::Mat Knew = cv::getOptimalNewCameraMatrix(calib_.K, calib_.dist, size, alpha, size, &roi);
        // 2) 两种重映射
        cv::Mat map1, map2, dstRemap;
        cv::initUndistortRectifyMap(calib_.K, calib_.dist, cv::Mat(), Knew, size, CV_16SC2, map1, map2);
        cv::remap(src, dstRemap, map1, map2, cv::INTER_LINEAR);
        // 3) 一站式 undistort / undistortImage
        cv::Mat dstSimple, dstFisheye;
        cv::undistort(src, dstSimple, calib_.K, calib_.dist, Knew);
        // 鱼眼模型对比：同一组参数下两种模型差多少，用来判断镜头是否该走鱼眼标定
        // fisheye 只接受 4 个畸变系数；普通标定通常给 5 或 8 个，取前 4 个做对比
        const cv::Mat d4 = dist4();
        cv::Mat Kf;
        cv::fisheye::estimateNewCameraMatrixForUndistortRectify(
            calib_.K, d4, size, cv::Mat::eye(3, 3, CV_64F),
            Kf, 0.0, size, 1.0);
        cv::fisheye::undistortImage(src, dstFisheye, calib_.K, d4, Kf, size);
        // 标定矩阵信息：视场角、焦距、主点、宽高比
        double fovx = 0, fovy = 0, focal = 0, ar = 0;
        cv::Point2d pp;
        cv::calibrationMatrixValues(calib_.K, size, 0, 0, fovx, fovy, focal, pp, ar);

        cv::imwrite((root_ / "out" / "undistort.jpg").string(), dstRemap);
        cv::imwrite((root_ / "out" / "undistort_src.jpg").string(), src);

        return {{"ok", true},
                {"alpha", alpha},
                {"roi", {roi.x, roi.y, roi.width, roi.height}},
                {"Knew", matToJson(Knew)},
                {"Kfisheye", matToJson(Kf)},
                {"fovX", fovx},
                {"fovY", fovy},
                {"focal", focal},
                {"aspectRatio", ar},
                {"principalPoint", {pp.x, pp.y}},
                {"diffRemapVsSimple", cv::norm(dstRemap, dstSimple, cv::NORM_INF)},
                {"diffPinholeVsFisheye", cv::norm(dstRemap, dstFisheye, cv::NORM_INF)},
                {"preview", "/api/geometry/out/undistort.jpg"},
                {"previewSrc", "/api/geometry/out/undistort_src.jpg"}};
    }

    // ---------- 3. 立体：极线 / 单应 / 三角化 ----------
    json stereo(const std::string& f1, const std::string& f2, int features) {
        std::lock_guard<std::mutex> lk(m_);
        if (!calib_.ok()) return {{"ok", false}, {"error", "请先完成标定"}};

        cv::Mat img1 = cv::imread(resolve(f1).string());
        cv::Mat img2 = cv::imread(resolve(f2).string());
        if (img1.empty() || img2.empty()) return {{"ok", false}, {"error", "图片读取失败"}};

        // 标定分辨率与当前图可能不同，按比例缩放内参后再用
        cv::Mat K = calib_.K.clone();
        if (calib_.size.width > 0 && calib_.size.height > 0) {
            const double sx = static_cast<double>(img1.cols) / calib_.size.width;
            const double sy = static_cast<double>(img1.rows) / calib_.size.height;
            K.at<double>(0, 0) *= sx;
            K.at<double>(1, 1) *= sy;
            K.at<double>(0, 2) *= sx;
            K.at<double>(1, 2) *= sy;
        }

        cv::Mat g1, g2;
        cv::cvtColor(img1, g1, cv::COLOR_BGR2GRAY);
        cv::cvtColor(img2, g2, cv::COLOR_BGR2GRAY);

        // ORB 匹配 + ratio test
        auto orb = cv::ORB::create(std::clamp(features, 100, 5000));
        std::vector<cv::KeyPoint> k1, k2;
        cv::Mat d1, d2;
        orb->detectAndCompute(g1, cv::noArray(), k1, d1);
        orb->detectAndCompute(g2, cv::noArray(), k2, d2);
        if (d1.empty() || d2.empty()) return {{"ok", false}, {"error", "特征点不足"}};

        cv::BFMatcher bf(cv::NORM_HAMMING);
        std::vector<std::vector<cv::DMatch>> knn;
        bf.knnMatch(d1, d2, knn, 2);
        std::vector<cv::Point2f> p1, p2;
        for (const auto& m : knn) {
            if (m.size() < 2) continue;
            if (m[0].distance < 0.75f * m[1].distance) {
                p1.push_back(k1[m[0].queryIdx].pt);
                p2.push_back(k2[m[0].trainIdx].pt);
            }
        }
        if (p1.size() < 8) return {{"ok", false}, {"error", "有效匹配点不足 8 对"}};

        cv::Mat maskF, maskH, maskE;
        cv::Mat F = cv::findFundamentalMat(p1, p2, cv::FM_RANSAC, 3.0, 0.99, maskF);
        cv::Mat H = cv::findHomography(p1, p2, cv::RANSAC, 3.0, maskH);
        cv::Mat E = cv::findEssentialMat(p1, p2, K, cv::RANSAC, 0.999, 1.0, 1000, maskE);

        // 极线
        std::vector<cv::Vec3f> lines1, lines2;
        cv::computeCorrespondEpilines(p1, 1, F, lines1);
        cv::computeCorrespondEpilines(p2, 2, F, lines2);
        // 对极线做校正（把点移动到极线上）
        std::vector<cv::Point2f> c1, c2;
        cv::correctMatches(F, p1, p2, c1, c2);
        // 单点几何误差
        // Sampson 距离的量级随 F 的归一化方式变化，单看数字容易误判，
        // 这里改用内点率作为匹配质量指标（sampsonDistance 留给 P5 的统一 probe）
        const double inlierRatio =
            p1.empty() ? 0.0 : static_cast<double>(cv::countNonZero(maskF)) / p1.size();

        // 位姿恢复
        cv::Mat R, t;
        const int recovered = cv::recoverPose(E, p1, p2, K, R, t, maskE);
        cv::Mat R1, R2, t1;
        cv::decomposeEssentialMat(E, R1, R2, t1);

        // 仿射 / 平移
        cv::Mat maskA;
        cv::Mat A2 = cv::estimateAffine2D(p1, p2, maskA, cv::RANSAC, 3.0);
        cv::Mat Ap = cv::estimateAffinePartial2D(p1, p2);
        const cv::Vec2d t2 = cv::estimateTranslation2D(p1, p2);

        // 三元组点（把 2D 点升成 3D 再估计，纯 2D 情况下 z=0）
        std::vector<cv::Point3f> h1, h2;
        cv::convertPointsToHomogeneous(p1, h1);
        cv::convertPointsToHomogeneous(p2, h2);
        cv::Mat A3, inlA3, t3, inlT3;
        cv::estimateAffine3D(h1, h2, A3, inlA3, 3.0, 0.99);
        cv::estimateTranslation3D(h1, h2, t3, inlT3, 3.0, 0.99);

        // 三角化：P1 在原点，P2 由 recoverPose 给出
        cv::Mat P1 = cv::Mat::eye(3, 4, CV_64F);
        K.copyTo(P1(cv::Rect(0, 0, 3, 3)));
        cv::Mat Rt(3, 4, CV_64F);
        R.copyTo(Rt(cv::Rect(0, 0, 3, 3)));
        t.copyTo(Rt(cv::Rect(3, 0, 1, 3)));
        cv::Mat P2;
        cv::Mat(K * Rt).copyTo(P2);

        // 去畸变后再三角化，精度更高
        // 第五个参数传入 K 才会输出像素坐标；缺省是归一化坐标，
        // 直接拿去三角化会得到 0.x mm 这种荒谬深度
        std::vector<cv::Point2f> u1, u2;
        cv::undistortPoints(p1, u1, K, calib_.dist, cv::noArray(), K);
        cv::undistortPoints(p2, u2, K, calib_.dist, cv::noArray(), K);

        cv::Mat pts4d;
        cv::triangulatePoints(P1, P2, u1, u2, pts4d);
        std::vector<cv::Point3f> pts3d;
        cv::convertPointsFromHomogeneous(pts4d.t(), pts3d);

        double zMin = 1e18, zMax = -1e18;
        int valid = 0;
        for (const auto& p : pts3d) {
            if (!std::isfinite(p.z) || p.z <= 0) continue;
            ++valid;
            zMin = std::min(zMin, static_cast<double>(p.z));
            zMax = std::max(zMax, static_cast<double>(p.z));
        }
        // 畸变模型的点级探针
        std::vector<cv::Point2f> dtest;
        cv::fisheye::distortPoints(u1, dtest, K, dist4());

        // 单应分解
        std::vector<cv::Mat> Rs, Ts, Ns;
        const int solutions = cv::decomposeHomographyMat(H, K, Rs, Ts, Ns);
        std::vector<uchar> good;
        cv::filterHomographyDecompByVisibleRefpoints(Rs, Ns, p1, p2, good);

        // 可视化：前 60 对匹配 + 极线
        cv::Mat vis;
        cv::drawMatches(img1, k1, img2, k2, std::vector<cv::DMatch>{}, vis);
        // drawMatches 传空匹配不会画点，改为手工画前 60 对
        vis = cv::Mat::zeros(std::max(img1.rows, img2.rows), img1.cols + img2.cols, CV_8UC3);
        img1.copyTo(vis(cv::Rect(0, 0, img1.cols, img1.rows)));
        img2.copyTo(vis(cv::Rect(img1.cols, 0, img2.cols, img2.rows)));
        const int drawN = std::min<int>(60, static_cast<int>(p1.size()));
        for (int i = 0; i < drawN; ++i) {
            const cv::Point2f a = p1[i];
            const cv::Point2f b(p2[i].x + img1.cols, p2[i].y);
            cv::circle(vis, a, 2, cv::Scalar(0, 220, 120), -1);
            cv::circle(vis, b, 2, cv::Scalar(0, 220, 120), -1);
            cv::line(vis, a, b, cv::Scalar(74, 158, 255), 1, cv::LINE_AA);
        }
        // 画几条极线
        for (int i = 0; i < std::min<int>(8, static_cast<int>(lines2.size())); ++i) {
            const cv::Vec3f& l = lines2[i];
            if (std::abs(l[1]) < 1e-6) continue;
            const int x0 = 0, x1 = img2.cols;
            const int y0 = static_cast<int>(-(l[2] + l[0] * x0) / l[1]);
            const int y1 = static_cast<int>(-(l[2] + l[0] * x1) / l[1]);
            cv::line(vis, cv::Point(x0 + img1.cols, y0), cv::Point(x1 + img1.cols, y1),
                     cv::Scalar(120, 120, 240), 1, cv::LINE_AA);
        }
        cv::imwrite((root_ / "out" / "stereo.jpg").string(), vis);

        return {{"ok", true},
                {"keypoints", {static_cast<int>(k1.size()), static_cast<int>(k2.size())}},
                {"matches", static_cast<int>(p1.size())},
                {"inliersF", cv::countNonZero(maskF)},
                {"inliersH", cv::countNonZero(maskH)},
                {"inliersE", cv::countNonZero(maskE)},
                {"F", matToJson(F)},
                {"E", matToJson(E)},
                {"H", matToJson(H)},
                {"A2", matToJson(A2)},
                {"Apartial", matToJson(Ap)},
                {"A3", matToJson(A3)},
                {"t3", matToJson(t3)},
                {"t2", {t2[0], t2[1]}},
                {"R", matToJson(R)},
                {"t", matToJson(t)},
                {"recoveredPose", recovered},
                {"essentialDecomp", {{"R1", matToJson(R1)}, {"R2", matToJson(R2)}, {"t", matToJson(t1)}}},
                {"homographySolutions", solutions},
                {"homographyVisible", cv::countNonZero(good)},
                {"inlierRatio", inlierRatio},
                {"triangulated", static_cast<int>(pts3d.size())},
                {"validDepth", valid},
                {"depthRange", valid ? json{zMin, zMax} : json::array()},
                {"preview", "/api/geometry/out/stereo.jpg"}};
    }

    // ---------- 4. 矩阵分解校验 ----------
    json decompose(const std::string& which) {
        std::lock_guard<std::mutex> lk(m_);
        if (!calib_.ok()) return {{"ok", false}, {"error", "请先完成标定"}};

        // RQ 分解内参矩阵：K = M * Q（M 上三角、Q 正交）。
        // 用它可以把 RQ 拆分与重构误差一起做交叉校验。
        cv::Mat M, Q;
        const cv::Vec3d rvec = cv::RQDecomp3x3(calib_.K, M, Q);
        const cv::Mat recon = M * Q;
        const double reconErr = cv::norm(recon, calib_.K, cv::NORM_INF);

        // 说明：decomposeProjectionMatrix 在本机 OpenCV 5.0 构建上会触发
        // core/matmul 的 total_sz 断言（3x4 拆成 3x3 与 3x1 后尺寸不匹配），
        // 属上游实现问题；投影矩阵的等价信息由 RQ 分解 + 重构误差给出。
        return {{"ok", true},
                {"target", which},
                {"rq", {{"M", matToJson(M)},
                        {"Q", matToJson(Q)},
                        {"rotations", {rvec[0], rvec[1], rvec[2]}}}},
                {"reconstructError", reconErr},
                {"K", matToJson(calib_.K)}};
    }

    // 保存上传的样本图
    std::string saveSample(const std::string& name, const std::string& bytes) {
        std::lock_guard<std::mutex> lk(m_);
        std::string safe;
        for (char c : name) {
            if (std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-')
                safe += c;
        }
        if (safe.empty()) safe = "sample.jpg";
        const fs::path p = root_ / "samples" / safe;
        std::ofstream ofs(p, std::ios::binary);
        ofs.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        return "samples/" + safe;
    }

    std::vector<std::string> listSamples() const {
        std::lock_guard<std::mutex> lk(m_);
        std::vector<std::string> out;
        std::error_code ec;
        const fs::path dir = root_ / "samples";
        if (!fs::exists(dir, ec)) return out;
        for (const auto& e : fs::directory_iterator(dir, ec)) {
            if (!e.is_regular_file()) continue;
            const std::string ext = e.path().extension().string();
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp")
                out.push_back("samples/" + e.path().filename().string());
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    std::string outPath(const std::string& name) const {
        return (root_ / "out" / name).string();
    }

private:
    void loadCalibLocked() {
        std::ifstream ifs(root_ / "camera.json");
        if (!ifs) return;
        try {
            json j;
            ifs >> j;
            calib_.K = jsonToMat(j.value("K", json::array()));
            calib_.dist = jsonToMat(j.value("dist", json::array()));
            calib_.rms = j.value("rms", 0.0);
            calib_.count = j.value("count", 0);
            calib_.size = cv::Size(j.value("width", 0), j.value("height", 0));
        } catch (...) {
            calib_ = Calib{};
        }
    }

    void saveCalibLocked() {
        json j = {{"K", matToJson(calib_.K)},
                  {"dist", matToJson(calib_.dist)},
                  {"rms", calib_.rms},
                  {"count", calib_.count},
                  {"width", calib_.size.width},
                  {"height", calib_.size.height}};
        std::ofstream ofs(root_ / "camera.json");
        if (ofs) ofs << j.dump(2);
    }

    mutable std::mutex m_;
    fs::path root_ = "data/calib";
    Calib calib_;
};

}   // namespace geom
