#pragma once
// 系统信息 / 运行设置 / 诊断 / 性能基准
//
// 定位：这些 OpenCV 能力不是图像算子，而是「软件自身的开关与体检」。
// 它们没有画布语义，因此不做成节点，集中在这里由设置页与诊断页承载。
//
// 覆盖范围（docs/api-coverage-plan.md 通道 4）：
//   core/utility 22、core/ocl 6、core/base 7、core/bindings_utils 8
// 不含 CUDA：本项目的 OpenCV 构建不含 CUDA 模块，已从系统页移除相关代码与展示。

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <opencv2/core/base.hpp>
#include <opencv2/core/bindings_utils.hpp>
#include <opencv2/core/cvdef.h>
#include <opencv2/core/ocl.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace sysinfo {

namespace fs = std::filesystem;

// ---------------- 设置 ----------------

struct Settings {
    int threads = 0;             // 0 = 不限制（OpenCV 按 CPU 核数自动决定）
    bool opencl = false;         // 硬件加速，默认关（首次编译 kernel 有 1-2s 卡顿）
    bool ipp = true;             // Intel IPP 加速
    bool ippNotExact = true;     // 允许 IPP 用近似算法（更快）
    bool optimized = true;       // 启用 SIMD 优化路径
};

inline Settings& current() {
    static Settings s;
    return s;
}

inline json settingsToJson(const Settings& s) {
    return json{{"threads", s.threads},
                {"opencl", s.opencl},
                {"ipp", s.ipp},
                {"ippNotExact", s.ippNotExact},
                {"optimized", s.optimized}};
}

inline Settings settingsFromJson(const json& j) {
    Settings s;
    if (j.contains("threads") && j["threads"].is_number())
        s.threads = std::max(0, j["threads"].get<int>());
    if (j.contains("opencl") && j["opencl"].is_boolean()) s.opencl = j["opencl"].get<bool>();
    if (j.contains("ipp") && j["ipp"].is_boolean()) s.ipp = j["ipp"].get<bool>();
    if (j.contains("ippNotExact") && j["ippNotExact"].is_boolean())
        s.ippNotExact = j["ippNotExact"].get<bool>();
    if (j.contains("optimized") && j["optimized"].is_boolean())
        s.optimized = j["optimized"].get<bool>();
    return s;
}

// 把设置真正下发给 OpenCV 运行时
inline void applySettings(const Settings& s) {
    // 注意：OpenCV 的 setNumThreads(0) 是“关闭并行”，不是自动；
    // 0 在这里按 UI 语义解释为使用全部逻辑核。
    const int threads = s.threads > 0 ? s.threads : std::max(1, cv::getNumberOfCPUs());
    cv::setNumThreads(threads);
    cv::setUseOptimized(s.optimized);
    cv::ipp::setUseIPP(s.ipp);
    cv::ipp::setUseIPP_NotExact(s.ippNotExact);
    // 没有 OpenCL 设备的机器上强行开启会让首次调用变慢，所以先探测
    if (cv::ocl::haveOpenCL()) cv::ocl::setUseOpenCL(s.opencl);
    current() = s;
}

// OpenCV 的 setUseOpenCL 是线程局部（TLS）设置：HTTP 线程改了不会影响
// 实际跑管线的线程。每次处理帧前在“当前线程”重新下发一次 OpenCL 开关。
inline void applyOpenCLToCurrentThread() {
    const Settings& s = current();
    if (s.opencl) {
        if (cv::ocl::haveOpenCL()) cv::ocl::setUseOpenCL(true);
    } else {
        cv::ocl::setUseOpenCL(false);
    }
}

inline void saveSettings(const std::string& path, const Settings& s) {
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);
    std::ofstream ofs(fs::u8path(path));
    if (ofs) ofs << settingsToJson(s).dump(2);
}

inline void loadSettings(const std::string& path) {
    std::ifstream ifs(fs::u8path(path));
    if (!ifs) {
        applySettings(current());           // 没有配置文件时按默认值下发一次
        return;
    }
    try {
        json j;
        ifs >> j;
        applySettings(settingsFromJson(j));
    } catch (...) {
        applySettings(current());           // 配置损坏就退回默认，不让启动失败
    }
}

// ---------------- CPU 特性表 ----------------

struct CpuFeature {
    int id;
    const char* fallbackName;
};

// x86 与 ARM 的公开枚举值（cvdef.h 里是宏，没有 CV_CPU_LAST，只能列举）
inline const std::vector<CpuFeature>& cpuFeatureTable() {
    static const std::vector<CpuFeature> t = {
        {CV_CPU_MMX, "MMX"},
        {CV_CPU_SSE, "SSE"},
        {CV_CPU_SSE2, "SSE2"},
        {CV_CPU_SSE3, "SSE3"},
        {CV_CPU_SSSE3, "SSSE3"},
        {CV_CPU_SSE4_1, "SSE4.1"},
        {CV_CPU_SSE4_2, "SSE4.2"},
        {CV_CPU_POPCNT, "POPCNT"},
        {CV_CPU_FP16, "FP16"},
        {CV_CPU_AVX, "AVX"},
        {CV_CPU_AVX2, "AVX2"},
        {CV_CPU_FMA3, "FMA3"},
        {CV_CPU_AVX_512F, "AVX512F"},
        {CV_CPU_AVX_512BW, "AVX512BW"},
        {CV_CPU_AVX_512CD, "AVX512CD"},
        {CV_CPU_AVX_512DQ, "AVX512DQ"},
        {CV_CPU_AVX_512ER, "AVX512ER"},
        {CV_CPU_AVX_512IFMA, "AVX512IFMA"},
        {CV_CPU_AVX_512PF, "AVX512PF"},
        {CV_CPU_AVX_512VBMI, "AVX512VBMI"},
        {CV_CPU_AVX_512VL, "AVX512VL"},
        {CV_CPU_AVX_512VBMI2, "AVX512VBMI2"},
        {CV_CPU_AVX_512VNNI, "AVX512VNNI"},
        {CV_CPU_AVX_512BITALG, "AVX512BITALG"},
        {CV_CPU_AVX_512VPOPCNTDQ, "AVX512VPOPCNTDQ"},
        {CV_CPU_AVX_5124VNNIW, "AVX5124VNNIW"},
        {CV_CPU_AVX_5124FMAPS, "AVX5124FMAPS"},
        {CV_CPU_AVX_VNNI, "AVX-VNNI"},
        {CV_CPU_NEON, "NEON"},
        {CV_CPU_NEON_DOTPROD, "NEON-DOTPROD"},
        {CV_CPU_NEON_FP16, "NEON-FP16"},
        {CV_CPU_NEON_BF16, "NEON-BF16"},
        {CV_CPU_SVE, "SVE"},
        {CV_CPU_MSA, "MSA"},
    };
    return t;
}

inline std::string hintName(cv::AlgorithmHint h) {
    switch (h) {
        case cv::ALGO_HINT_ACCURATE: return "ACCURATE";
        case cv::ALGO_HINT_APPROX:   return "APPROX";
        default:                     return "DEFAULT";
    }
}

// ---------------- 静态信息 ----------------

inline json openclInfo() {
    json j;
    bool have = cv::ocl::haveOpenCL();
    j["have"] = have;
    j["use"] = cv::ocl::useOpenCL();
    j["amdBlas"] = cv::ocl::haveAmdBlas();
    j["amdFft"] = cv::ocl::haveAmdFft();

    json devices = json::array();
    if (have) {
        try {
            if (cv::ocl::useOpenCL()) cv::ocl::finish();   // 排空命令队列后再枚举设备
            cv::ocl::Context ctx = cv::ocl::Context::getDefault();
            if (!ctx.empty()) {
                for (size_t i = 0; i < ctx.ndevices(); ++i) {
                    cv::ocl::Device d = ctx.device(i);
                    devices.push_back({{"name", d.name()},
                                       {"vendor", d.vendorName()},
                                       {"version", d.version()},
                                       {"driver", d.driverVersion()},
                                       {"available", d.available()},
                                       {"type", (d.type() & cv::ocl::Device::TYPE_CPU) ? "CPU"
                                              : (d.type() & cv::ocl::Device::TYPE_GPU) ? "GPU"
                                                                                       : "其他"}});
                }
            }
        } catch (const cv::Exception& e) {
            j["error"] = e.what();
        }
    }
    j["devices"] = devices;
    return j;
}

inline json systemInfo(const std::string& dataRoot) {
    json j;

    j["build"] = cv::getBuildInformation();

    j["version"] = {{"string", cv::getVersionString()},
                    {"major", cv::getVersionMajor()},
                    {"minor", cv::getVersionMinor()},
                    {"revision", cv::getVersionRevision()},
                    {"header", CV_VERSION}};

    j["cpu"] = {{"count", cv::getNumberOfCPUs()},
                {"featuresLine", cv::getCPUFeaturesLine()},
                {"tickFrequency", cv::getTickFrequency()},
                {"cpuTickCount", static_cast<double>(cv::getCPUTickCount())},
                {"currentThread", cv::getThreadNum()}};
    // 当前运行线程数（0 表示不受限）
    j["cpu"]["threads"] = cv::getNumThreads();

    json feats = json::array();
    for (const auto& f : cpuFeatureTable()) {
        const std::string name = cv::getHardwareFeatureName(f.id);
        bool on = cv::checkHardwareSupport(f.id);
        feats.push_back({{"id", f.id},
                         {"name", name.empty() ? f.fallbackName : name},
                         {"supported", on}});
    }
    j["cpu"]["features"] = feats;

    j["ipp"] = {{"version", cv::ipp::getIppVersion()},
                {"use", cv::ipp::useIPP()},
                {"useNotExact", cv::ipp::useIPP_NotExact()}};

    j["optimized"] = cv::useOptimized();
    j["algorithmHint"] = hintName(cv::getDefaultAlgorithmHint());
    j["opencl"] = openclInfo();

    // getCacheDirectoryForDownloads 位于 utils::nested::fs（bindings_utils.hpp 的折叠命名空间）
    j["paths"] = {{"dataRoot", dataRoot},
                  {"cacheDirectory", cv::utils::fs::getCacheDirectoryForDownloads()}};

    j["settings"] = settingsToJson(current());
    return j;
}

// ---------------- 诊断导出 ----------------
//
// bindings_utils 的 dump* 系列平时没人用，但它们能把任意 InputArray
// 打印成可读文本——排查「某节点输出到底是什么」时非常有用。
// 这里做一份样例快照，配合 /api/system/diagnostics 下载成 JSON。

// 单项失败不影响整份诊断：把异常收进结果里，便于判断是环境问题还是用法问题
template <typename F>
inline json safeCall(F&& f) {
    try {
        return json{{"ok", true}, {"value", f()}};
    } catch (const cv::Exception& e) {
        return json{{"ok", false}, {"error", e.what()}};
    } catch (const std::exception& e) {
        return json{{"ok", false}, {"error", e.what()}};
    }
}

inline json dumpSnapshot() {
    json j;

    cv::Mat m = (cv::Mat_<float>(2, 3) << 1.f, 2.f, 3.f, 4.f, 5.f, 6.f);
    std::vector<cv::Mat> arr{m, m.mul(2.0f)};
    std::vector<int> vi{1, 2, 3};
    std::vector<double> vd{1.5, 2.5};
    std::vector<cv::Rect> vr{cv::Rect(0, 0, 10, 10), cv::Rect(5, 5, 20, 20)};
    cv::Mat out = m.clone();

    j["dumpInputArray"] = safeCall([&] { return cv::utils::dumpInputArray(m); });
    j["dumpInputArrayOfArrays"] = safeCall([&] { return cv::utils::dumpInputArrayOfArrays(arr); });
    j["dumpInputOutputArray"] = safeCall([&] { return cv::utils::dumpInputOutputArray(out); });
    j["dumpInputOutputArrayOfArrays"] =
        safeCall([&] { return cv::utils::dumpInputOutputArrayOfArrays(arr); });
    j["dumpVectorOfInt"] = safeCall([&] { return cv::utils::dumpVectorOfInt(vi); });
    j["dumpVectorOfDouble"] = safeCall([&] { return cv::utils::dumpVectorOfDouble(vd); });
    j["dumpVectorOfRect"] = safeCall([&] { return cv::utils::dumpVectorOfRect(vr); });
    return j;
}

// 数学/工具类函数的最小可运行探针。
// 它们做不成图像节点（参数不是像素），但「能不能用、多快」对排查环境有价值。
inline json mathProbe() {
    json j;
    try {
    // core/base：立方根、快速反正切
    {
        auto t0 = std::chrono::high_resolution_clock::now();
        volatile float a = cv::cubeRoot(27.0f);
        volatile float b = cv::fastAtan2(1.0f, 1.0f);
        auto t1 = std::chrono::high_resolution_clock::now();
        j["cubeRoot"] = {{"ok", true}, {"value", static_cast<double>(a)},
                         {"ms", std::chrono::duration<double, std::milli>(t1 - t0).count()}};
        j["fastAtan2"] = {{"ok", true}, {"value", static_cast<double>(b)}};
    }

    // core/types：两个轴对齐矩形的交集面积（旋转框请用 rot_rect_intersect 节点）
    {
        cv::Rect2d r1(10, 10, 40, 30), r2(30, 25, 35, 35);
        double area = cv::rectangleIntersectionArea(r1, r2);
        j["rectangleIntersectionArea"] = {{"ok", true}, {"value", area}};
    }

    // core/optim：线性规划（约束 + 目标均为矩阵，没有画布语义）
    // 单独兜底：它内部走 gemm，某些形状组合会抛断言，不能拖垮整份 probe
    try {
        // 统一用 CV_64F：solveLP 内部走 gemm，混合精度会触发 type == B.type() 断言
        cv::Mat func = (cv::Mat_<double>(2, 1) << 1.0, 1.0);          // 目标系数 n×1
        cv::Mat constr = (cv::Mat_<double>(2, 3) << 1.0, 1.0, 10.0,   // 每行一个约束，末列是 b
                                                    1.0, -1.0, 2.0);
        cv::Mat z;
        int rc = cv::solveLP(func, constr, z);
        j["solveLP"] = {{"ok", rc >= 0}, {"status", rc},
                        {"vars", z.empty() ? 0 : z.total()}};
    } catch (const cv::Exception& e) {
        j["solveLP"] = {{"ok", false}, {"error", e.what()}};
    }
    } catch (const cv::Exception& e) {
        j["error"] = e.what();
    }

    return j;
}

// 数据文件查找：OpenCV 自带样本数据（haarcascades 等）的搜索路径
inline json fileProbe(const std::string& dataRoot) {
    json j;
    cv::samples::addSamplesDataSearchPath(dataRoot);
    cv::samples::addSamplesDataSearchSubDirectory("samples");
    j["searchPath"] = dataRoot;
    j["findFile_haarcascades"] = cv::samples::findFile("haarcascades", false, true);
    j["findFileOrKeep_missing"] = cv::samples::findFileOrKeep("__not_exist__.xml", true);
    return j;
}

inline json diagnostics(const std::string& dataRoot) {
    json j;
    j["generatedAt"] = std::chrono::duration_cast<std::chrono::seconds>(
                           std::chrono::system_clock::now().time_since_epoch())
                           .count();
    j["system"] = systemInfo(dataRoot);
    j["dump"] = dumpSnapshot();
    j["probe"] = mathProbe();
    j["files"] = fileProbe(dataRoot);
    j["ticks"] = {{"now", static_cast<double>(cv::getTickCount())},
                  {"frequency", cv::getTickFrequency()}};
    return j;
}

// ---------------- 性能基准 ----------------
//
// 「限线程后大图处理耗时变化可测」是 P1 的验收标准，
// 所以基准必须真跑，不能只显示配置项。

inline json benchmark(int iterations = 5) {
    iterations = std::clamp(iterations, 1, 30);

    cv::Mat src(1024, 1280, CV_8UC1);
    cv::randu(src, cv::Scalar(0), cv::Scalar(255));

    json rows = json::array();
    const std::vector<int> opts = {1, 2, 4, 8, 0};   // 0 = 自动
    for (int t : opts) {
        if (t > cv::getNumberOfCPUs() && t != 0) continue;
        cv::setNumThreads(t);
        cv::Mat dst;
        cv::GaussianBlur(src, dst, cv::Size(21, 21), 0);   // 预热，排除首次分配

        int64 t0 = cv::getTickCount();
        for (int i = 0; i < iterations; ++i) {
            cv::GaussianBlur(src, dst, cv::Size(21, 21), 0);
        }
        int64 t1 = cv::getTickCount();
        double ms = (t1 - t0) * 1000.0 / cv::getTickFrequency() / iterations;

        // 用 chrono 交叉验证一次，顺便覆盖 tick 之外的时间源
        auto c0 = std::chrono::high_resolution_clock::now();
        cv::GaussianBlur(src, dst, cv::Size(21, 21), 0);
        auto c1 = std::chrono::high_resolution_clock::now();
        double msChrono = std::chrono::duration<double, std::milli>(c1 - c0).count();

        rows.push_back({{"threads", t},
                        {"label", t == 0 ? "自动" : std::to_string(t)},
                        {"ms", ms},
                        {"msChrono", msChrono}});
    }

    cv::setNumThreads(current().threads);   // 恢复用户设置
    return {{"op", "GaussianBlur 21x21"},
            {"size", "1280x1024"},
            {"iterations", iterations},
            {"cpuCount", cv::getNumberOfCPUs()},
            {"rows", rows}};
}

}   // namespace sysinfo
