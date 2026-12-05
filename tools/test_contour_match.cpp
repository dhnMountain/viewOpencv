// 轮廓匹配开发辅助测试：直接构造算子，读场景图/模板图，打印 stats 并输出标注图。
// 用法：test_contour_match <mark.png> <scene.png> <out.png>
#include "engine/ops_match.h"

#include <opencv2/core/ocl.hpp>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: test_contour_match <mark.png> <scene.png> <out.png>\n";
        return 1;
    }
    if (std::getenv("CM_FORCE_OCL"))
        cv::ocl::setUseOpenCL(true);
    const cv::Mat mark = cv::imread(argv[1], cv::IMREAD_COLOR);
    const cv::Mat scene = cv::imread(argv[2], cv::IMREAD_COLOR);
    if (mark.empty() || scene.empty()) {
        std::cerr << "failed to read input images\n";
        return 1;
    }

    AssetStore::instance().init("./build/test_contour_templates");
    std::string err, id;
    if (!AssetStore::instance().add("contour-mark", "test", mark, err, id)) {
        std::cerr << "asset add failed: " << err << "\n";
        return 1;
    }

    json params = {
        {"asset", id},
        {"angleMin", -45.0}, {"angleMax", 45.0}, {"angleStep", 1.0},
        {"scaleMin", 0.7}, {"scaleMax", 1.2}, {"scaleSteps", 6},
        {"minScore", 0.45}, {"maxCount", 5}, {"overlap", 80},
        {"contrast", 30}, {"speed", 4}, {"feature", 1},
        {"modelX", 50.0}, {"modelY", 50.0},
        {"subpixel", true}, {"draw", true}};
    // 调试时可传 JSON 覆盖任意参数，避免每次改代码重编译
    if (const char* extra = std::getenv("CM_TEST_PARAMS")) {
        try {
            const json j = json::parse(extra);
            for (auto it = j.begin(); it != j.end(); ++it) params[it.key()] = it.value();
        } catch (const std::exception& e) {
            std::cerr << "invalid CM_TEST_PARAMS: " << e.what() << "\n";
            return 1;
        }
    }
    ops::ContourMatchOp op;
    op.setParams(params);

    cv::Mat out;
    json stats;
    const auto t0 = std::chrono::steady_clock::now();
    op.apply(scene, out, stats);
    const auto ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();

    std::cout << "ms=" << ms << "\n" << stats.dump(2) << std::endl;
    if (!out.empty()) cv::imwrite(argv[3], out);
    return 0;
}
