// 测量算子开发辅助测试：直接构造算子，读取图片和 JSON 参数，打印 stats 并输出标注图。
// 用法：test_measure <image> <op> [params.json] [out.png]
//   op 支持 width_measure / spacing_measure / color_sequence /
//          parallel_line_measure / caliper_array 等单图算子。
// 需要 ctx 结果总线的算子（line_line_measure / line_circle_measure 等）
// 请用 test_pipeline 或后端 API 构造完整 DAG。
#include "engine/ops_locate.h"
#include "engine/ops_measure.h"
#include "engine/ops_recognition.h"
#include "engine/ops_vision.h"

#include <opencv2/imgcodecs.hpp>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: test_measure <image> <op> [params.json] [out.png]\n";
        return 1;
    }
    ops::registerVisionOps(Registry::instance());
    ops::registerMeasureOps(Registry::instance());
    ops::registerRecognitionOps(Registry::instance());
    ops::registerLocateOps(Registry::instance());

    cv::Mat in = cv::imread(argv[1], cv::IMREAD_COLOR);
    if (in.empty()) {
        std::cerr << "failed to read image: " << argv[1] << "\n";
        return 1;
    }

    json params = json::object();
    if (argc >= 4) {
        std::ifstream ifs(argv[3]);
        if (ifs) {
            try {
                ifs >> params;
            } catch (const std::exception& e) {
                std::cerr << "invalid params json: " << e.what() << "\n";
                return 1;
            }
        } else {
            // 允许直接把 JSON 字符串放在第三个参数，便于命令行快速试验
            try {
                params = json::parse(argv[3]);
            } catch (const std::exception& e) {
                std::cerr << "invalid params json: " << e.what() << "\n";
                return 1;
            }
        }
    }

    auto node = Registry::instance().create(argv[2]);
    if (!node) {
        std::cerr << "unknown op: " << argv[2] << "\n";
        return 1;
    }
    node->setParams(params);

    cv::Mat out;
    json stats;
    node->apply(in, out, stats);
    std::cout << stats.dump(2) << std::endl;

    if (argc >= 5 && !out.empty()) {
        if (!cv::imwrite(argv[4], out)) {
            std::cerr << "failed to write output: " << argv[4] << "\n";
            return 1;
        }
    }
    return stats.value("ok", true) ? 0 : 2;
}
