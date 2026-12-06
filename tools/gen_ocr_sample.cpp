// 生成固定字库 OCR 示例：黑字白底 "A1B2C3"
// 与 OcrOp 内置模板使用同一 Hershey 字体，便于示例稳定识别。
#include <opencv2/opencv.hpp>
#include <iostream>

int main(int argc, char** argv) {
    const std::string out = argc > 1 ? argv[1] : "frontend/public/samples/ex-ocr-scene.png";
    cv::Mat img(400, 640, CV_8UC3, cv::Scalar(255, 255, 255));
    cv::putText(img, "A1B2C3", cv::Point(150, 230), cv::FONT_HERSHEY_SIMPLEX,
                2.0, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
    if (!cv::imwrite(out, img)) {
        std::cerr << "write failed: " << out << "\n";
        return 1;
    }
    std::cout << "saved " << out << "\n";
    return 0;
}
