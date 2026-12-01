// 生成测试视频：tools\make_test_video.exe data\samples\test.avi
#include <opencv2/opencv.hpp>
#include <string>

int main(int argc, char** argv) {
    std::string out = argc > 1 ? argv[1] : "data/samples/test.avi";
    cv::VideoWriter w(out, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 25,
                      cv::Size(640, 360));
    if (!w.isOpened()) {
        std::printf("cannot open writer: %s\n", out.c_str());
        return 1;
    }
    for (int i = 0; i < 250; ++i) {
        cv::Mat f(360, 640, CV_8UC3, cv::Scalar(28, 30, 36));
        int x = 40 + (i * 3) % 480;
        cv::rectangle(f, cv::Rect(x, 110, 90, 90), cv::Scalar(60, 200, 255), -1);
        cv::circle(f, cv::Point(520, 90), 34, cv::Scalar(255, 130, 70), -1);
        cv::putText(f, "frame " + std::to_string(i), cv::Point(20, 340),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(235, 235, 235), 2);
        w.write(f);
    }
    std::printf("written: %s\n", out.c_str());
    return 0;
}
