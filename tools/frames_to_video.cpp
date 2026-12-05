// 把图片序列合成为视频。
// 用法：frames_to_video <frames_dir> <out.mp4> [fps]
// 优先 mp4v/avc1，失败时回退到同名 AVI + MJPG。
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::string lowerExt(const fs::path& p) {
    std::string e = p.extension().string();
    for (char& c : e) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return e;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: frames_to_video <frames_dir> <out.mp4> [fps]\n");
        return 2;
    }
    const fs::path dir = fs::u8path(argv[1]);
    std::string out = argv[2];
    const double fps = argc > 3 ? std::atof(argv[3]) : 10.0;
    if (!(fps > 0.0)) {
        std::fprintf(stderr, "invalid fps\n");
        return 2;
    }

    std::vector<fs::path> files;
    std::error_code ec;
    if (!fs::exists(dir, ec)) {
        std::fprintf(stderr, "frames dir not found: %s\n", dir.u8string().c_str());
        return 1;
    }
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (!e.is_regular_file()) continue;
        const std::string ext = lowerExt(e.path());
        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp") {
            files.push_back(e.path());
        }
    }
    std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
        return a.filename().u8string() < b.filename().u8string();
    });
    if (files.empty()) {
        std::fprintf(stderr, "no frames found in: %s\n", dir.u8string().c_str());
        return 1;
    }

    const cv::Mat first = cv::imread(files.front().u8string(), cv::IMREAD_COLOR);
    if (first.empty()) {
        std::fprintf(stderr, "cannot read first frame: %s\n", files.front().u8string().c_str());
        return 1;
    }
    const cv::Size size(first.cols, first.rows);

    cv::VideoWriter writer;
    bool opened = writer.open(out, cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                              fps, size);
    if (!opened) {
        opened = writer.open(out, cv::VideoWriter::fourcc('a', 'v', 'c', '1'),
                             fps, size);
    }
    if (!opened) {
        if (out.size() >= 4 && out.substr(out.size() - 4) == ".mp4") {
            out.replace(out.size() - 4, 4, ".avi");
        }
        opened = writer.open(out, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'),
                             fps, size);
    }
    if (!opened) {
        std::fprintf(stderr, "cannot open video writer\n");
        return 1;
    }

    int written = 0;
    for (const auto& f : files) {
        cv::Mat frame = cv::imread(f.u8string(), cv::IMREAD_COLOR);
        if (frame.empty()) {
            std::fprintf(stderr, "skip unreadable frame: %s\n", f.u8string().c_str());
            continue;
        }
        if (frame.size() != size) {
            cv::resize(frame, frame, size, 0, 0, cv::INTER_AREA);
        }
        writer.write(frame);
        ++written;
    }
    writer.release();
    std::printf("video: %s  fps=%g  frames=%d  size=%dx%d\n",
                out.c_str(), fps, written, size.width, size.height);
    return written > 0 ? 0 : 1;
}
