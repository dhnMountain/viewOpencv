#include "engine/ops.h"
#include "engine/dataset_store.h"
#include "engine/demo_gen.h"
#include "http_server.h"
#include "plane_calib.h"
#include "session.h"
#include "system.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>

#ifdef _WIN32
#include <windows.h>
#endif

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif

    unsigned short port = 8848;
    std::string webRoot;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) {
            port = static_cast<unsigned short>(std::atoi(argv[++i]));
        } else if (a == "--web" && i + 1 < argc) {
            webRoot = argv[++i];
        }
    }

    ops::registerAll();

    if (webRoot.empty()) {
        for (const char* c : {"web", "../web", "../../web", "../../../web"}) {
            if (std::filesystem::exists(std::filesystem::path(c) / "index.html")) {
                webRoot = c;
                break;
            }
        }
    }
    if (webRoot.empty()) webRoot = "web";

    std::filesystem::path dataRoot = std::filesystem::path(webRoot).parent_path() / "data";
    AssetStore::instance().init((dataRoot / "templates").string());
    ops::ContourModelStore::instance().init((dataRoot / "models" / "contour").string());
    ops::YoloModelStore::instance().init((dataRoot / "models" / "yolo").string());
    ops::DatasetStore::instance().init((dataRoot / "datasets").string());
    demo::DemoGen::instance().init(dataRoot.string());
    // 首次启动 / 缺失时后台自动补齐五类示例数据集（不阻塞启动；幂等）
    {
        std::string demoErr;
        if (!demo::DemoGen::instance().startEnsure({}, false, demoErr) && !demoErr.empty())
            std::cout << "[demo] " << demoErr << std::endl;
    }
    CalibrationStore::instance().init((dataRoot / "calib").string());
    plane_calib::PlaneCalibStore::instance().init(
        (dataRoot / "calib" / "plane").string());

    // 运行设置（线程数 / OpenCL / IPP / SIMD）在启动时下发一次，
    // 保证「重启后仍生效」——否则设置页只是个摆设。
    sysinfo::loadSettings((dataRoot / "settings.json").string());

    Session session;
    WsHub hub;
    Server server(session, hub, webRoot, dataRoot.string());

    std::cout << "Vision Node backend | OpenCV " << CV_VERSION << "\n";
    std::cout << "web : " << webRoot << "\n";
    std::cout << "data: " << dataRoot.string() << "\n";

    try {
        server.run(port);
    } catch (const std::exception& e) {
        // 典型场景：上一个实例未退净导致端口占用——Electron 场景下后端静默
        // 消失很难排查，这里输出明确原因并以非零码退出
        std::cerr << "[vision-node] 启动失败: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
