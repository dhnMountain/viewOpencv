#include "http_server.h"

#include "angle_motion.h"
#include "bisector_motion.h"
#include "circle_angle_motion.h"
#include "contour_motion.h"
#include "feature_motion.h"
#include "engine/ops.h"
#include "engine/dataset_store.h"
#include "engine/demo_gen.h"
#include "plane_calib.h"
#include "probe.h"
#include "system.h"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <mutex>
#include <sstream>
#include <thread>

namespace fs = std::filesystem;

// ---------------- 工具 ----------------
static std::string mimeOf(const std::string& path) {
    auto pos = path.rfind('.');
    std::string ext = (pos == std::string::npos) ? "" : path.substr(pos);
    for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (ext == ".html" || ext == ".htm") return "text/html; charset=utf-8";
    if (ext == ".js" || ext == ".mjs") return "application/javascript; charset=utf-8";
    if (ext == ".css") return "text/css; charset=utf-8";
    if (ext == ".json") return "application/json; charset=utf-8";
    if (ext == ".png") return "image/png";
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".svg") return "image/svg+xml";
    if (ext == ".ico") return "image/x-icon";
    return "application/octet-stream";
}

// percent-decode：前端 fetch 会把 query 里的中文等编码成 %XX，这里还原
static std::string urlDecode(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() &&
            std::isxdigit(static_cast<unsigned char>(s[i + 1])) &&
            std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                return c - 'A' + 10;
            };
            out += static_cast<char>(hex(s[i + 1]) * 16 + hex(s[i + 2]));
            i += 2;
        } else if (s[i] == '+') {
            out += ' ';
        } else {
            out += s[i];
        }
    }
    return out;
}

static std::string queryValue(const std::string& query, const std::string& key) {
    // 按 & 精确分段匹配，避免 "name=" 匹配到 "username=" 之类的前缀误命中
    const std::string want = key + "=";
    size_t start = 0;
    while (start <= query.size()) {
        size_t amp = query.find('&', start);
        std::string seg = query.substr(start, amp == std::string::npos ? std::string::npos : amp - start);
        if (seg.rfind(want, 0) == 0) return urlDecode(seg.substr(want.size()));
        if (amp == std::string::npos) break;
        start = amp + 1;
    }
    return {};
}

static std::string sanitizeName(std::string name) {
    auto slash = name.find_last_of("/\\");
    if (slash != std::string::npos) name = name.substr(slash + 1);
    while (name.find("..") != std::string::npos) {
        name.replace(name.find(".."), 2, "_");
    }
    for (auto& c : name) {
        if (c == ':' || c == '*' || c == '?' || c == '"' || c == '<' || c == '>' || c == '|')
            c = '_';
    }
    if (name.empty()) name = "upload.bin";
    return name;
}

static bool isVideoExt(const std::string& path) {
    std::string ext = fs::u8path(path).extension().string();
    for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext == ".mp4" || ext == ".avi" || ext == ".mkv" || ext == ".mov" ||
           ext == ".wmv" || ext == ".flv" || ext == ".webm" || ext == ".m4v" ||
           ext == ".ts" || ext == ".mpg" || ext == ".mpeg";
}

static bool isImageExt(const std::string& path) {
    std::string ext = fs::u8path(path).extension().string();
    for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" ||
           ext == ".tif" || ext == ".tiff" || ext == ".webp";
}

static bool hasNonAscii(const std::string& s) {
    for (unsigned char c : s)
        if (c >= 0x80) return true;
    return false;
}

static cv::Mat decodeImage(const std::string& bytes) {
    if (bytes.empty()) return {};
    std::vector<uchar> buf(bytes.begin(), bytes.end());
    cv::Mat m = cv::imdecode(buf, cv::IMREAD_UNCHANGED);
    if (m.empty()) return {};
    if (m.channels() == 4) cv::cvtColor(m, m, cv::COLOR_BGRA2BGR);
    // 16-bit / 浮点深度图统一归一化到 8U：下游绝大多数算子（adaptiveThreshold
    // 等）只接受 8U，否则每帧抛异常整条管线失败
    const int depth = CV_MAT_DEPTH(m.type());
    if (depth == CV_16U || depth == CV_32F || depth == CV_64F || depth == CV_16S) {
        cv::Mat u8;
        double alpha = (depth == CV_16U) ? 1.0 / 256.0 : 255.0;
        double beta = 0.0;
        if (depth == CV_32F || depth == CV_64F) {
            double mn = 0, mx = 0;
            cv::minMaxLoc(m.reshape(1), &mn, &mx);
            alpha = (mx > mn) ? 255.0 / (mx - mn) : 1.0;
            beta = -mn * alpha;
        }
        m.convertTo(u8, CV_8U, alpha, beta);
        m = u8;
    }
    return m;
}

static http::response<http::string_body> makeJson(const json& j, unsigned status = 200) {
    http::response<http::string_body> res{static_cast<http::status>(status), 11};
    res.set(http::field::content_type, "application/json; charset=utf-8");
    // 不带 CORS 头：前端与后端同源部署（Vite dev 走服务端代理），
    // 任何外部网页都无法跨域读取本服务的响应
    res.body() = j.dump();
    res.keep_alive(false);
    return res;
}

// ---------------- WsHub ----------------
void WsHub::add(std::shared_ptr<WsClient> c) {
    std::lock_guard<std::mutex> lk(m_);
    clients_.push_back(std::move(c));
}

void WsHub::remove(std::shared_ptr<WsClient> c) {
    std::lock_guard<std::mutex> lk(m_);
    clients_.erase(std::remove(clients_.begin(), clients_.end(), c), clients_.end());
}

std::size_t WsHub::count() {
    std::lock_guard<std::mutex> lk(m_);
    return clients_.size();
}

void WsHub::broadcastBinary(const std::string& payload) {
    std::vector<std::shared_ptr<WsClient>> snapshot;
    {
        std::lock_guard<std::mutex> lk(m_);
        snapshot = clients_;
    }
    for (auto& c : snapshot) {
        std::lock_guard<std::mutex> lk(c->m);
        if (!c->alive || !c->ws) continue;
        beast::error_code ec;
        c->ws->binary(true);
        c->ws->write(net::buffer(payload), ec);
        if (ec) c->alive = false;
    }
}

void WsHub::broadcastText(const std::string& text) {
    std::vector<std::shared_ptr<WsClient>> snapshot;
    {
        std::lock_guard<std::mutex> lk(m_);
        snapshot = clients_;
    }
    for (auto& c : snapshot) {
        std::lock_guard<std::mutex> lk(c->m);
        if (!c->alive || !c->ws) continue;
        beast::error_code ec;
        c->ws->text(true);
        c->ws->write(net::buffer(text), ec);
        if (ec) c->alive = false;
    }
}

// ---------------- Server ----------------
Server::Server(Session& session, WsHub& hub, std::string webRoot, std::string dataRoot)
    : session_(session), hub_(hub), webRoot_(std::move(webRoot)), dataRoot_(std::move(dataRoot)) {
    geom_.setRoot((fs::path(dataRoot_) / "calib").string());
}

void Server::run(unsigned short port) {
    net::io_context ioc{1};
    // 只绑回环地址：/api/source/open、/api/export 可按本机路径读写文件，
    // 绑 0.0.0.0 会把整个 API 暴露给局域网（日志文案保持 127.0.0.1 一致）
    // reuse_addr=false：Windows 的 SO_REUSEADDR 允许第二个进程抢绑同一端口
    // （与 Linux 语义不同），不关掉的话端口占用检测形同虚设
    tcp::acceptor acceptor{ioc, tcp::endpoint{net::ip::address_v4::loopback(), port}, /*reuse_addr=*/false};
    std::cout << "[vision-node] listening on http://127.0.0.1:" << port
              << "  webRoot=" << webRoot_ << std::endl;

    // 视频泵：按视频 fps 把最新帧编码推送
    std::thread([this] {
        using clock = std::chrono::steady_clock;
        auto last = clock::now();
        while (true) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            if (!session_.isVideo() || !session_.videoPlaying()) continue;
            double fps = session_.videoFps();
            if (fps <= 0.5) fps = 25.0;
            auto interval = std::chrono::milliseconds(
                static_cast<long long>(std::max(10.0, 1000.0 / fps)));
            if (clock::now() - last < interval) continue;
            last = clock::now();
            pushFrame();
        }
    }).detach();

    for (;;) {
        tcp::socket sock{ioc};
        beast::error_code ec;
        acceptor.accept(sock, ec);
        if (ec) continue;
        std::thread([this, s = std::move(sock)]() mutable {
            try {
                handleConn(std::move(s));
            } catch (const std::exception& e) {
                std::cerr << "[ws/http] " << e.what() << std::endl;
            } catch (...) {
                std::cerr << "[ws/http] unknown error" << std::endl;
            }
        }).detach();
    }
}

void Server::pushFrame() {
    // 串行化「取帧-编码-广播」：帧 JPEG 与 stats JSON 成对下发，
    // 防止泵线程与连接建立线程并发 pushFrame 时两路交错错位
    std::lock_guard<std::mutex> lk(pushMtx_);
    std::string jpeg;
    json stats;
    std::string err;
    if (!session_.encodeFrame(jpeg, stats, err)) return;

    FrameHeader h{};
    h.magic = 0x444F4E56;   // 小端 "VNOD"
    h.frameId = stats.value("frameId", 0);
    h.width = static_cast<uint16_t>(stats.value("width", 0));
    h.height = static_cast<uint16_t>(stats.value("height", 0));
    h.format = 1;
    h.length = static_cast<uint32_t>(jpeg.size());

    std::string packet(sizeof(FrameHeader), '\0');
    std::memcpy(&packet[0], &h, sizeof(FrameHeader));
    packet += jpeg;

    hub_.broadcastBinary(packet);
    hub_.broadcastText(stats.dump());
}

void Server::handleConn(tcp::socket sock) {
    beast::error_code ec;
    beast::flat_buffer buffer;

    http::request_parser<http::string_body> parser;
    parser.body_limit(256ull * 1024 * 1024);   // 大视频帧/图片上传
    http::read(sock, buffer, parser, ec);
    if (ec) return;
    auto req = parser.release();

    std::string target(req.target());
    bool isWs = target == "/ws" || target.rfind("/ws?", 0) == 0;

    if (isWs && websocket::is_upgrade(req)) {
        // Origin 校验：浏览器端 WebSocket 不受 CORS 限制，必须按 Origin 白名单拦截
        // 非本机前端；空 Origin（curl 等工具）绑定回环后仅本机可达，放行
        const std::string origin{req[http::field::origin]};
        if (!origin.empty() && origin.find("127.0.0.1:") == std::string::npos &&
            origin.find("localhost:") == std::string::npos) {
            http::response<http::string_body> res{http::status::forbidden, 11};
            res.set(http::field::content_type, "application/json; charset=utf-8");
            res.body() = json({{"ok", false}, {"error", "Origin 不被允许"}}).dump();
            res.keep_alive(false);
            http::write(sock, res, ec);
            return;
        }

        websocket::stream<tcp::socket> ws(std::move(sock));
        ws.accept(req, ec);
        if (ec) return;

        auto client = std::make_shared<WsClient>();
        client->ws = &ws;
        hub_.add(client);
        // RAII 清理：accept 后任何路径（含异常）离开作用域都会把 client 从 hub
        // 摘除并置空 ws 指针，避免广播线程解引用已析构的栈对象
        struct WsCleanup {
            WsHub& hub;
            std::shared_ptr<WsClient> c;
            ~WsCleanup() {
                std::lock_guard<std::mutex> lk(c->m);
                c->alive = false;
                c->ws = nullptr;
                hub.remove(c);
            }
        } cleanup{hub_, client};

        // 广播 write 是同步阻塞调用：前端标签页隐藏 / TCP 半开时无超时会冻结
        // 整个推帧泵。SO_SNDTIMEO 对阻塞 send 生效，超时后 write 报错 → alive=false
        const DWORD sndTimeoutMs = 3000;
        ::setsockopt(ws.next_layer().native_handle(), SOL_SOCKET, SO_SNDTIMEO,
                     reinterpret_cast<const char*>(&sndTimeoutMs), sizeof(sndTimeoutMs));

        try {
            pushFrame();   // 连上先推一帧
            while (true) {
                beast::flat_buffer b;
                ws.read(b, ec);
                if (ec) break;
            }
        } catch (const std::exception&) {
            // 读循环/编码异常：离开作用域由 cleanup 统一摘除
        }
        return;
    }

    auto res = route(req);
    res.set(http::field::server, "vision-node");
    http::write(sock, res, ec);
    sock.shutdown(tcp::socket::shutdown_send, ec);
}

http::response<http::string_body> Server::serveStatic(const std::string& target) {
    std::string path = target;
    if (path.empty() || path == "/") path = "/index.html";
    if (path.find("..") != std::string::npos) {
        return makeJson({{"ok", false}, {"error", "非法路径"}}, 400);
    }
    std::string full = webRoot_ + path;
    std::ifstream ifs(fs::u8path(full), std::ios::binary);
    if (!ifs) {
        return makeJson({{"ok", false}, {"error", "文件不存在: " + path}}, 404);
    }
    std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    http::response<http::string_body> res{http::status::ok, 11};
    res.set(http::field::content_type, mimeOf(path));
    res.set("Cache-Control", "no-store");
    res.body() = std::move(body);
    res.keep_alive(false);
    return res;
}

http::response<http::string_body> Server::route(const http::request<http::string_body>& req) {
    const auto method = req.method();
    std::string target(req.target());
    std::string path = target, query;
    auto qpos = target.find('?');
    if (qpos != std::string::npos) {
        path = target.substr(0, qpos);
        query = target.substr(qpos + 1);
    }

    if (method == http::verb::options) {
        // 同源部署不需要 CORS 预检放行；保留 204 以兼容探测工具
        http::response<http::string_body> res{http::status::no_content, 11};
        res.keep_alive(false);
        return res;
    }

    try {
        if (path == "/api/health" && method == http::verb::get) {
            return makeJson({{"ok", true}, {"name", "vision-node"}, {"opencv", CV_VERSION},
                             {"webRoot", webRoot_}});
        }

        // ---- 系统信息 / 设置 / 诊断 / 基准（P1：通道 4，59 个非图像 API）----
        if (path == "/api/system/info" && method == http::verb::get) {
            return makeJson(sysinfo::systemInfo(dataRoot_));
        }

        if (path == "/api/system/settings" && method == http::verb::get) {
            return makeJson(sysinfo::settingsToJson(sysinfo::current()));
        }

        if (path == "/api/system/settings" && method == http::verb::put) {
            auto body = json::parse(req.body());
            sysinfo::Settings s = sysinfo::settingsFromJson(body);
            sysinfo::applySettings(s);
            sysinfo::saveSettings(dataRoot_ + "/settings.json", s);
            return makeJson({{"ok", true}, {"settings", sysinfo::settingsToJson(s)}});
        }

        if (path == "/api/system/probe" && method == http::verb::get) {
            return makeJson({{"ok", true}, {"probe", probe::run()}});
        }

        if (path == "/api/system/diagnostics" && method == http::verb::get) {
            return makeJson(sysinfo::diagnostics(dataRoot_));
        }

        // ---- 相机几何（P2）：标定 → 位姿 → 极线 → 单应 → 三角化 ----
        // ---------- 平面标定（图像像素 ↔ 世界/机器人平面） ----------
        if (path == "/api/calib/plane" && method == http::verb::get) {
            return makeJson(plane_calib::PlaneCalibStore::instance().list());
        }

        if (path == "/api/calib/plane/solve" && method == http::verb::post) {
            const json body = json::parse(req.body());
            const json r = plane_calib::solve(body);
            return makeJson(r, r.value("ok", false) ? 200 : 400);
        }

        // 手工标定取点：在给定 ROI 内找圆/亮斑中心，返回全图像素坐标。
        if (path == "/api/calib/point" && method == http::verb::post) {
            const json body = json::parse(req.body());
            cv::Mat src = session_.sourceImage();
            if (src.empty()) return makeJson({{"ok", false}, {"error", "当前没有图像"}}, 400);
            const int x = cvRound(body.value("x", 0.0));
            const int y = cvRound(body.value("y", 0.0));
            const int w = cvRound(body.value("w", 0.0));
            const int h = cvRound(body.value("h", 0.0));
            cv::Rect roi(x, y, w, h);
            roi &= cv::Rect(0, 0, src.cols, src.rows);
            if (roi.width < 6 || roi.height < 6)
                return makeJson({{"ok", false}, {"error", "ROI 太小"}}, 400);
            cv::Mat gray;
            if (src.channels() == 3) cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
            else gray = src;
            const cv::Mat patch = gray(roi);
            std::vector<cv::Vec3f> circles;
            cv::HoughCircles(patch, circles, cv::HOUGH_GRADIENT, 1.2,
                             std::max(6, std::min(roi.width, roi.height) / 3),
                             100, 15, 3, std::max(roi.width, roi.height) / 2);
            if (!circles.empty()) {
                int best = 0;
                double bestD = 1e30;
                const double cx = roi.width * 0.5, cy = roi.height * 0.5;
                for (int i = 0; i < static_cast<int>(circles.size()); ++i) {
                    const double d = std::hypot(circles[i][0] - cx, circles[i][1] - cy);
                    if (d < bestD) { bestD = d; best = i; }
                }
                return makeJson({{"ok", true},
                                 {"x", roi.x + circles[best][0]},
                                 {"y", roi.y + circles[best][1]},
                                 {"r", circles[best][2]},
                                 {"mode", "hough"}});
            }
            cv::Mat bin;
            cv::threshold(patch, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
            std::vector<std::vector<cv::Point>> contours;
            cv::findContours(bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            int best = -1;
            double bestArea = 0.0;
            for (int i = 0; i < static_cast<int>(contours.size()); ++i) {
                const double area = cv::contourArea(contours[i]);
                if (area > bestArea) { bestArea = area; best = i; }
            }
            if (best < 0 || bestArea < 8.0)
                return makeJson({{"ok", false}, {"error", "ROI 内未找到圆/亮斑"}}, 400);
            const cv::Moments m = cv::moments(contours[best]);
            if (m.m00 < 1e-6)
                return makeJson({{"ok", false}, {"error", "ROI 内亮斑无效"}}, 400);
            return makeJson({{"ok", true},
                             {"x", roi.x + m.m10 / m.m00},
                             {"y", roi.y + m.m01 / m.m00},
                             {"r", std::sqrt(bestArea / CV_PI)},
                             {"mode", "centroid"}});
        }

        if (path == "/api/calib/plane" && method == http::verb::post) {
            json body = json::parse(req.body());
            std::string id = body.value("id", body.value("name", "default"));
            std::string err;
            auto& store = plane_calib::PlaneCalibStore::instance();
            if (!store.save(id, body, err))
                return makeJson({{"ok", false}, {"error", err}}, 400);
            json out;
            if (!store.get(id, out))
                return makeJson({{"ok", false}, {"error", "标定保存后读取失败"}}, 500);
            out["ok"] = true;
            return makeJson(out);
        }

        if (path.rfind("/api/calib/plane/", 0) == 0) {
            std::string rest = path.substr(std::string("/api/calib/plane/").size());
            const std::string kValidate = "/validate";
            auto& store = plane_calib::PlaneCalibStore::instance();
            if (method == http::verb::post && rest.size() > kValidate.size() &&
                rest.compare(rest.size() - kValidate.size(), kValidate.size(), kValidate) == 0) {
                const std::string id = rest.substr(0, rest.size() - kValidate.size());
                json calib;
                if (!store.get(id, calib))
                    return makeJson({{"ok", false}, {"error", "标定不存在: " + id}}, 404);
                const json body = json::parse(req.body());
                return makeJson(plane_calib::validate(calib, body));
            }
            if (method == http::verb::get) {
                json calib;
                if (!store.get(rest, calib))
                    return makeJson({{"ok", false}, {"error", "标定不存在: " + rest}}, 404);
                calib["ok"] = true;
                return makeJson(calib);
            }
            if (method == http::verb::delete_) {
                std::string err;
                if (!store.remove(rest, err))
                    return makeJson({{"ok", false}, {"error", err}}, 404);
                return makeJson({{"ok", true}});
            }
        }

        if (path == "/api/geometry/calib" && method == http::verb::get) {
            return makeJson(geom_.calibJson());
        }

        if (path == "/api/geometry/samples" && method == http::verb::get) {
            return makeJson({{"ok", true}, {"files", geom_.listSamples()}});
        }

        if (path == "/api/geometry/upload" && method == http::verb::post) {
            std::string name = queryValue(query, "name");
            if (name.empty()) name = "sample.jpg";
            if (req.body().empty()) return makeJson({{"ok", false}, {"error", "空文件"}}, 400);
            const std::string rel = geom_.saveSample(name, req.body());
            return makeJson({{"ok", true}, {"path", rel}, {"bytes", req.body().size()}});
        }

        if (path == "/api/geometry/calibrate" && method == http::verb::post) {
            auto body = json::parse(req.body());
            std::vector<std::string> files;
            for (const auto& f : body.value("files", json::array()))
                if (f.is_string()) files.push_back(f.get<std::string>());
            if (files.empty()) return makeJson({{"ok", false}, {"error", "请先选择棋盘图"}}, 400);
            const int cols = std::clamp(body.value("cols", 9), 3, 30);
            const int rows = std::clamp(body.value("rows", 6), 3, 30);
            const double sq = std::clamp(body.value("squareMm", 25.0), 1.0, 500.0);
            const bool fixK = body.value("fixIntrinsic", true);
            auto r = geom_.calibrate(files, cols, rows, sq, fixK);
            return makeJson(r, r.value("ok", false) ? 200 : 400);
        }

        if (path == "/api/geometry/pose" && method == http::verb::post) {
            auto body = json::parse(req.body());
            auto r = geom_.pose(body.value("file", ""), std::clamp(body.value("cols", 9), 3, 30),
                                std::clamp(body.value("rows", 6), 3, 30),
                                std::clamp(body.value("squareMm", 25.0), 1.0, 500.0));
            return makeJson(r, r.value("ok", false) ? 200 : 400);
        }

        if (path == "/api/geometry/undistort" && method == http::verb::post) {
            auto body = json::parse(req.body());
            auto r = geom_.undistort(body.value("file", ""),
                                     std::clamp(body.value("alpha", 1.0), 0.0, 1.0));
            return makeJson(r, r.value("ok", false) ? 200 : 400);
        }

        if (path == "/api/geometry/stereo" && method == http::verb::post) {
            auto body = json::parse(req.body());
            auto r = geom_.stereo(body.value("file1", ""), body.value("file2", ""),
                                  body.value("features", 1500));
            return makeJson(r, r.value("ok", false) ? 200 : 400);
        }

        if (path == "/api/geometry/decompose" && method == http::verb::post) {
            auto body = json::parse(req.body());
            auto r = geom_.decompose(body.value("which", "K"));
            return makeJson(r, r.value("ok", false) ? 200 : 400);
        }

        if (path.rfind("/api/geometry/out/", 0) == 0 && method == http::verb::get) {
            const std::string name = path.substr(std::string("/api/geometry/out/").size());
            if (name.empty() || name.find("..") != std::string::npos ||
                name.find('/') != std::string::npos || name.find('\\') != std::string::npos)
                return makeJson({{"ok", false}, {"error", "非法文件名"}}, 400);
            std::ifstream ifs(fs::u8path(geom_.outPath(name)), std::ios::binary);
            if (!ifs) return makeJson({{"ok", false}, {"error", "文件不存在"}}, 404);
            std::string body((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
            http::response<http::string_body> res{http::status::ok, 11};
            res.set(http::field::content_type, "image/jpeg");
            res.set("Cache-Control", "no-store");
            res.body() = std::move(body);
            res.keep_alive(false);
            return res;
        }

        // 生成中的实时进度：前端用独立连接轮询（生成请求本身是同步阻塞的）
        if (path == "/api/examples/contour-motion/progress" && method == http::verb::get) {
            return makeJson(examples::motionProgressJson());
        }

        if (path == "/api/examples/contour-motion" && method == http::verb::post) {
            // 每次点击生成示例时重新绘制 100 帧并编码 MP4，不依赖预生成数据或 Python
            static std::mutex genMutex;
            std::lock_guard<std::mutex> lk(genMutex);
            examples::MotionVideoResult gen = examples::generateContourMotion(dataRoot_);
            if (!gen.ok) {
                return makeJson({{"ok", false}, {"error", gen.error}}, 500);
            }
            // 模板必须与本次绘制的物体同源，否则两者圆角/边缘细节不同，
            // minScore 较高时会系统性漏检。同名模板直接复用，避免重复堆积。
            const std::string tplName = "示例·运动视频轮廓";
            std::string assetId;
            for (const auto& a : AssetStore::instance().list()) {
                if (a.value("name", "") == tplName) {
                    assetId = a.value("id", "");
                    break;
                }
            }
            if (assetId.empty()) {
                std::string aerr;
                if (!AssetStore::instance().add(tplName, "内置示例", gen.markTemplate,
                                                aerr, assetId)) {
                    return makeJson({{"ok", false}, {"error", aerr}}, 500);
                }
            }
            std::string verr;
            if (!session_.openVideo(gen.videoPath, verr)) {
                return makeJson({{"ok", false}, {"error", verr}}, 500);
            }
            pushFrame();
            json st = session_.sourceState();
            st["ok"] = true;
            st["video"] = gen.videoPath;
            st["videoName"] = gen.videoName;
            st["framesDir"] = gen.framesDir;
            st["template"] = gen.templatePath;
            st["asset"] = assetId;
            st["generatedFrames"] = gen.frameCount;
            st["generatedObjects"] = gen.objectCount;
            return makeJson(st);
        }

        // 角度定位运动视频：100 帧直角件左右摆动，10fps MP4。
        if (path == "/api/examples/angle-motion/progress" && method == http::verb::get) {
            return makeJson(examples::motionProgressJson());
        }

        if (path == "/api/examples/angle-motion" && method == http::verb::post) {
            static std::mutex genMutex;
            std::lock_guard<std::mutex> lk(genMutex);
            examples::MotionVideoResult gen = examples::generateAngleMotion(dataRoot_);
            if (!gen.ok) {
                return makeJson({{"ok", false}, {"error", gen.error}}, 500);
            }
            std::string verr;
            if (!session_.openVideo(gen.videoPath, verr)) {
                return makeJson({{"ok", false}, {"error", verr}}, 500);
            }
            pushFrame();
            json st = session_.sourceState();
            st["ok"] = true;
            st["video"] = gen.videoPath;
            st["videoName"] = gen.videoName;
            st["framesDir"] = gen.framesDir;
            st["generatedFrames"] = gen.frameCount;
            st["generatedObjects"] = 1;
            st["fps"] = gen.fps;
            return makeJson(st);
        }

        // 角平分线运动视频：360 帧 90° 亮楔形整周旋转，10fps MP4。
        if (path == "/api/examples/bisector-motion/progress" && method == http::verb::get) {
            return makeJson(examples::motionProgressJson());
        }

        if (path == "/api/examples/bisector-motion" && method == http::verb::post) {
            static std::mutex genMutex;
            std::lock_guard<std::mutex> lk(genMutex);
            examples::MotionVideoResult gen = examples::generateBisectorMotion(dataRoot_);
            if (!gen.ok) {
                return makeJson({{"ok", false}, {"error", gen.error}}, 500);
            }
            std::string verr;
            if (!session_.openVideo(gen.videoPath, verr)) {
                return makeJson({{"ok", false}, {"error", verr}}, 500);
            }
            pushFrame();
            json st = session_.sourceState();
            st["ok"] = true;
            st["video"] = gen.videoPath;
            st["videoName"] = gen.videoName;
            st["framesDir"] = gen.framesDir;
            st["generatedFrames"] = gen.frameCount;
            st["generatedObjects"] = 1;
            st["fps"] = gen.fps;
            return makeJson(st);
        }

        // 圆角度标定运动视频：360 帧双圆孔矩形件整周旋转，10fps MP4。
        if (path == "/api/examples/circle-angle-motion/progress" &&
            method == http::verb::get) {
            return makeJson(examples::motionProgressJson());
        }

        if (path == "/api/examples/circle-angle-motion" && method == http::verb::post) {
            static std::mutex genMutex;
            std::lock_guard<std::mutex> lk(genMutex);
            examples::MotionVideoResult gen = examples::generateCircleAngleMotion(dataRoot_);
            if (!gen.ok) {
                return makeJson({{"ok", false}, {"error", gen.error}}, 500);
            }
            std::string verr;
            if (!session_.openVideo(gen.videoPath, verr)) {
                return makeJson({{"ok", false}, {"error", verr}}, 500);
            }
            pushFrame();
            json st = session_.sourceState();
            st["ok"] = true;
            st["video"] = gen.videoPath;
            st["videoName"] = gen.videoName;
            st["framesDir"] = gen.framesDir;
            st["generatedFrames"] = gen.frameCount;
            st["generatedObjects"] = 1;
            st["fps"] = gen.fps;
            return makeJson(st);
        }

        // 多目标不规则矩形运动视频：360 帧，每帧 4 个目标，10fps MP4。
        if (path == "/api/examples/feature-motion/progress" &&
            method == http::verb::get) {
            return makeJson(examples::motionProgressJson());
        }

        if (path == "/api/examples/feature-motion" && method == http::verb::post) {
            static std::mutex genMutex;
            std::lock_guard<std::mutex> lk(genMutex);
            examples::MotionVideoResult gen = examples::generateFeatureMotion(dataRoot_);
            if (!gen.ok) {
                return makeJson({{"ok", false}, {"error", gen.error}}, 500);
            }
            // 视频里的目标与模板由同一次绘制生成，保证边缘模型一致。
            const std::string tplName = "示例·多目标特征模板";
            std::string assetId;
            for (const auto& a : AssetStore::instance().list()) {
                if (a.value("name", "") == tplName) {
                    assetId = a.value("id", "");
                    break;
                }
            }
            if (assetId.empty()) {
                std::string aerr;
                if (!AssetStore::instance().add(tplName, "内置示例", gen.markTemplate,
                                                aerr, assetId)) {
                    return makeJson({{"ok", false}, {"error", aerr}}, 500);
                }
            }
            std::string verr;
            if (!session_.openVideo(gen.videoPath, verr)) {
                return makeJson({{"ok", false}, {"error", verr}}, 500);
            }
            pushFrame();
            json st = session_.sourceState();
            st["ok"] = true;
            st["video"] = gen.videoPath;
            st["videoName"] = gen.videoName;
            st["framesDir"] = gen.framesDir;
            st["template"] = gen.templatePath;
            st["asset"] = assetId;
            st["generatedFrames"] = gen.frameCount;
            st["generatedObjects"] = gen.objectCount;
            st["fps"] = gen.fps;
            return makeJson(st);
        }

        if (path == "/api/system/benchmark" && method == http::verb::post) {
            int iters = 5;
            if (!req.body().empty()) {
                try {
                    auto body = json::parse(req.body());
                    iters = body.value("iterations", 5);
                } catch (...) {
                }
            }
            return makeJson(sysinfo::benchmark(iters));
        }

        if (path == "/api/operators" && method == http::verb::get) {
            return makeJson(Registry::instance().describe());
        }

        if (path == "/api/pipeline" && method == http::verb::get) {
            return makeJson(session_.graph());
        }

        if (path == "/api/pipeline" && method == http::verb::put) {
            auto body = json::parse(req.body());
            std::string err = session_.setGraph(body);
            if (!err.empty()) return makeJson({{"ok", false}, {"error", err}}, 400);
            pushFrame();
            return makeJson({{"ok", true}});
        }

        if (path == "/api/pipeline/params" && method == http::verb::patch) {
            auto body = json::parse(req.body());
            std::string nodeId = body.value("nodeId", "");
            if (nodeId.empty()) return makeJson({{"ok", false}, {"error", "缺少 nodeId"}}, 400);
            json params = body.value("params", json::object());
            std::string err = session_.patchParams(nodeId, params);
            if (!err.empty()) return makeJson({{"ok", false}, {"error", err}}, 400);
            pushFrame();
            return makeJson({{"ok", true}});
        }

        if (path == "/api/source/upload" && method == http::verb::post) {
            if (req.body().empty()) {
                return makeJson({{"ok", false}, {"error", "空文件"}}, 400);
            }
            std::string name = sanitizeName(queryValue(query, "name"));
            std::string ext = fs::u8path(name).extension().string();
            for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            const bool isVideo = (ext == ".mp4" || ext == ".avi" || ext == ".mkv" ||
                                  ext == ".mov" || ext == ".wmv" || ext == ".flv" ||
                                  ext == ".webm" || ext == ".m4v" || ext == ".ts" ||
                                  ext == ".mpg" || ext == ".mpeg");

            std::string dir = dataRoot_ + (isVideo ? "/videos" : "/uploads");
            std::error_code fec;
            fs::create_directories(fs::u8path(dir), fec);

            if (isVideo) {
                // 视频统一落成 ASCII 文件名，避免 cv::VideoCapture 中文路径问题
                std::string asciiName = "v" +
                    std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) + ext;
                std::string full = dir + "/" + asciiName;
                std::ofstream ofs(fs::u8path(full), std::ios::binary);
                if (!ofs) return makeJson({{"ok", false}, {"error", "视频写入失败"}}, 500);
                ofs.write(req.body().data(), static_cast<std::streamsize>(req.body().size()));
                ofs.close();

                std::string abs = fs::absolute(fs::u8path(full)).u8string();
                std::string verr;
                if (!session_.openVideo(abs, verr)) {
                    return makeJson({{"ok", false}, {"error", verr}}, 400);
                }
                pushFrame();
                json st = session_.sourceState();
                st["ok"] = true;
                st["saved"] = asciiName;
                return makeJson(st);
            }

            cv::Mat img = decodeImage(req.body());
            if (img.empty()) {
                return makeJson({{"ok", false}, {"error", "不是有效的图片文件"}}, 400);
            }
            std::ofstream ofs(fs::u8path(dir + "/" + name), std::ios::binary);
            if (ofs) {
                ofs.write(req.body().data(), static_cast<std::streamsize>(req.body().size()));
                ofs.close();
            }
            session_.setImage(img, name);
            pushFrame();
            return makeJson({{"ok", true}, {"type", "image"}, {"width", img.cols},
                             {"height", img.rows}, {"channels", img.channels()}, {"name", name}});
        }

        // ---- 数据源库：自动收录 data/uploads 图片与 data/videos 视频 ----
        if (path == "/api/sources" && method == http::verb::get) {
            struct SrcItem { json item; long long mtime = 0; };
            std::vector<SrcItem> items;
            auto scan = [&](const std::string& dir, const char* type) {
                std::error_code ec;
                const fs::path d = fs::u8path(dir);
                if (!fs::exists(d, ec)) return;
                for (const auto& e : fs::directory_iterator(d, ec)) {
                    if (ec) break;
                    if (!e.is_regular_file(ec)) continue;
                    const std::string p = e.path().u8string();
                    const std::string t(type);
                    if (t == "image" ? !isImageExt(p) : !isVideoExt(p)) continue;
                    json j = {{"name", e.path().filename().u8string()},
                              {"type", t},
                              {"size", static_cast<long long>(fs::file_size(e.path(), ec))}};
                    if (t == "image") {
                        std::ifstream ifs(e.path(), std::ios::binary);
                        std::string bytes((std::istreambuf_iterator<char>(ifs)),
                                          std::istreambuf_iterator<char>());
                        const cv::Mat img = decodeImage(bytes);
                        if (!img.empty()) {
                            j["width"] = img.cols;
                            j["height"] = img.rows;
                        }
                    }
                    const auto ft = fs::last_write_time(e.path(), ec);
                    const long long mt = ec ? 0LL
                        : std::chrono::duration_cast<std::chrono::milliseconds>(
                              ft.time_since_epoch()).count();
                    j["mtime"] = mt;
                    items.push_back({std::move(j), mt});
                }
            };
            scan(dataRoot_ + "/uploads", "image");
            scan(dataRoot_ + "/videos", "video");
            std::sort(items.begin(), items.end(),
                      [](const SrcItem& a, const SrcItem& b) { return a.mtime > b.mtime; });
            json arr = json::array();
            for (auto& it : items) arr.push_back(std::move(it.item));
            return makeJson(arr);
        }

        if (path == "/api/sources/thumb" && method == http::verb::get) {
            const std::string name = sanitizeName(queryValue(query, "name"));
            std::string type = queryValue(query, "type");
            if (type != "video") type = "image";
            const std::string dir = dataRoot_ + (type == "video" ? "/videos" : "/uploads");
            const fs::path file = fs::u8path(dir) / fs::u8path(name);
            std::error_code ec;
            if (!fs::exists(file, ec) || !fs::is_regular_file(file, ec))
                return makeJson({{"ok", false}, {"error", "数据源不存在: " + name}}, 404);
            cv::Mat img;
            if (type == "video") {
                cv::VideoCapture cap(file.u8string());
                if (cap.isOpened()) cap >> img;
            } else {
                std::ifstream ifs(file, std::ios::binary);
                std::string bytes((std::istreambuf_iterator<char>(ifs)),
                                  std::istreambuf_iterator<char>());
                img = decodeImage(bytes);
            }
            if (img.empty()) return makeJson({{"ok", false}, {"error", "缩略图读取失败"}}, 404);
            const double s = std::min(1.0, 180.0 / std::max(img.cols, img.rows));
            if (s < 1.0) cv::resize(img, img, cv::Size(), s, s, cv::INTER_AREA);
            std::vector<uchar> buf;
            const std::vector<int> prm = {cv::IMWRITE_JPEG_QUALITY, 82};
            if (!cv::imencode(".jpg", img, buf, prm) || buf.empty())
                return makeJson({{"ok", false}, {"error", "缩略图编码失败"}}, 500);
            http::response<http::string_body> res{http::status::ok, 11};
            res.set(http::field::content_type, "image/jpeg");
            res.set(http::field::cache_control, "max-age=30");
            res.body().assign(reinterpret_cast<const char*>(buf.data()), buf.size());
            res.keep_alive(false);
            return res;
        }

        if (path == "/api/sources/open" && method == http::verb::post) {
            const auto body = json::parse(req.body());
            const std::string name = sanitizeName(body.value("name", ""));
            std::string type = body.value("type", "image");
            if (type != "video") type = "image";
            const std::string dir = dataRoot_ + (type == "video" ? "/videos" : "/uploads");
            const fs::path file = fs::u8path(dir) / fs::u8path(name);
            std::error_code ec;
            if (!fs::exists(file, ec) || !fs::is_regular_file(file, ec))
                return makeJson({{"ok", false}, {"error", "数据源不存在: " + name}}, 404);
            if (type == "video") {
                std::string verr;
                if (!session_.openVideo(file.u8string(), verr))
                    return makeJson({{"ok", false}, {"error", verr}}, 400);
                pushFrame();
                json st = session_.sourceState();
                st["ok"] = true;
                st["name"] = name;
                return makeJson(st);
            }
            std::ifstream ifs(file, std::ios::binary);
            std::string bytes((std::istreambuf_iterator<char>(ifs)),
                              std::istreambuf_iterator<char>());
            const cv::Mat img = decodeImage(bytes);
            if (img.empty()) return makeJson({{"ok", false}, {"error", "图片读取失败"}}, 400);
            session_.setImage(img, name);
            pushFrame();
            return makeJson({{"ok", true}, {"type", "image"}, {"width", img.cols},
                             {"height", img.rows}, {"channels", img.channels()}, {"name", name}});
        }

        if (path == "/api/sources" && method == http::verb::delete_) {
            const std::string name = sanitizeName(queryValue(query, "name"));
            std::string type = queryValue(query, "type");
            if (type != "video") type = "image";
            const std::string dir = dataRoot_ + (type == "video" ? "/videos" : "/uploads");
            const fs::path file = fs::u8path(dir) / fs::u8path(name);
            std::error_code ec;
            if (!fs::exists(file, ec))
                return makeJson({{"ok", false}, {"error", "数据源不存在: " + name}}, 404);
            if (!fs::remove(file, ec) || ec)
                return makeJson({{"ok", false}, {"error", "删除失败: " + name}}, 500);
            return makeJson({{"ok", true}});
        }

        if (path == "/api/source/open" && method == http::verb::post) {
            auto body = json::parse(req.body());
            std::string p = body.value("path", "");
            if (p.empty()) return makeJson({{"ok", false}, {"error", "缺少 path"}}, 400);

            if (isVideoExt(p)) {
                std::string vpath = p;
                if (hasNonAscii(p)) {
                    std::error_code ec2;
                    std::string dir = dataRoot_ + "/videos";
                    fs::create_directories(fs::u8path(dir), ec2);
                    std::string tmp = dir + "/v" +
                        std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) +
                        fs::u8path(p).extension().string();
                    fs::copy_file(fs::u8path(p), fs::u8path(tmp),
                                  fs::copy_options::overwrite_existing, ec2);
                    if (!ec2) vpath = fs::absolute(fs::u8path(tmp)).u8string();
                }
                std::string verr;
                if (!session_.openVideo(vpath, verr)) {
                    return makeJson({{"ok", false}, {"error", verr}}, 400);
                }
                pushFrame();
                json st = session_.sourceState();
                st["ok"] = true;
                return makeJson(st);
            }

            std::ifstream ifs(fs::u8path(p), std::ios::binary);
            if (!ifs) return makeJson({{"ok", false}, {"error", "无法打开: " + p}}, 400);
            std::string bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            cv::Mat img = decodeImage(bytes);
            if (img.empty()) {
                std::string verr;
                if (!session_.openVideo(p, verr)) {
                    return makeJson({{"ok", false}, {"error", "不是有效的图片或视频: " + p}}, 400);
                }
                pushFrame();
                json st = session_.sourceState();
                st["ok"] = true;
                return makeJson(st);
            }
            session_.setImage(img, p);
            pushFrame();
            return makeJson({{"ok", true}, {"type", "image"}, {"width", img.cols},
                             {"height", img.rows}, {"channels", img.channels()}, {"path", p}});
        }

        if (path == "/api/source/state" && method == http::verb::get) {
            return makeJson(session_.sourceState());
        }

        // 源缩略图：图片取原图，视频取当前帧，供数据源节点显示小图
        // ---- 图片序列源（P4）：文件夹当序列帧，复用视频的播放控制 ----
        if (path == "/api/sequences" && method == http::verb::get) {
            json arr = json::array();
            std::error_code ec;
            const fs::path base = fs::path(dataRoot_) / "sequences";
            if (fs::exists(base, ec)) {
                for (const auto& e : fs::directory_iterator(base, ec)) {
                    if (!e.is_directory()) continue;
                    int n = 0;
                    for (const auto& f : fs::directory_iterator(e.path(), ec)) {
                        if (!f.is_regular_file()) continue;
                        std::string ext = f.path().extension().string();
                        for (auto& c : ext)
                            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") ++n;
                    }
                    if (n > 0) {
                        arr.push_back({{"name", e.path().filename().u8string()},
                                       {"path", e.path().u8string()},
                                       {"count", n}});
                    }
                }
            }
            return makeJson({{"ok", true}, {"sequences", arr}});
        }

        if (path == "/api/source/open_sequence" && method == http::verb::post) {
            auto body = json::parse(req.body());
            const std::string dir = body.value("dir", "");
            if (dir.empty()) return makeJson({{"ok", false}, {"error", "缺少 dir"}}, 400);
            const double fps = std::clamp(body.value("fps", 4.0), 0.5, 120.0);
            std::string err;
            if (!session_.openSequence(dir, fps, err))
                return makeJson({{"ok", false}, {"error", err}}, 400);
            pushFrame();
            return makeJson({{"ok", true}, {"state", session_.sourceState()}});
        }

        // 单节点实时输出帧：供前端“节点图像”悬浮窗轮询。
        // 直接读最近一帧的 pipeline 节点缓存，不重复跑管线。
        if (path == "/api/preview/frame" && method == http::verb::get) {
            const std::string id = queryValue(query, "id");
            if (id.empty()) return makeJson({{"ok", false}, {"error", "缺少节点 id"}}, 400);
            cv::Mat img = session_.lastNodeOutput(id);
            if (img.empty()) return makeJson({{"ok", false}, {"error", "节点暂无输出"}}, 404);
            std::vector<uchar> buf;
            std::vector<int> prm = {cv::IMWRITE_JPEG_QUALITY, 82};
            if (!cv::imencode(".jpg", img, buf, prm) || buf.empty()) {
                return makeJson({{"ok", false}, {"error", "节点图像编码失败"}}, 500);
            }
            http::response<http::string_body> res{http::status::ok, 11};
            res.set(http::field::content_type, "image/jpeg");
            res.set(http::field::cache_control, "no-store");
            res.body().assign(reinterpret_cast<const char*>(buf.data()), buf.size());
            res.keep_alive(false);
            return res;
        }

        if (path == "/api/source/thumb" && method == http::verb::get) {
            cv::Mat img = session_.sourceImage();
            if (img.empty()) return makeJson({{"ok", false}, {"error", "当前没有图像"}}, 404);
            double s = std::min(1.0, 360.0 / std::max(img.cols, img.rows));
            cv::Mat thumb;
            if (s < 1.0) cv::resize(img, thumb, cv::Size(), s, s, cv::INTER_AREA);
            else thumb = img;
            std::vector<uchar> buf;
            std::vector<int> prm = {cv::IMWRITE_JPEG_QUALITY, 82};
            if (!cv::imencode(".jpg", thumb, buf, prm)) {
                return makeJson({{"ok", false}, {"error", "缩略图编码失败"}}, 500);
            }
            http::response<http::string_body> res{http::status::ok, 11};
            res.set(http::field::content_type, "image/jpeg");
            res.set("Cache-Control", "max-age=30");
            res.body().assign(reinterpret_cast<const char*>(buf.data()), buf.size());
            res.keep_alive(false);
            return res;
        }

        // 平面标定取点：返回当前数据源原图（不缩放），供前端点击取像素坐标。
        if (path == "/api/source/image" && method == http::verb::get) {
            cv::Mat img = session_.sourceImage();
            if (img.empty()) return makeJson({{"ok", false}, {"error", "当前没有图像"}}, 404);
            std::vector<uchar> buf;
            const std::vector<int> prm = {cv::IMWRITE_JPEG_QUALITY, 92};
            if (!cv::imencode(".jpg", img, buf, prm))
                return makeJson({{"ok", false}, {"error", "图像编码失败"}}, 500);
            http::response<http::string_body> res{http::status::ok, 11};
            res.set(http::field::content_type, "image/jpeg");
            res.set("Cache-Control", "no-store");
            res.body().assign(reinterpret_cast<const char*>(buf.data()), buf.size());
            res.keep_alive(false);
            return res;
        }

        if (path == "/api/source/control" && method == http::verb::post) {
            auto body = json::parse(req.body());
            std::string action = body.value("action", "");
            std::string cerr = session_.control(action, body);
            if (!cerr.empty()) return makeJson({{"ok", false}, {"error", cerr}}, 400);
            pushFrame();
            return makeJson({{"ok", true}});
        }

        if (path == "/api/stats" && method == http::verb::get) {
            return makeJson(session_.lastStats());
        }

        if (path == "/api/export" && method == http::verb::post) {
            auto body = json::parse(req.body());
            std::string p = body.value("path", "export.png");
            cv::Mat out = session_.lastOutput();
            if (out.empty()) return makeJson({{"ok", false}, {"error", "没有可导出的结果"}}, 400);
            std::string ext = fs::u8path(p).extension().string();
            std::vector<uchar> buf;
            std::vector<int> prm;
            if (ext == ".jpg" || ext == ".jpeg") prm = {cv::IMWRITE_JPEG_QUALITY, 92};
            if (!cv::imencode(ext.empty() ? ".png" : ext, out, buf, prm)) {
                return makeJson({{"ok", false}, {"error", "编码失败"}}, 500);
            }
            std::ofstream ofs(fs::u8path(p), std::ios::binary);
            if (!ofs) return makeJson({{"ok", false}, {"error", "无法写入: " + p}}, 400);
            ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
            ofs.close();
            return makeJson({{"ok", true}, {"path", p}, {"bytes", buf.size()}});
        }

        // ---- 轮廓匹配模型管理 ----
        if (path == "/api/contour/models" && method == http::verb::get) {
            return makeJson(ops::ContourModelStore::instance().list());
        }
        if (path == "/api/contour/models/import" && method == http::verb::post) {
            json model = json::parse(req.body());
            if (!model.is_object() || !model.contains("levels")) {
                return makeJson({{"ok", false}, {"error", "不是有效的轮廓模型"}}, 400);
            }
            std::string id = "m" + std::to_string(
                                     std::chrono::system_clock::now().time_since_epoch().count());
            std::string name = model.value("name", "导入模型");
            const auto now = std::chrono::system_clock::now().time_since_epoch();
            model["id"] = id;
            model["name"] = name;
            model["createdAt"] =
                std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
            if (!ops::ContourModelStore::instance().save(id, model))
                return makeJson({{"ok", false}, {"error", "模型导入失败"}}, 500);
            return makeJson({{"ok", true}, {"id", id}, {"name", name}});
        }
        // 模型缩略图：优先使用模型自包含的 thumb，缺失时回退到模板资产
        const std::string modelPrefix = "/api/contour/models/";
        if (path.rfind(modelPrefix, 0) == 0 && method == http::verb::get &&
            path.size() > modelPrefix.size() + 6 &&
            path.compare(path.size() - 6, 6, "/thumb") == 0) {
            const std::string id = path.substr(modelPrefix.size(),
                                               path.size() - modelPrefix.size() - 6);
            const json model = ops::ContourModelStore::instance().load(id);
            if (model.is_null())
                return makeJson({{"ok", false}, {"error", "模型不存在: " + id}}, 404);
            cv::Mat thumb = ops::decodePngBase64(model.value("thumb", std::string()));
            if (thumb.empty())
                thumb = AssetStore::instance().image(model.value("assetId", std::string()));
            if (thumb.empty())
                return makeJson({{"ok", false}, {"error", "模型没有缩略图"}}, 404);
            std::vector<uchar> buf;
            if (!cv::imencode(".png", thumb, buf) || buf.empty())
                return makeJson({{"ok", false}, {"error", "缩略图编码失败"}}, 500);
            http::response<http::string_body> res{http::status::ok, 11};
            res.set(http::field::content_type, "image/png");
            res.set(http::field::cache_control, "max-age=60");
            res.body().assign(reinterpret_cast<const char*>(buf.data()), buf.size());
            res.keep_alive(false);
            return res;
        }
        if (path.rfind("/api/contour/models/", 0) == 0) {
            const std::string id = path.substr(std::string("/api/contour/models/").size());
            if (method == http::verb::get) {
                const json model = ops::ContourModelStore::instance().load(id);
                if (model.is_null())
                    return makeJson({{"ok", false}, {"error", "模型不存在: " + id}}, 404);
                return makeJson(model);
            }
            if (method == http::verb::patch) {
                const json body = json::parse(req.body());
                const std::string name = body.value("name", "");
                if (name.empty())
                    return makeJson({{"ok", false}, {"error", "缺少模型名称"}}, 400);
                if (!ops::ContourModelStore::instance().rename(id, name))
                    return makeJson({{"ok", false}, {"error", "模型不存在或 id 非法: " + id}}, 400);
                return makeJson({{"ok", true}});
            }
            if (method == http::verb::delete_) {
                if (!ops::ContourModelStore::instance().remove(id))
                    return makeJson({{"ok", false}, {"error", "模型不存在或 id 非法: " + id}}, 400);
                return makeJson({{"ok", true}});
            }
        }

        // ---- 轮廓匹配模型训练（保存到 data/models/contour）----
        if (path == "/api/contour/train" && method == http::verb::post) {
            const json body = json::parse(req.body());
            const std::string asset = body.value("asset", "");
            cv::Mat tpl = AssetStore::instance().image(asset);
            if (tpl.empty()) return makeJson({{"ok", false}, {"error", "模板不存在: " + asset}}, 400);

            json params = body.value("params", json::object());
            params["asset"] = asset;
            const std::string maskAsset = body.value("mask", "");
            const std::string maskBase = body.value("maskBase", "white");
            if (!maskAsset.empty()) params["mask"] = maskAsset;
            ops::ContourMatchOp op;
            op.setParams(params);

            cv::Mat mask;
            const bool hasRects = body.contains("maskRects") && body["maskRects"].is_array() &&
                                  !body["maskRects"].empty();
            const bool hasKeepRects = body.contains("maskRectsKeep") &&
                                      body["maskRectsKeep"].is_array() &&
                                      !body["maskRectsKeep"].empty();
            const bool hasPolygons = body.contains("maskPolygons") &&
                                     body["maskPolygons"].is_array() &&
                                     !body["maskPolygons"].empty();
            const bool hasStrokes = body.contains("maskStrokes") && body["maskStrokes"].is_array() &&
                                    !body["maskStrokes"].empty();
            const bool hasPoints = body.contains("maskPoints") && body["maskPoints"].is_array() &&
                                   !body["maskPoints"].empty();
            const cv::Mat assetMask = maskAsset.empty()
                                          ? cv::Mat()
                                          : AssetStore::instance().image(maskAsset);
            const bool needMask = !assetMask.empty() || hasRects || hasKeepRects || hasPolygons ||
                                  hasStrokes || hasPoints || maskBase == "black";
            if (needMask) {
                // 掩膜语义：白色=参与建模，黑色=排除。
                // 全部屏蔽模式从全黑开始，用“保留”画笔涂白。
                mask = cv::Mat(tpl.size(), CV_8U,
                               cv::Scalar(maskBase == "black" ? 0 : 255));
                // 建模 ROI：矩形内保留（白），配合“全部屏蔽”底形成正向建模区域
                if (hasKeepRects) {
                    for (const auto& r : body["maskRectsKeep"]) {
                        if (!r.is_array() || r.size() < 4) continue;
                        const int x = r[0].get<int>(), y = r[1].get<int>();
                        const int w = r[2].get<int>(), h = r[3].get<int>();
                        cv::Rect rr(x, y, w, h);
                        rr &= cv::Rect(0, 0, tpl.cols, tpl.rows);
                        if (rr.width > 0 && rr.height > 0)
                            cv::rectangle(mask, rr, cv::Scalar(255), cv::FILLED);
                    }
                }
                if (hasRects) {
                    for (const auto& r : body["maskRects"]) {
                        if (!r.is_array() || r.size() < 4) continue;
                        const int x = r[0].get<int>(), y = r[1].get<int>();
                        const int w = r[2].get<int>(), h = r[3].get<int>();
                        cv::Rect rr(x, y, w, h);
                        rr &= cv::Rect(0, 0, tpl.cols, tpl.rows);
                        if (rr.width > 0 && rr.height > 0)
                            cv::rectangle(mask, rr, cv::Scalar(0), cv::FILLED);
                    }
                }
                if (hasPolygons) {
                    for (const auto& poly : body["maskPolygons"]) {
                        if (!poly.is_array() || poly.size() < 3) continue;
                        std::vector<cv::Point> pts;
                        for (const auto& p : poly) {
                            if (!p.is_array() || p.size() < 2) continue;
                            pts.emplace_back(cvRound(p[0].get<float>()),
                                             cvRound(p[1].get<float>()));
                        }
                        if (pts.size() >= 3)
                            cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{pts},
                                         cv::Scalar(0), cv::LINE_AA);
                    }
                }
                if (hasStrokes) {
                    for (const auto& s : body["maskStrokes"]) {
                        if (!s.is_object() || !s.contains("points") || !s["points"].is_array())
                            continue;
                        const bool erase = s.value("erase", false);
                        const int th = std::clamp(s.value("width", 8), 1, 200);
                        std::vector<cv::Point> pts;
                        for (const auto& p : s["points"]) {
                            if (!p.is_array() || p.size() < 2) continue;
                            pts.emplace_back(cvRound(p[0].get<float>()),
                                             cvRound(p[1].get<float>()));
                        }
                        if (pts.empty()) continue;
                        const cv::Scalar color = erase ? cv::Scalar(255) : cv::Scalar(0);
                        if (pts.size() == 1)
                            cv::circle(mask, pts[0], std::max(1, th / 2), color, cv::FILLED,
                                       cv::LINE_AA);
                        else
                            cv::polylines(mask, pts, false, color, th, cv::LINE_AA);
                    }
                }
                // 点级擦除：训练对话框里点掉的单个特征点，以小黑圆排除
                if (hasPoints) {
                    for (const auto& p : body["maskPoints"]) {
                        if (!p.is_array() || p.size() < 2) continue;
                        const int px = cvRound(p[0].get<float>());
                        const int py = cvRound(p[1].get<float>());
                        const int pr = std::clamp(p.size() > 2 ? p[2].get<int>() : 4, 1, 100);
                        cv::circle(mask, cv::Point(px, py), pr, cv::Scalar(0), cv::FILLED,
                                   cv::LINE_AA);
                    }
                }
                // 资产模板掩膜与手绘结果取交集（白=保留）
                if (!assetMask.empty()) {
                    cv::Mat am = assetMask;
                    if (am.channels() > 1) cv::cvtColor(am, am, cv::COLOR_BGR2GRAY);
                    cv::resize(am, am, tpl.size(), 0, 0, cv::INTER_NEAREST);
                    cv::threshold(am, am, 127, 255, cv::THRESH_BINARY);
                    cv::bitwise_and(mask, am, mask);
                }
            }

            // 最终掩膜指纹：用于判断命名模型与当前模板块是否一致
            std::string maskDigest;
            if (!mask.empty()) {
                uint64_t h = 1469598103934665603ULL;
                for (int y = 0; y < mask.rows; ++y) {
                    const uchar* p = mask.ptr<uchar>(y);
                    for (int x = 0; x < mask.cols; ++x) {
                        h ^= p[x];
                        h *= 1099511628211ULL;
                    }
                }
                std::ostringstream oss;
                oss << std::hex << h;
                maskDigest = oss.str();
            }

            const bool save = body.value("save", false);
            json model, stats;
            std::string err;
            // 统一由 API 负责命名与落盘，模型可以多次保存为不同名称
            if (!op.train(tpl, mask, false, model, stats, err)) {
                return makeJson({{"ok", false}, {"error", err}}, 400);
            }
            model["maskApplied"] = needMask;
            model["maskBase"] = maskBase;
            model["maskDigest"] = maskDigest;
            if (!maskAsset.empty()) model["maskId"] = maskAsset;
            stats["maskApplied"] = needMask;
            stats["maskBase"] = maskBase;
            stats["maskDigest"] = maskDigest;
            stats["maskAsset"] = maskAsset;
            if (save) {
                std::string id = body.value("modelId", "");
                if (id.empty()) {
                    id = "m" + std::to_string(
                                   std::chrono::system_clock::now().time_since_epoch().count());
                }
                std::string name = body.value("modelName", "");
                if (name.empty()) name = "轮廓模型";
                const auto now = std::chrono::system_clock::now().time_since_epoch();
                model["id"] = id;
                model["name"] = name;
                model["createdAt"] =
                    std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
                if (!ops::ContourModelStore::instance().save(id, model)) {
                    return makeJson({{"ok", false}, {"error", "模型保存失败"}}, 500);
                }
                stats["saved"] = true;
                stats["modelId"] = id;
                stats["modelName"] = name;
            } else {
                stats["saved"] = false;
            }
            stats["asset"] = asset;
            return makeJson({{"ok", true}, {"stats", stats}});
        }

        // ---- 示例资产自动生成（五类示例数据集 + 25 个测试场景）----
        if (path == "/api/demo/catalog" && method == http::verb::get) {
            return makeJson(demo::DemoGen::instance().catalog());
        }
        if (path == "/api/demo/datasets/progress" && method == http::verb::get) {
            return makeJson(demo::DemoGen::instance().progressJson());
        }
        if (path == "/api/demo/datasets" && method == http::verb::post) {
            json body = json::object();
            try {
                if (!req.body().empty()) body = json::parse(req.body());
            } catch (...) { /* 空 body / 非 JSON 时使用默认参数 */ }
            std::vector<std::string> tasks;
            if (body.contains("tasks") && body["tasks"].is_array()) {
                for (const auto& t : body["tasks"])
                    if (t.is_string()) tasks.push_back(t.get<std::string>());
            }
            const bool force = body.value("force", false);
            std::string derr;
            if (!demo::DemoGen::instance().startEnsure(tasks, force, derr)) {
                return makeJson({{"ok", false}, {"error", derr}}, 409);
            }
            return makeJson({{"ok", true}, {"started", true},
                             {"progress", demo::DemoGen::instance().progressJson()}});
        }
        if (path.rfind("/api/demo/scene/", 0) == 0 && method == http::verb::get) {
            std::string key = path.substr(std::string("/api/demo/scene/").size());
            bool truthOnly = false;
            if (key.size() > 6 && key.compare(key.size() - 6, 6, "/truth") == 0) {
                truthOnly = true;
                key.resize(key.size() - 6);
            }
            // classic 场景附属图（gray-match/template、gray-match-mask/template|/mask）
            std::string subSuffix;
            for (const char* s : {"/template", "/mask"}) {
                const std::string sfx(s);
                if (key.size() > sfx.size() &&
                    key.compare(key.size() - sfx.size(), sfx.size(), sfx) == 0) {
                    subSuffix = sfx.substr(1);
                    key.resize(key.size() - sfx.size());
                    break;
                }
            }
            if (!subSuffix.empty()) {
                std::string bytes, derr;
                if (!demo::DemoGen::instance().sceneTemplatePng(key, subSuffix, bytes, derr)) {
                    return makeJson({{"ok", false}, {"error", derr}}, 404);
                }
                http::response<http::string_body> res{http::status::ok, 11};
                res.set(http::field::content_type, "image/png");
                res.set("Cache-Control", "no-store");
                res.body() = std::move(bytes);
                res.keep_alive(false);
                return res;
            }
            std::string bytes, derr;
            json truth;
            const bool refresh = queryValue(query, "refresh") == "1";
            if (!demo::DemoGen::instance().scenePng(key, refresh, bytes, truth, derr)) {
                return makeJson({{"ok", false}, {"error", derr}}, 404);
            }
            if (truthOnly) return makeJson(truth);
            http::response<http::string_body> res{http::status::ok, 11};
            res.set(http::field::content_type, "image/png");
            res.set("Cache-Control", "no-store");
            res.body() = std::move(bytes);
            res.keep_alive(false);
            return res;
        }

        // ---- 标注数据集（data/datasets/）----
        if (path == "/api/datasets" && method == http::verb::get) {
            return makeJson(ops::DatasetStore::instance().list());
        }
        if (path == "/api/datasets" && method == http::verb::post) {
            std::string err, id;
            if (!ops::DatasetStore::instance().create(queryValue(query, "name"),
                                                       queryValue(query, "task"),
                                                       queryValue(query, "kpts"), err, id)) {
                return makeJson({{"ok", false}, {"error", err}}, 400);
            }
            return makeJson({{"ok", true}, {"id", id}, {"task", queryValue(query, "task").empty() ? "detect" : queryValue(query, "task")}});
        }
        if (path.rfind("/api/datasets/", 0) == 0) {
            const std::string rest = path.substr(std::string("/api/datasets/").size());
            const auto slash = rest.find('/');
            const std::string id = slash == std::string::npos ? rest : rest.substr(0, slash);
            const std::string sub = slash == std::string::npos ? "" : rest.substr(slash + 1);
            std::string err;
            if (sub.empty() && method == http::verb::get) {
                json d = ops::DatasetStore::instance().detail(id, err);
                if (d.is_null()) return makeJson({{"ok", false}, {"error", err}}, 404);
                return makeJson(d);
            }
            if (sub.empty() && method == http::verb::delete_) {
                if (!ops::DatasetStore::instance().remove(id, err))
                    return makeJson({{"ok", false}, {"error", err}}, 400);
                return makeJson({{"ok", true}});
            }
            if (sub.empty() && method == http::verb::patch) {
                auto body = json::parse(req.body());
                if (!ops::DatasetStore::instance().rename(id, body.value("name", ""), err))
                    return makeJson({{"ok", false}, {"error", err}}, 400);
                return makeJson({{"ok", true}});
            }
            if (sub == "classes" && method == http::verb::get) {
                json cl = ops::DatasetStore::instance().getClasses(id, err);
                if (cl.is_null()) return makeJson({{"ok", false}, {"error", err}}, 404);
                return makeJson(cl);
            }
            if (sub == "classes" && method == http::verb::put) {
                auto body = json::parse(req.body());
                json list = body.is_array() ? body : body.value("classes", json::array());
                if (!ops::DatasetStore::instance().setClasses(id, list, err))
                    return makeJson({{"ok", false}, {"error", err}}, 400);
                return makeJson({{"ok", true}, {"classes", list}});
            }
            if (sub.rfind("classes/", 0) == 0 && method == http::verb::delete_) {
                const int idx = std::atoi(sub.substr(8).c_str());
                json cl;
                if (!ops::DatasetStore::instance().removeClass(id, idx, cl, err))
                    return makeJson({{"ok", false}, {"error", err}}, 400);
                return makeJson({{"ok", true}, {"classes", cl}});
            }
            if (sub == "images" && method == http::verb::post) {
                json imgOut;
                if (!ops::DatasetStore::instance().addImage(id, queryValue(query, "name"),
                                                            req.body(), err, imgOut)) {
                    return makeJson({{"ok", false}, {"error", err}}, 400);
                }
                return makeJson({{"ok", true}, {"image", imgOut}});
            }
            if (sub.rfind("images/", 0) == 0 && method == http::verb::get) {
                std::string bytes, mime;
                if (!ops::DatasetStore::instance().imageBytes(id, sub.substr(7), bytes, mime, err))
                    return makeJson({{"ok", false}, {"error", err}}, 404);
                http::response<http::string_body> res{http::status::ok, 11};
                res.set(http::field::content_type, mime);
                res.set("Cache-Control", "no-cache");
                res.body() = std::move(bytes);
                res.keep_alive(false);
                return res;
            }
            if (sub.rfind("images/", 0) == 0 && method == http::verb::delete_) {
                if (!ops::DatasetStore::instance().removeImage(id, sub.substr(7), err))
                    return makeJson({{"ok", false}, {"error", err}}, 400);
                return makeJson({{"ok", true}});
            }
            if (sub.rfind("labels/", 0) == 0) {
                const std::string uid = sub.substr(7);
                if (method == http::verb::get) {
                    json lb = ops::DatasetStore::instance().getLabel(id, uid, err);
                    if (lb.is_null()) return makeJson({{"ok", false}, {"error", err}}, 404);
                    return makeJson(lb);
                }
                if (method == http::verb::put) {
                    auto body = json::parse(req.body());
                    if (!ops::DatasetStore::instance().setLabel(id, uid, body, err))
                        return makeJson({{"ok", false}, {"error", err}}, 400);
                    return makeJson({{"ok", true}});
                }
            }
        }

        // ---- YOLO 模型库（data/models/yolo/）----
        if (path == "/api/ai/models" && method == http::verb::get) {
            return makeJson(ops::YoloModelStore::instance().list());
        }

        if (path == "/api/ai/models" && method == http::verb::post) {
            const std::string name = queryValue(query, "name");
            const std::string classes = queryValue(query, "classes");
            const std::string task = queryValue(query, "task");
            const int imgsz = std::atoi(queryValue(query, "imgsz").c_str());
            std::string err, id;
            if (!ops::YoloModelStore::instance().add(name, req.body(), imgsz > 0 ? imgsz : 640,
                                                     classes, task, err, id)) {
                return makeJson({{"ok", false}, {"error", err}}, 400);
            }
            return makeJson({{"ok", true}, {"id", id}, {"name", name}});
        }

        if (path.rfind("/api/ai/models/", 0) == 0 && method == http::verb::delete_) {
            const std::string id = path.substr(std::string("/api/ai/models/").size());
            std::string err;
            if (!ops::YoloModelStore::instance().remove(id, err)) {
                return makeJson({{"ok", false}, {"error", err}}, 400);
            }
            return makeJson({{"ok", true}});
        }

        // ---- 模板库 ----
        if (path == "/api/templates" && method == http::verb::get) {
            return makeJson(AssetStore::instance().list(queryValue(query, "kind")));
        }

        if (path == "/api/templates" && method == http::verb::post) {
            std::string name = queryValue(query, "name");
            std::string group = queryValue(query, "group");
            std::string kind = queryValue(query, "kind");
            if (kind.empty()) kind = "template";
            cv::Mat img = decodeImage(req.body());
            if (img.empty()) return makeJson({{"ok", false}, {"error", "模板图像无效"}}, 400);
            std::string err, id;
            if (!AssetStore::instance().add(name, group, kind, img, err, id)) {
                return makeJson({{"ok", false}, {"error", err}}, 400);
            }
            return makeJson({{"ok", true}, {"id", id}, {"kind", kind},
                             {"width", img.cols}, {"height", img.rows}});
        }

        if (path == "/api/templates/crop" && method == http::verb::post) {
            auto body = json::parse(req.body());
            std::string name = body.value("name", "");
            std::string group = body.value("group", "");
            int x = body.value("x", 0), y = body.value("y", 0);
            int w = body.value("w", 0), h = body.value("h", 0);
            cv::Mat src = session_.sourceImage();
            if (src.empty()) return makeJson({{"ok", false}, {"error", "当前没有图像"}}, 400);
            cv::Rect r(x, y, w, h);
            r &= cv::Rect(0, 0, src.cols, src.rows);
            if (r.width < 4 || r.height < 4) {
                return makeJson({{"ok", false}, {"error", "框选区域太小"}}, 400);
            }
            std::string err, id;
            if (!AssetStore::instance().add(name, group, src(r).clone(), err, id)) {
                return makeJson({{"ok", false}, {"error", err}}, 400);
            }
            return makeJson({{"ok", true}, {"id", id}, {"width", r.width}, {"height", r.height}});
        }

        if (path.rfind("/api/templates/", 0) == 0) {
            std::string rest = path.substr(std::string("/api/templates/").size());
            const std::string kThumb = "/thumb";
            const std::string kImage = "/image";
            if (method == http::verb::get && rest.size() > kImage.size() &&
                rest.compare(rest.size() - kImage.size(), kImage.size(), kImage) == 0) {
                std::string id = rest.substr(0, rest.size() - kImage.size());
                cv::Mat img = AssetStore::instance().image(id);
                if (img.empty()) return makeJson({{"ok", false}, {"error", "模板不存在"}}, 404);
                std::vector<uchar> buf;
                if (!cv::imencode(".png", img, buf)) {
                    return makeJson({{"ok", false}, {"error", "模板编码失败"}}, 500);
                }
                http::response<http::string_body> res{http::status::ok, 11};
                res.set(http::field::content_type, "image/png");
                res.set("Cache-Control", "max-age=30");
                res.body().assign(reinterpret_cast<const char*>(buf.data()), buf.size());
                res.keep_alive(false);
                return res;
            }
            if (method == http::verb::get && rest.size() > kThumb.size() &&
                rest.compare(rest.size() - kThumb.size(), kThumb.size(), kThumb) == 0) {
                std::string id = rest.substr(0, rest.size() - kThumb.size());
                cv::Mat img = AssetStore::instance().image(id);
                if (img.empty()) return makeJson({{"ok", false}, {"error", "模板不存在"}}, 404);
                double s = std::min(1.0, 160.0 / std::max(img.cols, img.rows));
                cv::Mat thumb;
                if (s < 1.0) cv::resize(img, thumb, cv::Size(), s, s, cv::INTER_AREA);
                else thumb = img;
                std::vector<uchar> buf;
                if (!cv::imencode(".png", thumb, buf)) {
                    return makeJson({{"ok", false}, {"error", "缩略图编码失败"}}, 500);
                }
                http::response<http::string_body> res{http::status::ok, 11};
                res.set(http::field::content_type, "image/png");
                res.set("Cache-Control", "max-age=30");
                res.body().assign(reinterpret_cast<const char*>(buf.data()), buf.size());
                res.keep_alive(false);
                return res;
            }
            if (method == http::verb::patch) {
                const json body = json::parse(req.body());
                std::string err;
                if (!AssetStore::instance().setMeta(rest, body.value("name", ""),
                                                    body.value("group", ""),
                                                    body.value("kind", ""), err)) {
                    return makeJson({{"ok", false}, {"error", err}}, 400);
                }
                return makeJson({{"ok", true}, {"asset", AssetStore::instance().meta(rest)}});
            }
            if (method == http::verb::delete_) {
                std::string err;
                if (!AssetStore::instance().remove(rest, err)) {
                    return makeJson({{"ok", false}, {"error", err}}, 400);
                }
                return makeJson({{"ok", true}});
            }
        }

        if (path.rfind("/api/", 0) == 0) {
            return makeJson({{"ok", false}, {"error", "接口不存在: " + path}}, 404);
        }
    } catch (const json::exception& e) {
        return makeJson({{"ok", false}, {"error", std::string("JSON 解析失败: ") + e.what()}}, 400);
    } catch (const std::exception& e) {
        return makeJson({{"ok", false}, {"error", std::string("服务异常: ") + e.what()}}, 500);
    }

    return serveStatic(path);
}
