#include "http_server.h"

#include "engine/ops.h"
#include "probe.h"
#include "system.h"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <thread>

namespace fs = std::filesystem;

// ---------------- 工具 ----------------
static std::string mimeOf(const std::string& path) {
    auto pos = path.rfind('.');
    std::string ext = (pos == std::string::npos) ? "" : path.substr(pos);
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

static std::string queryValue(const std::string& query, const std::string& key) {
    std::string k = key + "=";
    auto pos = query.find(k);
    if (pos == std::string::npos) return {};
    pos += k.size();
    auto end = query.find('&', pos);
    return query.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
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

static bool hasNonAscii(const std::string& s) {
    for (unsigned char c : s)
        if (c >= 0x80) return true;
    return false;
}

static cv::Mat decodeImage(const std::string& bytes) {    if (bytes.empty()) return {};
    std::vector<uchar> buf(bytes.begin(), bytes.end());
    cv::Mat m = cv::imdecode(buf, cv::IMREAD_UNCHANGED);
    if (!m.empty() && m.channels() == 4) cv::cvtColor(m, m, cv::COLOR_BGRA2BGR);
    return m;
}

static http::response<http::string_body> makeJson(const json& j, unsigned status = 200) {
    http::response<http::string_body> res{static_cast<http::status>(status), 11};
    res.set(http::field::content_type, "application/json; charset=utf-8");
    res.set("Access-Control-Allow-Origin", "*");
    res.set("Access-Control-Allow-Methods", "GET, PUT, POST, PATCH, DELETE, OPTIONS");
    res.set("Access-Control-Allow-Headers", "content-type");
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
    tcp::acceptor acceptor{ioc, tcp::endpoint{tcp::v4(), port}};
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
        websocket::stream<tcp::socket> ws(std::move(sock));
        ws.accept(req, ec);
        if (ec) return;

        auto client = std::make_shared<WsClient>();
        client->ws = &ws;
        hub_.add(client);
        pushFrame();   // 连上先推一帧

        while (true) {
            beast::flat_buffer b;
            ws.read(b, ec);
            if (ec) break;
        }
        {
            std::lock_guard<std::mutex> lk(client->m);
            client->alive = false;
            client->ws = nullptr;
        }
        hub_.remove(client);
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
        http::response<http::string_body> res{http::status::no_content, 11};
        res.set("Access-Control-Allow-Origin", "*");
        res.set("Access-Control-Allow-Methods", "GET, PUT, POST, PATCH, DELETE, OPTIONS");
        res.set("Access-Control-Allow-Headers", "content-type");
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

        // ---- 模板库 ----
        if (path == "/api/templates" && method == http::verb::get) {
            return makeJson(AssetStore::instance().list());
        }

        if (path == "/api/templates" && method == http::verb::post) {
            std::string name = queryValue(query, "name");
            std::string group = queryValue(query, "group");
            cv::Mat img = decodeImage(req.body());
            if (img.empty()) return makeJson({{"ok", false}, {"error", "模板图像无效"}}, 400);
            std::string err, id;
            if (!AssetStore::instance().add(name, group, img, err, id)) {
                return makeJson({{"ok", false}, {"error", err}}, 400);
            }
            return makeJson({{"ok", true}, {"id", id}, {"width", img.cols}, {"height", img.rows}});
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
