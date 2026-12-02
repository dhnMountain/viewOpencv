#pragma once
#include "geometry_tools.h"
#include "session.h"

#include <boost/asio/ip/tcp.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/websocket.hpp>

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace beast = boost::beast;
namespace http = beast::http;
namespace websocket = beast::websocket;
namespace net = boost::asio;
using tcp = net::ip::tcp;

struct WsClient {
    std::mutex m;
    websocket::stream<tcp::socket>* ws = nullptr;
    bool alive = true;
};

class WsHub {
public:
    void add(std::shared_ptr<WsClient> c);
    void remove(std::shared_ptr<WsClient> c);
    void broadcastBinary(const std::string& payload);
    void broadcastText(const std::string& text);
    std::size_t count();

private:
    std::mutex m_;
    std::vector<std::shared_ptr<WsClient>> clients_;
};

class Server {
public:
    Server(Session& session, WsHub& hub, std::string webRoot, std::string dataRoot);

    void run(unsigned short port);
    void pushFrame();   // 编码当前结果并通过 WS 广播

private:
    void handleConn(tcp::socket sock);
    http::response<http::string_body> route(const http::request<http::string_body>& req);
    http::response<http::string_body> serveStatic(const std::string& target);

    std::mutex pushMtx_;   // 串行化「编码 + 两次广播」，保证帧与 stats 成对下发
    Session& session_;
    WsHub& hub_;
    std::string webRoot_;
    std::string dataRoot_;
    geom::Tools geom_;
};

// 20 字节帧头 + JPEG 载荷
struct FrameHeader {
    uint32_t magic;     // "VNOD"
    uint32_t frameId;
    uint16_t width;
    uint16_t height;
    uint8_t  format;    // 1 = JPEG
    uint8_t  pad[3];
    uint32_t length;
};
static_assert(sizeof(FrameHeader) == 20, "FrameHeader must be 20 bytes");
