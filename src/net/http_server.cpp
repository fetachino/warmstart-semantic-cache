#include "net/http_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cctype>
#include <cstring>
#include <sstream>
#include <thread>

namespace warmstart {

HttpServer::HttpServer() = default;

HttpServer::~HttpServer() { stop(); }

bool HttpServer::listen(int port) {
  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) return false;

  int one = 1;
  setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }
  if (::listen(listen_fd_, 64) < 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }
  socklen_t len = sizeof(addr);
  getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len);
  port_ = ntohs(addr.sin_port);
  return true;
}

void HttpServer::serve() {
  while (true) {
    sockaddr_in peer{};
    socklen_t len = sizeof(peer);
    int fd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &len);
    if (fd < 0) break;  // stop() closed the listener
    std::thread(&HttpServer::handle_connection, this, fd).detach();
  }
}

void HttpServer::stop() {
  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
}

void HttpServer::handle_connection(int fd) {
  // Read headers + body.
  std::string raw;
  char buf[8192];
  std::size_t header_end = std::string::npos;
  std::size_t content_length = 0;

  while (header_end == std::string::npos && raw.size() < 1 << 20) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    raw.append(buf, static_cast<std::size_t>(n));
    header_end = raw.find("\r\n\r\n");
  }

  HttpRequest req;
  if (header_end != std::string::npos) {
    std::istringstream head(raw.substr(0, header_end));
    std::string line;
    if (std::getline(head, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      std::istringstream rl(line);
      rl >> req.method;
      std::string target;
      rl >> target;
      auto qpos = target.find('?');
      if (qpos != std::string::npos) {
        req.query = target.substr(qpos + 1);
        req.path = target.substr(0, qpos);
      } else {
        req.path = target;
      }
    }
    while (std::getline(head, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      auto cpos = line.find(':');
      if (cpos == std::string::npos) continue;
      std::string name = line.substr(0, cpos);
      std::string value = line.substr(cpos + 1);
      if (!value.empty() && value.front() == ' ') value.erase(0, 1);
      for (auto& c : name) c = static_cast<char>(std::tolower(c));
      req.headers[name] = value;
    }
    auto cl = req.headers.find("content-length");
    if (cl != req.headers.end()) content_length = static_cast<std::size_t>(std::stoul(cl->second));
    std::size_t body_have = raw.size() - (header_end + 4);
    while (body_have < content_length) {
      ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
      if (n <= 0) break;
      raw.append(buf, static_cast<std::size_t>(n));
      body_have += static_cast<std::size_t>(n);
    }
    req.body = raw.substr(header_end + 4, content_length);
  }

  HttpResponse resp;
  if (handler_) {
    try {
      resp = handler_(req);
    } catch (const std::exception& e) {
      resp.status = 500;
      resp.body = std::string("{\"error\":\"") + e.what() + "\"}";
    }
  } else {
    resp.status = 404;
    resp.body = "{\"error\":\"no handler\"}";
  }

  const char* status_text = resp.status == 200 ? "OK"
                            : resp.status == 404 ? "Not Found"
                            : resp.status == 400 ? "Bad Request"
                            : "Error";
  std::ostringstream out;
  out << "HTTP/1.1 " << resp.status << " " << status_text << "\r\n"
      << "Content-Type: " << resp.content_type << "\r\n"
      << "Content-Length: " << resp.body.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << resp.body;
  std::string data = out.str();
  ::send(fd, data.data(), data.size(), 0);
  ::close(fd);
}

}  // namespace warmstart
