// Warmstart - minimal HTTP/1.1 server used for the API and dashboard.
// POSIX sockets; small, dependency-free.
#pragma once

#include <functional>
#include <map>
#include <string>

namespace warmstart {

struct HttpRequest {
  std::string method;
  std::string path;        // without query string
  std::string query;
  std::map<std::string, std::string> headers;
  std::string body;
};

struct HttpResponse {
  int status = 200;
  std::string content_type = "application/json";
  std::string body;
};

using HttpHandler = std::function<HttpResponse(const HttpRequest&)>;

// Binds and listens; call serve() to accept connections on a worker thread
// pool (thread-per-connection). port 0 picks an ephemeral port.
class HttpServer {
 public:
  HttpServer();
  ~HttpServer();

  bool listen(int port);
  int port() const { return port_; }

  void set_handler(HttpHandler handler) { handler_ = std::move(handler); }

  // Blocking accept loop (call from a thread). Returns when stop() is called
  // or the listener fails.
  void serve();

  void stop();

 private:
  void handle_connection(int fd);

  int listen_fd_ = -1;
  int port_ = 0;
  HttpHandler handler_;
};

}  // namespace warmstart
