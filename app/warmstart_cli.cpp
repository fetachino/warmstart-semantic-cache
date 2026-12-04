// Warmstart CLI entry point.
#include <cstdio>
#include <cstring>
#include <string>

namespace warmstart {
int run_serve(int argc, char** argv);
int run_demo(int argc, char** argv);
}  // namespace warmstart

void print_usage() {
  std::fprintf(stderr,
               "warmstart - semantic response cache and inference optimization layer\n"
               "\n"
               "Usage:\n"
               "  warmstart serve --config <config.json> [--port N]\n"
               "  warmstart demo  --config <config.json>\n"
               "  warmstart version\n");
}

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage();
    return 2;
  }
  std::string cmd = argv[1];
  if (cmd == "version") {
    std::printf("warmstart 0.1.0\n");
    return 0;
  }
  if (cmd == "serve") {
#ifdef WARMSTART_WITH_SERVER
    return warmstart::run_serve(argc - 1, argv + 1);
#else
    std::fprintf(stderr, "server support not built\n");
    return 2;
#endif
  }
  if (cmd == "demo") {
    return warmstart::run_demo(argc - 1, argv + 1);
  }
  print_usage();
  return 2;
}
