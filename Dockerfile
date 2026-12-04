FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
      cmake g++ libcurl4-openssl-dev ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWARMSTART_BUILD_TESTS=OFF \
    && cmake --build build -j $(nproc) --target warmstart warmstart-bench

# Ollama endpoint is provided via the config file (see /etc/warmstart).
RUN mkdir -p /etc/warmstart && cat > /etc/warmstart/config.json <<'JSON'
{
  "embedding": { "provider": "hashed_ngram", "dim": 512 },
  "storage":   { "backend": "file", "path": "/var/lib/warmstart/store", "max_entries": 100000 },
  "server":    { "port": 8125, "static_dir": "/src/demo/dashboard" },
  "llm":       { "base_url": "http://host.docker.internal:11434/v1", "model": "qwen2.5:0.5b-instruct", "timeout_ms": 120000 },
  "policy":    { "semantic_threshold": 0.80, "content_guard": true, "ttl_ms": 86400000 }
}
JSON

VOLUME /var/lib/warmstart
EXPOSE 8125
CMD ["/src/build/warmstart", "serve", "--config", "/etc/warmstart/config.json"]
