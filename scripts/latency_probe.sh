#!/usr/bin/env bash
# times N sequential chat completions against the configured endpoint
set -euo pipefail
N="${1:-10}"
START=$(date +%s.%N)
for ((i=0;i<N;i++)); do
  curl -s -m 60 -o /dev/null http://localhost:11434/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen2.5:0.5b-instruct","messages":[{"role":"user","content":"briefly: what is the refund policy for online orders?"}],"max_tokens":128,"stream":false}'
done
END=$(date +%s.%N)
echo "avg ms per call: $(echo "($END - $START) * 1000 / $N" | bc -l)"
