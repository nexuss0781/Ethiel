#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
work=${1:?provide a writable cache directory}
mkdir -p "$work"
cd "$work"
archive=llama-b13710-bin-ubuntu-x64.tar.gz
curl -fsSL --retry 3 -o "$archive" "https://github.com/ggml-org/llama.cpp/releases/download/b13710/$archive"
echo "6ba5cdcfdaba4168a839c376a87619314eaa0fa2722d8e2653572556d8387c1c  $archive" | sha256sum -c -
tar xzf "$archive" --no-same-owner
while read -r repo rev file sha; do
  curl -fsSL --retry 3 -o "$file" "https://huggingface.co/$repo/resolve/$rev/$file"
  echo "$sha  $file" | sha256sum -c -
done < <(python3 - "$root" <<'PY'
import json,sys
from pathlib import Path
j=json.loads((Path(sys.argv[1])/'configs/smollm2-shaped-english-eval.json').read_text())['tasks']['mt_bench']['judge']
for f,h in j['files'].items(): print(j['repo'], j['revision'], f, h)
PY
)
server=$(find . -name llama-server -type f -perm -u+x -print -quit)
exec "$server" --model qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf --alias ethiel-eval-judge \
  --host 127.0.0.1 --port 8180 --ctx-size 8192 --n-gpu-layers 0 --threads "${EVAL_THREADS:-4}" --parallel 1 --no-webui
