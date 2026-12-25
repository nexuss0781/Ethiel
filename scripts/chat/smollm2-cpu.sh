#!/usr/bin/env bash
# Run the pinned SmolLM2 reference locally. No API keys or hosted inference.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cache=${ETHIEL_CHAT_CACHE:-"$root/run/smollm2-cpu"}
tag=b13710
runtime="llama-${tag}-bin-ubuntu-x64.tar.gz"
runtime_sha=6ba5cdcfdaba4168a839c376a87619314eaa0fa2722d8e2653572556d8387c1c
variant=${ETHIEL_CHAT_VARIANT:-360m}
case "$variant" in
  135m)
    size=135M; quant=Q8_0; model_revision=09816acd5d99df7be770d85ea30822623dab342c
    model_sha=5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83 ;;
  360m)
    size=360M; quant=Q8_0; model_revision=7be6f65f1db715fe5dc5a4634c0d459b4eed42ec
    model_sha=c004ac34cce45e03e4452bca472535bc371fcb0d07ae560bba2c57ce4a284b7b ;;
  1.7b)
    size=1.7B; quant=Q5_K_M; model_revision=1f03464768bfcc0319fc50da8ff5fb20b6417ba2
    model_sha=401022fb56129a2906165e92afd816c70fa91063aecf490701f097c0fb0264e0 ;;
  *) printf 'ETHIEL_CHAT_VARIANT must be 135m, 360m, or 1.7b.\n' >&2; exit 2 ;;
esac
upstream="SmolLM2-$size-Instruct"
model="$upstream-$quant.gguf"
host=${ETHIEL_CHAT_HOST:-127.0.0.1}
port=${ETHIEL_CHAT_PORT:-8080}
threads=${ETHIEL_CHAT_THREADS:-2}
ctx=${ETHIEL_CHAT_CONTEXT:-2048}
mode=${1:-serve}
if (( $# > 1 )) || [[ $mode != serve && $mode != setup ]]; then
  printf 'Usage: %s [setup|serve]\n' "$0" >&2; exit 2
fi
if ! [[ $port =~ ^[0-9]{1,5}$ && $threads =~ ^[0-9]{1,2}$ && $ctx =~ ^[0-9]{3,4}$ ]] ||
   (( 10#$port < 1 || 10#$port > 65535 || 10#$threads < 1 || 10#$ctx < 512 || 10#$ctx > 8192 )); then
  printf 'Invalid port, CPU thread count, or context (512–8192 tokens).\n' >&2; exit 2
fi
mkdir -p -- "$cache"
cache=$(cd -- "$cache" && pwd)
scratch=$(mktemp -d "$cache/.setup.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
valid() { [[ -f $2 ]] && printf '%s  %s\n' "$1" "$2" | sha256sum --status --check; }
checked_download() {
  local url=$1 dest=$2 sha=$3
  if valid "$sha" "$dest"; then return; fi
  if [[ ${ETHIEL_CHAT_OFFLINE:-0} == 1 ]]; then
    printf 'Missing or invalid cached artifact: %s\n' "$dest" >&2; return 1
  fi
  curl --fail --location --silent --show-error --retry 2 --retry-delay 1 --connect-timeout 10 --max-time 180 \
    --output "$scratch/blob" "$url"
  if ! valid "$sha" "$scratch/blob"; then printf 'SHA-256 mismatch: %s\n' "$dest" >&2; return 1; fi
  mv -f -- "$scratch/blob" "$dest"
}
server=${ETHIEL_LLAMA_SERVER:-}
if [[ -z $server ]]; then
  if [[ $(uname -s)/$(uname -m) != Linux/x86_64 ]]; then
    printf 'Set ETHIEL_LLAMA_SERVER to a compatible CPU-only llama-server on this platform.\n' >&2; exit 2
  fi
  checked_download "https://github.com/ggml-org/llama.cpp/releases/download/$tag/$runtime" "$cache/$runtime" "$runtime_sha"
  packed="$cache/$tag-$runtime_sha"
  if [[ ! -d $packed ]]; then
    mkdir -- "$scratch/runtime"
    tar -xzf "$cache/$runtime" -C "$scratch/runtime" --no-same-owner
    mv -T -- "$scratch/runtime" "$packed" || [[ -d $packed ]]
  fi
  server=$(find "$packed" -type f -name llama-server -perm -u+x -print -quit)
fi
if [[ ! -x $server || -d $server ]]; then printf 'The llama-server executable is unavailable.\n' >&2; exit 1; fi
checked_download "https://huggingface.co/bartowski/$upstream-GGUF/resolve/$model_revision/$model" "$cache/$model" "$model_sha"
if [[ $mode == setup ]]; then printf 'Verified GGUF: %s\nCPU runtime: %s\n' "$cache/$model" "$server"; exit 0; fi
if [[ $host != 127.0.0.1 && $host != localhost && $host != ::1 ]]; then
  printf 'Warning: this is an unauthenticated local demo. Only expose it behind trusted access controls.\n' >&2
fi
rm -rf -- "$scratch"
trap - EXIT
# Use the model's embedded role template. Keep requests and generated text local.
exec "$server" --model "$cache/$model" --alias "ethiel-smollm2-$variant" --host "$host" --port "$port" \
  --n-gpu-layers 0 --threads "$threads" --ctx-size "$ctx" --parallel 1 --n-predict 192 --jinja --path "$root/scripts/chat/web"
