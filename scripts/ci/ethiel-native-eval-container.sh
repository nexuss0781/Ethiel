#!/usr/bin/env bash
# Private input transfer is host-side. The native model sees just weights and stdin, with no network.
set -euo pipefail
mode=${1:?mode required}
image=ethiel-native-base-eval:local
root=${RUNNER_TEMP:?runner workspace required}/native-base-eval
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN GH_TOKEN GITHUB_TOKEN
if [[ $mode == build ]]; then
    mkdir -p "$root"
    install -m 755 build/ethiel "$root/ethiel"
    docker build --tag "$image" --file - "$root" <<'DOCKER'
FROM ubuntu:24.04
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends libopenblas0-pthread libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
DOCKER
    exit
fi
inputs=${2:?private input path required}
safe=(--rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges --pids-limit 256
      --user "$(id -u):$(id -g)" --mount "type=bind,src=$root,dst=/native,readonly"
      --mount "type=bind,src=$inputs,dst=/inputs,readonly" --env OPENBLAS_NUM_THREADS=4 --env OMP_NUM_THREADS=4)
if [[ $mode == wire ]]; then
    exec docker run -i "${safe[@]}" "$image" /native/ethiel base-bench --threads 4 \
        --tokenizer /inputs/tokenizer.ethtok --checkpoint /inputs/model.ethckpt
fi
[[ $mode == prose && ($3 == model.ethckpt || $3 == round1.ethckpt) ]]
exec docker run "${safe[@]}" "$image" /native/ethiel eval --threads 4 --tokenizer /inputs/tokenizer.ethtok \
    --checkpoint "/inputs/$3" --data /inputs/validation.ethdata
