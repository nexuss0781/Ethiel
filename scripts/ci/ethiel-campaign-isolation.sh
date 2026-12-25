#!/usr/bin/env bash
# The runner handles private checkpoint transfer; only this offline workload may optimize or score.
set -euo pipefail
mode=${1:?worker mode required}
root=${RUNNER_TEMP:?runner temp required}
image=ethiel-campaign-offline:local
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN GH_TOKEN GITHUB_TOKEN ETHIEL_135M_TRAINING_READ_TOKEN

if [[ $mode == build ]]; then
    bundle="$root/ethiel-offline-code"
    mkdir -p "$bundle"
    cp --parents build/ethiel configs/ethiel-135m-matrix-campaign.json configs/ethiel-135m-pilot-lock.json \
        configs/smollm2-shaped-135m-cpu.conf scripts/data/ethiel135_campaign.py scripts/data/ethiel135_matrix.py \
        scripts/data/ethiel135_preflight.py scripts/data/verify_pilot_masks.py "$bundle"
    docker build --tag "$image" --file - "$bundle" <<'DOCKER'
FROM ubuntu:24.04
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 age libopenblas0-pthread libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /job
DOCKER
fi

safe=(--rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges --pids-limit 256
      --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m
      --mount "type=bind,src=$root/ethiel-offline-code,dst=/job,readonly")

if [[ $mode == build ]]; then
    docker run "${safe[@]}" "$image" python3 -B -c '
import os, socket, subprocess
assert all(k not in os.environ for k in ("HF_TOKEN", "GH_TOKEN", "GITHUB_TOKEN", "ETHIEL_135M_TRAINING_READ_TOKEN"))
assert [name for _, name in socket.if_nameindex()] == ["lo"], "unexpected network interface"
assert not os.path.exists("/job/.git") and not os.path.exists("/var/run/docker.sock")
subprocess.run(["./build/ethiel"], check=True, stdout=subprocess.DEVNULL)
print("::notice::Offline optimizer container verified: no external interface, no credentials, no runner workspace or Docker socket.")'
    exit
fi

[[ $mode == train || $mode == report ]]
shift
mkdir -p offline-output
exec docker run "${safe[@]}" \
    --mount "type=bind,src=$PWD/inputs,dst=/inputs,readonly" \
    --mount "type=bind,src=$PWD/metadata/campaign.json,dst=/campaign.json,readonly" \
    --mount "type=bind,src=$PWD/offline-output,dst=/out" \
    "$image" python3 -B scripts/data/ethiel135_campaign.py "$mode" \
    --plan /campaign.json --inputs /inputs --scratch /out --out "/out/$mode" "$@"
