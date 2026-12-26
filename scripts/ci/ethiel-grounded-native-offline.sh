#!/usr/bin/env bash
set -euo pipefail
mode=${1:?worker mode required}
shift
root=${RUNNER_TEMP:?runner temp required}/grounded-offline-code
image=ethiel-grounded-offline:local
if [[ $mode == build ]]; then
    mkdir -p "$root"
    cp --parents build/ethiel configs/ethiel-grounded-135m-native-{cpu,runtime}.json \
        scripts/fresh/{campaign,native_cpu,native_cpu_round}.py "$root"
    docker build --tag "$image" --file - "$root" <<'DOCKER'
FROM ubuntu:24.04
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 age libopenblas0-pthread libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /job
DOCKER
fi
safe=(--rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges --pids-limit 256
      --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m
      --env OMP_NUM_THREADS=2 --env OPENBLAS_NUM_THREADS=2 --env OMP_DYNAMIC=FALSE
      --mount "type=bind,src=$root,dst=/job,readonly")
if [[ $mode == build ]]; then
    docker run "${safe[@]}" "$image" python3 -B -c '
import os, socket, subprocess
assert [name for _,name in socket.if_nameindex()]==["lo"]
assert not any(os.getenv(k) for k in ("HF_TOKEN","GH_TOKEN","GITHUB_TOKEN"))
assert not os.path.exists("/job/.git") and not os.path.exists("/var/run/docker.sock")
subprocess.run(["./build/ethiel"],check=True,stdout=subprocess.DEVNULL)'
    exit
fi
[[ $mode == init || $mode == train || $mode == assemble ]]
mkdir -p offline-output
if [[ $mode == assemble ]]; then
    safe+=(--mount "type=bind,src=$PWD/results,dst=/results,readonly"
           --mount "type=bind,src=$RUNNER_TEMP/grounded.identity,dst=/identity,readonly")
    set -- --results /results --key /identity "$@"
fi
exec docker run "${safe[@]}" --mount "type=bind,src=$PWD/inputs,dst=/inputs,readonly" \
    --mount "type=bind,src=$PWD/offline-output,dst=/out" "$image" \
    python3 -B scripts/fresh/native_cpu_round.py "$mode" --inputs /inputs --out "/out/$mode" "$@"
