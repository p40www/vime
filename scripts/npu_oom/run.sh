#!/usr/bin/env bash
# From the diagnostic checkout on an idle, dedicated 8-NPU A2 host.
set -euo pipefail
mode=${1:-check}
case "$mode" in
    check|run|restart|cleanup) ;;
    *) echo 'Usage: bash scripts/npu_oom/run.sh check|run|restart|cleanup'; exit 2 ;;
esac
cd "$(dirname "$0")/../.."
repo=$(pwd -P)
home=${PSL:?Set PSL to the absolute workspace containing models and datasets}
[[ $home == /data/data1/* && -d $home ]] || { echo "Expected an existing workspace below /data/data1"; exit 2; }
image=${IMAGE:-quay.io/ascend/vime:main-a2}
if [[ $mode == cleanup ]]; then
    exec python3 scripts/npu_oom/cleanup.py "$repo" "$home"
fi
id=$(docker image inspect --format '{{.Id}}' "$image")
sha=$(git rev-parse HEAD)
if ! git diff --quiet HEAD -- vime vime_plugins scripts train.py; then
    echo "Use the clean diagnostic branch so the recorded SHA matches the code."
    exit 1
fi
if [[ $mode == restart ]]; then
    python3 scripts/npu_oom/cleanup.py "$repo" "$home"
    mode=run
fi
mkdir -p "$home/logs" "$home/modules"
out=$(mktemp -d "$home/logs/35b_ep_${sha:0:8}_${mode}_XXXXXXXX")
echo "OUTPUT=$out"
# Pre-create the mount point in the read-only source tree. Each run has its own reports.
mkdir -p "$repo/runtime" "$out"/{ranks,ray,ascend,runtime}
printf 'commit=%s\nimage=%s\nid=%s\n' "$sha" "$image" "$id" > "$out/version.txt"
npu-smi info | tee "$out/before.txt"
devices=()
for n in {0..7} _manager; do devices+=(--device="/dev/davinci$n"); done
if [[ $mode == run ]]; then
    for port in 6379 8265; do
        if (: >/dev/tcp/127.0.0.1/"$port") 2>/dev/null; then
            echo "Port $port occupied. Existing service left running."
            exit 1
        fi
    done
    (
        while true; do
            date -Ins
            timeout 10 npu-smi info || echo 'npu-smi failed'
            sleep 1
        done
    ) > "$out/npu-smi.log" 2>&1 &
    sampler=$!
    trap 'kill "$sampler" 2>/dev/null || true' EXIT
fi

container=vime-35b-ep-oom
options=(--init --pull=never)
if [[ $mode == check ]]; then
    container="vime-$(basename "$out")"
    options+=(--rm)
fi
echo "CONTAINER=$container"
echo "$container" > "$out/container.txt"
rc=0
docker run "${options[@]}" --name "$container" \
    --network host --shm-size=1024g --ulimit memlock=-1:-1 \
    "${devices[@]}" --device=/dev/hisi_hdc --device=/dev/devmm_svm \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
    -v /data/data1:/data/data1:ro -v "$home/modules:$home/modules" -v "$out:$out" \
    -v "$repo:/root/vime:ro" -v "$out/runtime:/root/vime/runtime:rw" -w /root/vime \
    -v "$out/ray:/tmp/ray" -v "$out/ascend:/root/ascend/log" \
    -e HF_HOME="$home" -e OUT="$out" \
    "$id" bash scripts/npu_oom/train.sh "$mode" 2>&1 | tee "$out/train.log" || rc=$?
echo "$rc" > "$out/exit_code"
echo "OUTPUT=$out"
if [[ $mode == run ]]; then
    python3 scripts/npu_oom/report.py "$out" | tee "$out/summary.txt" || {
        if (( rc == 0 )); then rc=1; fi
    }
fi
exit "$rc"
