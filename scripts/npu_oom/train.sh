#!/usr/bin/env bash
# Inside the A2 image. Preserve the 2026-12-23 colocated EP failure's CLI.
set -eo pipefail
cd /root/vime
# vLLM Ascend bootstraps these paths relative to the engine working directory.
mkdir -p runtime/report runtime/config
for dir in runtime/report runtime/config; do
    probe=$(mktemp "$dir/.write-check.XXXXXXXX")
    unlink "$probe"
done
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
unset RAY_ADDRESS RAY_TMPDIR http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export PYTHONPATH="/root/vime:/root/Megatron-LM:/root/MegatronAdaptor:/root/TransformerEngineNPU:$PYTHONPATH"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_MODULES_CACHE="$HF_HOME/modules" HF_HUB_OFFLINE=1
export VIME_PLATFORM=npu VIME_ACCELERATOR=npu
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export CUDA_DEVICE_MAX_CONNECTIONS=1 HCCL_CONNECT_TIMEOUT=600
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050 HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export HCCL_BUFFSIZE=1024 HCCL_BUFFSIZE_EP=2048 TASK_QUEUE_ENABLE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_DISABLE_COMPILE_CACHE=1 HYDRA_FULL_ERROR=1 DISABLE_L2_CACHE=1
export VLLM_USE_AOT_COMPILE=0 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ASCEND_ENABLE_NZ=0
export VIME_NPU_TRACE_DIR="$OUT/ranks"
export ASCEND_PROCESS_LOG_PATH=/root/ascend/log

model="$HF_HOME/models/Qwen3.5-35B-A3B"
data="$HF_HOME/datasets/dapo-math-17k/dapo-math-17k.jsonl"
source scripts/models/qwen3.5-35B-A3B.sh
args=(
    --hf-checkpoint "$model" --load "$model" --ref-load "$model" --no-load-optim
    --rollout-batch-size 8 --n-samples-per-prompt 8 --rollout-max-response-len 8192
    --num-rollout 5 --prompt-data "$data" --rm-type deepscaler --rollout-shuffle --rollout-seed 42
    --global-batch-size 64 --input-key prompt --label-key label --apply-chat-template
    --rollout-temperature 1 --balance-data
    --tensor-model-parallel-size 2 --pipeline-model-parallel-size 1 --context-parallel-size 1
    --expert-model-parallel-size 8 --expert-tensor-parallel-size 1 --sequence-parallel
    --max-tokens-per-gpu 9216 --moe-token-dispatcher-type alltoall --use-dynamic-batch-size
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 --micro-batch-size 1
    --advantage-estimator grpo --kl-loss-coef 0.00 --kl-loss-type low_var_kl
    --entropy-coef 0.00 --eps-clip 0.2 --eps-clip-high 0.28 --seed 42
    --optimizer adam --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98
    --lr 1e-6 --lr-decay-style constant --optimizer-cpu-offload
    --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer
    --rollout-num-gpus-per-engine 4 --vllm-max-model-len 10240
    --vllm-additional-config '{"weight_nz_mode":0}' --vllm-enable-sleep-mode
    --vllm-gpu-memory-utilization 0.7 --vllm-cudagraph-capture-sizes 1 2 4 8 {16..256..8}
    --vllm-enable-expert-parallel --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32
    --attention-backend flash --use-flash-attn --no-gradient-accumulation-fusion
    --attention-dropout 0.0 --hidden-dropout 0.0 --loss-mask-type qwen3_5 --qwen-gdn-implementation fused_tp
    --colocate --clear-memory-per-step --actor-num-gpus-per-node 8 --rollout-num-gpus 8
    --train-backend megatron --actor-num-nodes 1
)
printf '%q ' python3 train.py "${MODEL_ARGS[@]}" "${args[@]}" > "$OUT/command.txt"
printf '\n' >> "$OUT/command.txt"
python3 -m pip list --format=freeze > "$OUT/packages.txt"
python3 - "$model" "$data" <<'PY'
import json
import sys
from pathlib import Path
import vime
import torch
import vime.backends.megatron_utils
from vime.utils import npu_trace
from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer
from megatron.core.pipeline_parallel import schedules

print("VIME:", vime.__file__, "Megatron:", schedules.__file__)
print("Trace:", npu_trace.__file__)
if Path(vime.__file__).resolve().parent != Path("/root/vime/vime"):
    raise RuntimeError("Unexpected VIME installation")
if torch.npu.device_count() != 8:
    raise RuntimeError("Expected 8 visible NPUs")
for name in ("mem_get_info", "memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved"):
    if not callable(getattr(torch.npu, name, None)):
        raise RuntimeError(f"Missing torch.npu.{name}")
for fn in (HybridDeviceOptimizer._set_sub_optimizer_grads, schedules.forward_step, schedules.backward_step):
    print("Trace target:", fn.__qualname__)
model = Path(sys.argv[1])
shards = set(json.loads((model / "model.safetensors.index.json").read_text())["weight_map"].values())
if not shards:
    raise ValueError("No model shards")
for path in [Path(sys.argv[2]), model / "config.json", model / "tokenizer_config.json", *(model / s for s in shards)]:
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(path)
PY
if [[ $1 == check ]]; then exit 0; fi
ray start --head --num-gpus 0 --resources '{"NPU":8}' \
    --node-ip-address 127.0.0.1 --dashboard-host 127.0.0.1 \
    --dashboard-port 8265 --port 6379 --disable-usage-stats
ray job submit --address=http://127.0.0.1:8265 -- python3 train.py "${MODEL_ARGS[@]}" "${args[@]}"
