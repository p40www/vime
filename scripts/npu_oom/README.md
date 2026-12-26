# A2 colocated Qwen3.5-35B-A3B EP diagnostics

Use a dedicated idle A2 node with eight devices, Docker, npu-smi, Python 3.8+ and a local quay.io/ascend/vime:main-a2 image. Set PSL to your absolute workspace under /data/data1. It must contain models/Qwen3.5-35B-A3B and datasets/dapo-math-17k/dapo-math-17k.jsonl. The data tree is mounted read-only except for modules and the new log directory. Override IMAGE to use a locally pinned image.

    export PSL=/data/data1/users/<your-workspace>
    bash scripts/npu_oom/run.sh check
    bash scripts/npu_oom/run.sh run

Training uses Docker init and keeps the container named `vime-35b-ep-oom` after exit. Inspect it before the next restart.

    docker inspect --format '{{json .State}}' vime-35b-ep-oom
    docker logs --tail 100 vime-35b-ep-oom
    bash scripts/npu_oom/run.sh restart

Use `cleanup` to retire a run without starting training. Both commands archive Docker state and logs in the original output directory, stop any running Ray job inside the matching container, and verify the local Ray ports and NPU process table before removing the stopped container. Only the matching checkout and private PID namespace qualify. Inspect `docker-exit.json` and `docker-exit.log` afterwards. Running jobs also get a pre-stop snapshot. The temporary preflight container still uses automatic removal.

The check starts a temporary container without Ray. The run starts its own Ray head on ports 6379 and 8265, uses the checked-out tree at /root/vime, and runs five rollouts with rollout EP, fused_tp, CPU optimizer overlap and step-level cache clearing. Use the printed OUTPUT directory for live or postmortem inspection.

    python3 scripts/npu_oom/report.py "$OUTPUT"

During training, compare the Megatron output cast, logits layout and temperature,
log-probability cast, softmax normalization, in-place exponentiation and normalization,
and entropy multiplication and reduction. A missing Megatron cast helper produces
`model.cast_hook_unavailable`. The `fp32_bytes` field estimates one dense FP32 tensor
of the input shape. It is not an allocation counter. A cast or layout conversion
can reuse its input. Compare adjacent allocator samples and the device error log.

The report exits nonzero for partial traces. Inspect exit_code for Docker status and train.log for job status. The ranks directory has line-buffered JSONL files keyed by rank and PID. Correlate ns (Unix nanoseconds), PID and device with ascend, ray and npu-smi.log. The last begin event without its end narrows the active host call. Asynchronous device execution may report errors later. All memory values in JSON are bytes. Device used includes other processes, while allocated/reserved and their cumulative peaks describe the actor allocator. Samples do not synchronize, flush memory or reset counters. A native abort can leave the last line incomplete. This diagnostic path targets PP=1 and one step per rollout.
