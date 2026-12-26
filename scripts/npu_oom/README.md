# A2 colocated Qwen3.5-35B-A3B EP diagnostics

Use a dedicated idle A2 node with eight devices, Docker, npu-smi, Python 3.8+ and a local quay.io/ascend/vime:main-a2 image. Set PSL to your absolute workspace under /data/data1. It must contain models/Qwen3.5-35B-A3B and datasets/dapo-math-17k/dapo-math-17k.jsonl. The data tree is mounted read-only except for modules and the new log directory. Override IMAGE to use a locally pinned image.

    export PSL=/data/data1/users/<your-workspace>
    bash scripts/npu_oom/run.sh check
    bash scripts/npu_oom/run.sh run

Use `restart` instead of `run` to retire previous runs of this checkout first, or `cleanup` to stop them without starting training. Both verify the local Ray ports and NPU process table. Only matching containers with private PID namespaces are stopped. Other jobs are left untouched.

The check starts a temporary container without Ray. The run starts its own Ray head on ports 6379 and 8265, uses the checked-out tree at /root/vime, and runs five rollouts with rollout EP, fused_tp, CPU optimizer overlap and step-level cache clearing. Use the printed OUTPUT directory for live or postmortem inspection.

    python3 scripts/npu_oom/report.py "$OUTPUT"

The report exits nonzero for partial traces. Inspect exit_code for Docker status and train.log for job status. The ranks directory has line-buffered JSONL files keyed by rank and PID. Correlate ns (Unix nanoseconds), PID and device with ascend, ray and npu-smi.log. The last begin event without its end narrows the active host call. Asynchronous device execution may report errors later. All memory values in JSON are bytes. Device used includes other processes, while allocated/reserved and their cumulative peaks describe the actor allocator. Samples do not synchronize, flush memory or reset counters. A native abort can leave the last line incomplete. This diagnostic path targets PP=1 and one step per rollout.
