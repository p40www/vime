"""Simulated performance-guard runs used by the demo pipeline.

The real test scripts call :func:`run_simulated_case` instead of training when
``PERF_SIM=1`` (or ``DEMO_MODE`` is set): it fabricates a vime-format log for
the requested case, judges it against a synthetic per-case baseline through the
same ``perf_utils`` code path, renders the chart and posts the annotations.

Environment:
    PERF_SIM=1            enable simulation (checked by the test scripts)
    DEMO_MODE=PASS|FAIL   scenario (default: PASS); FAIL simulates +20% slowdown
    DEMO_STEPS=100        number of synthetic steps
    PERF_OUT_DIR=perf_output   output directory
"""

import json
import os
import random
from pathlib import Path

import perf_utils as pc

REPO_ROOT = Path(__file__).resolve().parents[2]

# Rough size profiles so the model cases report different magnitudes.
CASE_SCALE = {
    "qwen3_4B": 1.0,
    "qwen3_30B_A3B": 3.2,
    "qwen3_5_35B_A3B": 6.2,
}


def _generate(case, seed, steps, scale=1.0):
    k = CASE_SCALE.get(case, 1.0)
    rng = random.Random(seed)
    out = {name: [] for name in pc.METRICS_BY_NAME}
    for i in range(steps):
        step_time = (243 - 0.55 * i) * k * scale + rng.uniform(-4, 4) * k ** 0.5
        rollout = (101 - 0.22 * i) * k + rng.uniform(-2, 2) * k ** 0.5
        out["step_time"].append(step_time)
        out["rollout_time"].append(rollout)
        out["train_time"].append(step_time - rollout)
        out["update_weights_time"].append(
            9.0 * k * scale + rng.uniform(-0.5, 0.5) * k ** 0.5
        )
        out["tokens_per_gpu_per_sec"].append(
            1300 / (k * scale) + rng.uniform(-25, 25) / k
        )
        out["actor_train_tok_per_s"].append(
            4100 / (k * scale) + rng.uniform(-80, 80) / k
        )
        out["abs_diff"].append(0.0108 + rng.uniform(-0.0012, 0.0012))
        out["raw_reward"].append(0.09 + 0.0074 * i + rng.uniform(-0.02, 0.02))
        out["response_len"].append(1500 + rng.uniform(-40, 40))
        out["kl"].append(abs(0.0021 + rng.uniform(-0.0006, 0.0006)))
        out["entropy"].append(0.35 - 0.0004 * i + rng.uniform(-0.008, 0.008))
    return out


def _write_log(metrics, path):
    """Mimic the vime per-step log lines that the parser expects.

    Written line by line (buffering=1) so a large log is streamed to disk the
    way a real training process produces it, instead of one huge burst.
    """
    steps = len(metrics["step_time"])
    with open(path, "w", buffering=1) as f:
        for i in range(steps):
            ts = f"2026-11-19 03:{i // 60:02d}:{i % 60:02d}"
            f.write(
                f"(MegatronTrainRayActor pid=221775) [{ts}] memory_utils.py:79 - "
                f"[Rank 0] Memory-Usage after update_weights: {{'total_GB': 61.28, "
                f"'free_GB': {36.77 + (i % 7) * 0.13:.2f}, 'used_GB': 24.51}}\n"
            )
            f.write(
                f"(VLLMEngine pid=49976) INFO: 10.0.1.87:33282 - "
                f"\"POST /update_weights HTTP/1.1\" 200 OK\n"
            )
            f.write(
                f"(RolloutManager pid=2) [{ts}] rollout_metrics.py:120 - rollout {i}: "
                f"generated {128} samples, avg_len={1500 + (i % 11) * 3}, "
                f"max_len={4096 + (i % 5) * 8}\n"
            )
            f.write(
                f"\x1b[32m(ServingCluster pid=48131) [{ts}] health_monitor.py:67 - "
                f"RolloutHealthMonitor check ok\x1b[0m\n"
            )
            f.write(
                f"(MegatronTrainRayActor pid=221775) [{ts}] timer.py:29 - "
                f"Timer actor_train start\n"
            )
            f.write(
                f"(RolloutManager pid=2) [{ts}] scheduler.py:1903 - running: "
                f"{96 - (i % 13)} reqs, waiting: {4 + (i % 9)}, kv_cache: "
                f"{0.61 + (i % 5) * 0.01:.2f}\n"
            )
            f.write(
                f"(MegatronTrainRayActor pid=1) [t] train_metric_utils.py:135 - "
                f"rollout {i}: {{'rollout/raw_reward': {metrics['raw_reward'][i]:.6f}, "
                f"'response_len/mean': {metrics['response_len'][i]:.3f}, "
                f"'rollout/entropy': {metrics['entropy'][i]:.6f}, "
                f"'rollout/truncated': 0.9}}\n"
            )
            f.write(
                f"(MegatronTrainRayActor pid=1) [t] model.py:979 - step {i}: "
                f"{{'train/train_rollout_logprob_abs_diff': {metrics['abs_diff'][i]:.6f}, "
                f"'train/kl_loss': {metrics['kl'][i]:.6f}, "
                f"'train/grad_norm': 0.09}}\n"
            )
            f.write(
                f"(MegatronTrainRayActor pid=1) [t] train_metric_utils.py:404 - "
                f"perf {i}: {{'perf/train_time': {metrics['train_time'][i]:.3f}, "
                f"'perf/update_weights_time': {metrics['update_weights_time'][i]:.3f}, "
                f"'perf/actor_train_tok_per_s': {metrics['actor_train_tok_per_s'][i]:.3f}, "
                f"'perf/step_time': {metrics['step_time'][i]:.3f}}}\n"
            )
            f.write(
                f"(RolloutManager pid=2) [t] rollout_metrics.py:280 - perf {i}: "
                f"{{'perf/rollout_time': {metrics['rollout_time'][i]:.3f}, "
                f"'perf/tokens_per_gpu_per_sec': {metrics['tokens_per_gpu_per_sec'][i]:.3f}}}\n"
            )
            f.write(
                f"(MegatronTrainRayActor pid=221775) [{ts}] timer.py:36 - "
                f"Timer actor_train end (elapsed: {metrics['train_time'][i]:.1f}s)\n"
            )


def run_simulated_case(case: str) -> int:
    """Fabricate a run for ``case``, judge it against its simulated baseline."""
    mode = os.environ.get("DEMO_MODE", "PASS").upper()
    steps = int(os.environ.get("DEMO_STEPS", "100"))
    out_dir = Path(os.environ.get("PERF_OUT_DIR", REPO_ROOT / "perf_output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"perf_{case}.log"
    png_path = out_dir / f"perf_{case}.png"
    json_path = out_dir / f"perf_{case}.json"

    base_log = os.environ.get("PERF_BASELINE_LOG")
    new_log = os.environ.get("PERF_NEW_LOG")
    if not (base_log and new_log):
        # Fallback: PERF_LOG_DIR/<stem>-old.log and -new.log
        log_dir = os.environ.get("PERF_LOG_DIR")
        stems = {"qwen3_4B": "qwen3-4B",
                 "qwen3_30B_A3B": "qwen3-30B",
                 "qwen3_5_35B_A3B": "qwen3-35B"}
        stem = stems.get(case)
        if log_dir and stem:
            base_log = os.path.join(log_dir, f"{stem}-old.log")
            new_log = os.path.join(log_dir, f"{stem}-new.log")
    use_real = bool(base_log and new_log and os.path.exists(base_log)
                    and os.path.exists(new_log))
    source = "real" if use_real else "simulated"
    print(f"[sim] source={source} case={case}", flush=True)

    if use_real:
        baseline = {"case": case, "source": "real",
                    "curves": pc.parse_metrics(base_log)}
        print(f"[sim] real baseline={base_log}", flush=True)
        print(f"[sim] real candidate={new_log}", flush=True)
    else:
        scale = 1.20 if mode == "FAIL" else 1.00
        baseline_metrics = _generate(case, seed=1, steps=steps, scale=1.00)
        run_metrics = _generate(case, seed=7, steps=steps, scale=scale)
        _write_log(run_metrics, log_path)
        baseline = {
            "case": case,
            "source": "simulated",
            "curves": {k: [round(v, 4) for v in vals]
                       for k, vals in baseline_metrics.items()},
        }

    guard = pc.PerfGuard(
        reporters=(
            pc.ConsoleReporter(),
            pc.AnnotationReporter(context=f"perf-{case}-{mode.lower()}"),
        ),
        renderer=pc.QuadChart(),
    )
    print("[sim] parsing log", flush=True)
    series = pc.parse_metrics(new_log if use_real else log_path)
    print("[sim] judging", flush=True)
    results = guard.evaluate(series, baseline)
    overall = guard.overall

    print(f"[sim] case={case} mode={mode} steps={steps}")
    print("[sim] rendering charts", flush=True)
    charts = guard.renderer.render(case, series, baseline, results,
                                   str(png_path)) or []
    if os.environ.get("DEMO_NO_ARTIFACT"):
        charts = []
    with open(json_path, "w") as f:
        json.dump({
            "case": case,
            "mode": mode,
            "steps": steps,
            "source": source,
            "overall": overall,
            "curves": {k: [round(v, 4) for v in vals] for k, vals in series.items()},
            "results": [r.as_dict() for r in results],
            "localization": [r.as_dict() for r in guard.localization],
            "violations": {r.metric: r.violations for r in results if r.violations},
        }, f, indent=2)
    print(f"[perf] metrics written to {json_path}")

    files = list(charts) + [str(json_path)]
    if log_path.exists():
        files.append(str(log_path))
    print("[sim] reporting", flush=True)
    for reporter in guard.reporters:
        reporter.emit(case, results, None, guard.localization, overall, files)

    print(f"[sim] overall: {overall.upper()}")
    return 1 if overall == "fail" else 0
