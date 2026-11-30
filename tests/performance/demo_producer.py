#!/usr/bin/env python3
"""Produce a performance-guard report from a synthetic training log.

No GPU/NPU needed: this writes a vime-format log with N steps, parses it with
the real perf_utils code path, judges against a synthetic baseline, renders the
chart, writes the JSON, and posts a Buildkite annotation when running in CI.

Environment:
    DEMO_CASE=qwen3_4B   case name (default: perf_demo); picks a size profile
    DEMO_MODE=PASS|FAIL   which scenario to generate (default: PASS)
    DEMO_STEPS=100        number of synthetic steps
    PERF_OUT_DIR=perf_output   output directory (relative to the repo root)
"""

import json
import os
import random
from pathlib import Path

import perf_utils as pc

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / os.environ.get("PERF_OUT_DIR", "perf_output")
STEPS = int(os.environ.get("DEMO_STEPS", "100"))
MODE = os.environ.get("DEMO_MODE", "PASS").upper()
CASE = os.environ.get("DEMO_CASE", "perf_demo")

# Rough size profiles so the three model cases look different in the chart.
CASE_SCALE = {
    "qwen3_4B": 1.0,
    "qwen3_30B_A3B": 3.2,
    "qwen3_5_35B_A3B": 6.2,
}


def generate(seed, scale=1.0, k=1.0):
    rng = random.Random(seed)
    out = {name: [] for name in pc.METRICS_BY_NAME}
    for i in range(STEPS):
        step_time = (243 - 0.55 * i) * k * scale + rng.uniform(-4, 4) * k ** 0.5
        rollout = (101 - 0.22 * i) * k + rng.uniform(-2, 2) * k ** 0.5
        out["step_time"].append(step_time)
        out["rollout_time"].append(rollout)
        out["train_time"].append(step_time - rollout)
        out["update_weights_time"].append(9.0 * k * scale + rng.uniform(-0.5, 0.5) * k ** 0.5)
        out["tokens_per_gpu_per_sec"].append(1300 / (k * scale) + rng.uniform(-25, 25) / k)
        out["actor_train_tok_per_s"].append(4100 / (k * scale) + rng.uniform(-80, 80) / k)
        out["abs_diff"].append(0.0108 + rng.uniform(-0.0012, 0.0012))
        out["raw_reward"].append(0.09 + 0.0074 * i + rng.uniform(-0.02, 0.02))
        out["response_len"].append(1500 + rng.uniform(-40, 40))
        out["kl"].append(abs(0.0021 + rng.uniform(-0.0006, 0.0006)))
        out["entropy"].append(0.35 - 0.0004 * i + rng.uniform(-0.008, 0.008))
    return out


def write_log(metrics, path):
    """Mimic the vime per-step log lines that the parser expects."""
    with open(path, "w") as f:
        for i in range(STEPS):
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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / f"demo_{CASE}.log"
    png_path = OUT_DIR / f"perf_{CASE}.png"
    json_path = OUT_DIR / f"perf_{CASE}.json"

    scale = 1.20 if MODE == "FAIL" else 1.00
    k = CASE_SCALE.get(CASE, 1.0)
    baseline_metrics = generate(seed=1, scale=1.00, k=k)
    run_metrics = generate(seed=7, scale=scale, k=k)
    write_log(run_metrics, log_path)

    baseline = {
        "case": CASE,
        "curves": {k: [round(v, 4) for v in vals]
                   for k, vals in baseline_metrics.items()},
    }

    guard = pc.PerfGuard(
        reporters=(
            pc.ConsoleReporter(),
            pc.AnnotationReporter(
                context=f"perf-{CASE}-{MODE.lower()}",
                artifacts=[str(png_path)] if not os.environ.get("DEMO_NO_ARTIFACT") else [],
            ),
            pc.JsonReporter(),
        ),
        renderer=pc.QuadChart(),
    )
    series = pc.parse_metrics(log_path)
    results = guard.evaluate(series, baseline)
    overall = guard.overall

    print(f"[demo] mode={MODE} steps={STEPS} parsed={len(series['step_time'])}")
    guard.renderer.render(CASE, series, baseline, results, str(png_path))
    for reporter in guard.reporters:
        is_json = isinstance(reporter, pc.JsonReporter)
        reporter.emit(CASE, results, str(json_path) if is_json else None,
                      guard.localization, overall)

    with open(json_path, "w") as f:
        json.dump({
            "case": CASE,
            "mode": MODE,
            "steps": STEPS,
            "overall": overall,
            "curves": {k: [round(v, 4) for v in vals] for k, vals in series.items()},
            "results": [r.as_dict() for r in results],
            "localization": [r.as_dict() for r in guard.localization],
            "violations": {r.metric: r.violations for r in results if r.violations},
        }, f, indent=2)

    print(f"[demo] overall: {overall.upper()}")
    return 1 if overall == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
