"""Performance-guard replays and simulations used by the demo pipeline.

The real test scripts call :func:`run_simulated_case` instead of training when
``PERF_SIM=1`` (or ``DEMO_MODE`` is set). History comparisons read both runs
from the original training logs for 30B or archived curves for 4B and 35B.

Environment:
    PERF_SIM=1            enable simulation (checked by the test scripts)
    PERF_HISTORY_RUN      candidate run number for a history comparison
    PERF_30B_HISTORY_PREFIX   filename prefix before the run number in PERF_LOG_DIR
    DEMO_MODE=PASS|FAIL   scenario (default: PASS); FAIL simulates +20% slowdown
    DEMO_STEPS=100        number of synthetic steps
    PERF_OUT_DIR=perf_output   output directory
"""

import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

_CONSOLE = logging.getLogger("vime.demo.console")
if not _CONSOLE.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    _CONSOLE.addHandler(_handler)
    _CONSOLE.propagate = False
    _CONSOLE.setLevel(logging.INFO)


def log_line(line: str) -> None:
    """Emit one already-formatted training line through the logging stack."""
    _CONSOLE.info(line.rstrip("\n"))


_METRIC_LINE = re.compile(
    r"perf/|rollout/raw_reward|train_rollout_logprob_abs_diff|"
    r"response_len/mean|train/kl_loss|rollout/entropy|train/entropy_loss"
)


def _select_terminal_lines(source, noise_limit=10):
    """Keep metric lines and a few unrelated ones, like a noisy terminal."""
    metrics, noise = [], []
    with open(source, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if _METRIC_LINE.search(line):
                metrics.append(line)
            elif len(noise) < noise_limit and line.strip():
                noise.append(line)
    selected = []
    for i, line in enumerate(metrics):
        selected.append(line)
        if noise and i % 10 == 9:
            selected.append(noise.pop(0))
    selected.extend(noise)
    return selected


def _simulate_training(case, lines, out_dir, log_path):
    """Run a child that logs on stderr, like the real trainer; fd-tee it."""
    selection = out_dir / f"perf_{case}_terminal.sel"
    selection.write_text("".join(lines), encoding="utf-8")
    code = "import sys; sys.stderr.buffer.write(open(sys.argv[1], 'rb').read())"
    tee = pc._FdTee(str(log_path))
    try:
        subprocess.run([sys.executable, "-c", code, str(selection)], check=True)
    finally:
        tee.stop()
    selection.unlink(missing_ok=True)
    return log_path


import demo_summary
import perf_utils as pc

REPO_ROOT = Path(__file__).resolve().parents[2]

# Rough size profiles so the model cases report different magnitudes.
CASE_SCALE = {
    "qwen3_4B": 1.0,
    "qwen3_30B_A3B": 3.2,
    "qwen3_5_35B_A3B": 6.2,
}

CASE_PARAMS = {
    "qwen3_4B": [
        ("Platform", "A3"),
        ("NPU", "8"),
        ("Model", "Qwen3-4B"),
        ("Actor / Rollout NPUs", "4 + 4"),
        ("Colocate", "no"),
        ("Engines", "1 x 4 NPUs"),
        ("Rollout batch", "32 x 8"),
        ("Global batch", "256"),
        ("Max response len", "2048"),
        ("Max tokens / NPU", "8192"),
    ],
    "qwen3_30B_A3B": [
        ("Platform", "A3"),
        ("NPU", "8"),
        ("Model", "Qwen3-30B-A3B"),
        ("Actor / Rollout NPUs", "8 + 8"),
        ("Colocate", "yes"),
        ("Engines", "2 x 4 NPUs"),
        ("Rollout batch", "32 x 8"),
        ("Global batch", "256"),
        ("Max response len", "8192"),
        ("Max tokens / NPU", "20480"),
    ],
    "qwen3_5_35B_A3B": [
        ("Platform", "A3"),
        ("NPU", "16"),
        ("Model", "Qwen3.5-35B-A3B"),
        ("Actor / Rollout NPUs", "8 + 8"),
        ("Colocate", "no"),
        ("Engines", "2 x 4 NPUs"),
        ("Rollout batch", "8 x 8"),
        ("Global batch", "64"),
        ("Max response len", "8192"),
        ("Max tokens / NPU", "9216"),
    ],
}

CASE_PARALLEL_PARAMS = {
    "qwen3_4B": [
        ("TP", "4 (--tensor-model-parallel-size)", "4 (--vllm-tensor-parallel-size)", "yes"),
        ("PP", "1 (--pipeline-model-parallel-size)", "1 (--vllm-pipeline-parallel-size)", "yes"),
        ("CP", "1 (--context-parallel-size)", "1 (--vllm-prefill-context-parallel-size)", "yes"),
        ("EP", "1 (--expert-model-parallel-size)", "off (--vllm-enable-expert-parallel)", "yes"),
        ("ETP", "1 (--expert-tensor-parallel-size)", "n/a", "training only"),
        ("SP", "off (--sequence-parallel)", "n/a", "training only"),
        ("DP", "derived from actor NPUs", "1 (--vllm-data-parallel-size)", "yes"),
    ],
    "qwen3_30B_A3B": [
        ("TP", "4 (--tensor-model-parallel-size)", "4 (--vllm-tensor-parallel-size)", "yes"),
        ("PP", "1 (--pipeline-model-parallel-size)", "1 (--vllm-pipeline-parallel-size)", "yes"),
        ("CP", "1 (--context-parallel-size)", "1 (--vllm-prefill-context-parallel-size)", "yes"),
        ("EP", "8 (--expert-model-parallel-size)", "on (--vllm-enable-expert-parallel)", "yes"),
        ("ETP", "1 (--expert-tensor-parallel-size)", "n/a", "training only"),
        ("SP", "on (--sequence-parallel)", "n/a", "training only"),
        ("DP", "derived from actor NPUs", "1 (--vllm-data-parallel-size)", "yes"),
    ],
    "qwen3_5_35B_A3B": [
        ("TP", "2 (--tensor-model-parallel-size)", "4 (--vllm-tensor-parallel-size)", "yes"),
        ("PP", "1 (--pipeline-model-parallel-size)", "1 (--vllm-pipeline-parallel-size)", "yes"),
        ("CP", "1 (--context-parallel-size)", "1 (--vllm-prefill-context-parallel-size)", "yes"),
        ("EP", "8 (--expert-model-parallel-size)", "on (--vllm-enable-expert-parallel)", "yes"),
        ("ETP", "1 (--expert-tensor-parallel-size)", "n/a", "training only"),
        ("SP", "on (--sequence-parallel)", "n/a", "training only"),
        ("DP", "derived from actor NPUs", "1 (--vllm-data-parallel-size)", "yes"),
    ],
}


def _generate(case, seed, steps, scale=1.0):
    k = CASE_SCALE.get(case, 1.0)
    rng = random.Random(seed)
    out = {name: [] for name in pc.METRICS_BY_NAME}
    for i in range(steps):
        step_time = (243 - 0.55 * i) * k * scale + rng.uniform(-4, 4) * k**0.5
        rollout = (101 - 0.22 * i) * k + rng.uniform(-2, 2) * k**0.5
        out["step_time"].append(step_time)
        out["rollout_time"].append(rollout)
        out["train_time"].append(step_time - rollout)
        out["update_weights_time"].append(9.0 * k * scale + rng.uniform(-0.5, 0.5) * k**0.5)
        out["tokens_per_gpu_per_sec"].append(1300 / (k * scale) + rng.uniform(-25, 25) / k)
        out["actor_train_tok_per_s"].append(4100 / (k * scale) + rng.uniform(-80, 80) / k)
        out["abs_diff"].append(0.0108 + rng.uniform(-0.0012, 0.0012))
        out["raw_reward"].append(0.09 + 0.0074 * i + rng.uniform(-0.02, 0.02))
    return out


def _iter_log_lines(metrics):
    """Yield log lines shaped exactly like a real vime 4B run."""
    steps = len(metrics["step_time"])
    for i in range(steps):
        ts = f"2026-11-04 06:{(i // 60) % 60:02d}:{(i * 7) % 60:02d}"
        req_e2e = 74.3 + (i % 5) * 0.4
        decode = 27.3 - (i % 4) * 0.05
        resp = 1500 + ((i * 37) % 81) - 40
        raw_reward = metrics["raw_reward"][i]
        abs_diff = metrics["abs_diff"][i]
        rollout_time = metrics["rollout_time"][i]
        tokens = metrics["tokens_per_gpu_per_sec"][i]
        train_time = metrics["train_time"][i]
        step_time = metrics["step_time"][i]
        wait = step_time - train_time
        update_weights = metrics["update_weights_time"][i]
        train_tok = metrics["actor_train_tok_per_s"][i]

        yield (
            f"\x1b[36m(MegatronTrainRayActor pid=1091410)\x1b[0m [{ts}] memory_utils.py:79 - [Rank 0] Memory-Usage after {{'total_GB': 61.28, 'free_GB': 36.77, 'used_GB': 24.51}}\n"
        )
        yield (
            "\x1b[36m(RolloutManager pid=1091156)\x1b[0m "
            f"[{ts}] rollout_metrics.py:280 - perf {i}: "
            "{'rollout/response_len/mean': " + repr(resp) + ", "
            "'rollout/response_len/median': " + repr(float(round(resp))) + ", "
            "'rollout/response_len/max': " + repr(int(resp * 1.01)) + ", "
            "'rollout/response_len/min': " + repr(int(resp * 0.64)) + ", "
            "'rollout/zero_std/count_0': 27, 'rollout/zero_std/count_1': 1, "
            "'rollout/prefix_cache_hit_rate': " + repr(0.606 + (i % 3) * 0.002) + ", "
            "'rollout/avg_cached_tokens_per_sample': 94.5, "
            "'rollout/repetition_frac': 0.0, "
            "'rollout/truncated_ratio': " + repr(0.949 + (i % 4) * 0.001) + ", "
            "'perf/rollout_time': " + repr(rollout_time) + ", "
            "'perf/tokens_per_gpu_per_sec': " + repr(tokens) + ", "
            "'perf/longest_sample_tokens_per_sec': 20.030998922764784, "
            "'perf/effective_tokens_per_gpu_per_sec': " + repr(tokens) + ", "
            "'perf/longest_effective_sample_tokens_per_sec': 20.030998922764784, "
            "'perf/request/e2e_latency/mean': " + repr(req_e2e) + ", "
            "'perf/request/e2e_latency/median': " + repr(req_e2e + 0.8) + ", "
            "'perf/request/e2e_latency/max': " + repr(req_e2e + 1.2) + ", "
            "'perf/request/e2e_latency/min': 43.37927690683864, "
            "'perf/request/queue_time/mean': 0.004050846621794335, "
            "'perf/request/queue_time/median': 9.3259965069592e-05, "
            "'perf/request/queue_time/max': 0.11207985784858465, "
            "'perf/request/queue_time/min': 1.0650139302015305e-05, "
            "'perf/decode/throughput/mean': " + repr(decode) + ", "
            "'perf/decode/throughput/median': " + repr(decode - 0.1) + ", "
            "'perf/decode/throughput/max': " + repr(decode + 2.7) + ", "
            "'perf/decode/throughput/min': " + repr(decode - 0.2) + "}\n"
        )
        yield (
            f"\x1b[36m(ServingCluster pid=48131)\x1b[0m [{ts}] health_monitor.py:67 - RolloutHealthMonitor check ok\n"
        )
        yield (
            "\x1b[36m(MegatronTrainRayActor pid=1091410)\x1b[0m "
            f"[{ts}] train_metric_utils.py:135 - rollout {i}: "
            "{'rollout/response_lengths': " + repr(resp) + ", "
            "'rollout/rewards': 0.0, "
            "'rollout/truncated': " + repr(0.949 + (i % 4) * 0.001) + ", "
            "'rollout/rollout_log_probs': -0.32056835293769836, "
            "'rollout/raw_reward': " + repr(raw_reward) + ", "
            "'rollout/total_lengths': " + repr(resp + 155.84375) + ", "
            "'rollout/partition': 127.5, 'rollout/kl': 0.0, "
            "'rollout/advantages': 9.313225746154785e-10, "
            "'rollout/returns': 9.313225746154785e-10}\n"
        )
        yield (
            "\x1b[36m(MegatronTrainRayActor pid=1091410)\x1b[0m "
            f"[{ts}] model.py:979 - step {i}: "
            "{'train/loss': 0.0, 'train/pg_loss': 0.0, "
            "'train/entropy_loss': 0.32084107398986816, "
            "'train/pg_clipfrac': 0.0, 'train/ppo_kl': 0.0, "
            "'train/train_rollout_logprob_abs_diff': " + repr(abs_diff) + ", "
            "'train/grad_norm': 0.09382936358451843}\n"
        )
        yield (
            "\x1b[36m(MegatronTrainRayActor pid=1091410)\x1b[0m "
            f"[{ts}] train_metric_utils.py:404 - perf {i}: "
            "{'perf/update_weights_time': " + repr(update_weights) + ", "
            "'perf/data_preprocess_time': 0.6646068096160889, "
            "'perf/train_wait_time': " + repr(wait) + ", "
            "'perf/actor_train_time': " + repr(train_time - 0.6646068096160889) + ", "
            "'perf/train_time': " + repr(train_time) + ", "
            "'perf/actor_train_tflops': 16.925508048566957, "
            "'perf/actor_train_tok_per_s': " + repr(train_tok) + ", "
            "'perf/step_time': " + repr(step_time) + ", "
            "'perf/wait_time_ratio': " + repr(wait / step_time if step_time else 0.0) + "}\n"
        )


def _write_log(metrics, path):
    """Write the log line by line so large logs stream to disk."""
    with open(path, "w", buffering=1, encoding="utf-8") as f:
        for line in _iter_log_lines(metrics):
            f.write(line)


def _notify_improvement(case, results):
    best = 0.0
    for row in results:
        detail = row.detail or {}
        ratio = detail.get("ratio")
        if row.result_verdict() != "pass" or not isinstance(ratio, (int, float)):
            continue
        if row.metric not in pc.METRICS_BY_NAME:
            continue
        base = row.metric
        spec = pc.METRICS_BY_NAME.get(base)
        direction = spec.direction if spec else "lower"
        improvement = (1.0 - ratio) if direction == "lower" else (ratio - 1.0)
        best = max(best, improvement)
    if best < 0.10:
        return
    message = f"Performance improvement detected for {case}"
    print(f"[notify] {message}", flush=True)

    url = os.environ.get("PERF_NOTIFY_WEBHOOK_URL")
    if url:
        import urllib.request

        payload = json.dumps(
            {
                "case": case,
                "message": message,
                "build_url": os.environ.get("BUILDKITE_BUILD_URL", ""),
            }
        ).encode("utf-8")
        request = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(request, timeout=10).close()
        except Exception as exc:
            print(f"[notify] webhook failed: {exc}", flush=True)


def _history_pair(case, run):
    """Load both runs from the same source, independent of the regular demo baseline."""
    from_logs = case == "qwen3_30B_A3B"
    if from_logs:
        # Run 1 minimizes the guard's Step Time jitter across the five build 1066 logs.
        baseline_run, candidates = "1", ("2", "3", "4", "5")
    else:
        baseline_run, candidates = "2", ("1", "3")
    if run not in candidates:
        raise ValueError(f"Unexpected history run {run} for {case}")

    def load(number):
        if from_logs:
            path = Path(os.environ["PERF_LOG_DIR"]) / f"{os.environ['PERF_30B_HISTORY_PREFIX']}{number}.log"
            data = {"case": case, "curves": pc.parse_metrics(path)}
        else:
            # The underscore-numbered 35B files are the old non-EP configuration.
            suffix = f" ({number})" if case == "qwen3_5_35B_A3B" else f"_{number}"
            path = Path(os.environ["PERF_HISTORY_DIR"]) / f"test_{case}_baseline{suffix}.json"
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        if data.get("case") != case:
            raise ValueError(f"Wrong model in {path}")
        for key in pc.METRICS_BY_NAME:
            if len(data["curves"].get(key, [])) != pc.MAX_STEPS:
                raise ValueError(f"Expected {pc.MAX_STEPS} values for {key} in {path}")
        return path, data

    reference, baseline = load(baseline_run)
    current, candidate = load(run)
    return baseline_run, reference, baseline, current, candidate["curves"]


def run_simulated_case(case: str) -> int:
    """Replay archived experiments, real logs or generated demo metrics."""
    mode = os.environ.get("DEMO_MODE", "PASS").upper()
    steps = int(os.environ.get("DEMO_STEPS", "100"))
    out_dir = Path(os.environ.get("PERF_OUT_DIR", REPO_ROOT / "perf_output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"perf_{case}.log"
    png_path = out_dir / f"perf_{case}.png"
    json_path = out_dir / f"perf_{case}.json"

    history_run = os.environ.get("PERF_HISTORY_RUN")
    params = CASE_PARAMS.get(case)
    parallel = CASE_PARALLEL_PARAMS.get(case)
    comparison = {}
    if history_run is not None:
        baseline_run, reference, baseline, current, series = _history_pair(case, history_run)
        mode = f"HISTORY-{baseline_run}-VS-{history_run}"
        comparison = {"baseline": reference.name, "candidate": current.name}
        if reference.suffix == ".log":
            source = "history-log"
            # Keep the exact curves used for judging. Never upload the raw training logs.
            artifact = out_dir / f"test_{case}_baseline_{baseline_run}.json"
            artifact.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
            origin = "Buildkite training logs"
            base_label, current_label = f"run{baseline_run}", f"run{history_run}"
        else:
            source = "history"
            if os.environ.get("BUILDKITE") == "true":
                shutil.copyfile(reference, out_dir / reference.name)
            origin = "Archived runs"
            base_label, current_label = reference.name, current.name
        params = [
            ("Source", origin),
            ("Baseline", base_label),
            ("Current", current_label),
            ("Rollouts", str(pc.MAX_STEPS)),
        ]
        parallel = ()
        print(f"[sim] {reference.name} vs {current.name}", flush=True)
    else:
        new_log = os.environ.get("PERF_NEW_LOG")
        if new_log and not os.path.isfile(new_log):
            raise FileNotFoundError(new_log)
        if not new_log and "DEMO_MODE" not in os.environ:
            # Fallback: PERF_LOG_DIR/<stem>-new.log
            log_dir = os.environ.get("PERF_LOG_DIR")
            stems = {"qwen3_4B": "qwen3-4B", "qwen3_30B_A3B": "qwen3-30B", "qwen3_5_35B_A3B": "qwen3-35B"}
            stem = stems.get(case)
            if log_dir and stem:
                new_log = os.path.join(log_dir, f"{stem}-new.log")
        use_real = bool(new_log and os.path.exists(new_log))
        source = "real" if use_real else "simulated"
        print(f"[sim] source={source} case={case} mode={mode}", flush=True)

        if use_real:
            print(f"[sim] real log={new_log}", flush=True)
            _simulate_training(case, _select_terminal_lines(new_log), out_dir, log_path)
            series = pc._limit_series(pc.parse_metrics(log_path))
        else:
            scale = 1.20 if mode == "FAIL" else 0.80 if mode == "GREAT" else 1.00
            run_metrics = _generate(case, seed=7, steps=steps, scale=scale)
            _write_log(run_metrics, log_path)
            _simulate_training(case, _select_terminal_lines(log_path), out_dir, log_path)
            series = pc._limit_series(pc.parse_metrics(log_path))

    annotation = pc.AnnotationReporter(context=f"perf-{case}-{mode.lower()}", params=params, parallel_params=parallel)
    guard = pc.PerfGuard(
        reporters=(pc.ConsoleReporter(),),
        renderer=pc.QuadChart(),
    )
    steps = len(series["step_time"])
    if steps != pc.MAX_STEPS:
        raise ValueError(f"Expected {pc.MAX_STEPS} rollouts, found {steps}")
    if history_run is None:
        baseline = pc._limit_baseline(guard.store.load(case))
    if baseline is None:
        ref_log = os.environ.get("PERF_BASELINE_LOG")
        if not ref_log:
            ref_dir = os.environ.get("PERF_LOG_DIR")
            ref_stem = {"qwen3_4B": "qwen3-4B", "qwen3_30B_A3B": "qwen3-30B", "qwen3_5_35B_A3B": "qwen3-35B"}.get(case)
            if ref_dir and ref_stem:
                ref_log = os.path.join(ref_dir, f"{ref_stem}-old.log")
        if use_real and ref_log and os.path.exists(ref_log):
            reference = pc._limit_series(pc.parse_metrics(ref_log))
        else:
            reference = pc._limit_series(
                {k: [round(v, 4) for v in vals] for k, vals in _generate(case, seed=1, steps=steps, scale=1.0).items()}
            )
        guard.store.save(case, reference)
        charts = guard.renderer.render(case, series, None, [], str(png_path)) or []
        demo_summary.publish_job(annotation, "baseline", (), "仅生成基线，未执行比较。", charts)
        print("[sim] baseline written; charts (single curve)", flush=True)
        return 0

    baseline_path = reference if history_run is not None else guard.store.path(case)
    try:
        baseline_path = os.path.relpath(baseline_path)
    except ValueError:
        pass
    print(f"[sim] baseline: {baseline_path}", flush=True)
    print("[sim] judging", flush=True)
    results = guard.evaluate(series, baseline)
    overall = guard.overall
    if history_run is None and overall == "pass":
        _notify_improvement(case, results)

    print(f"[sim] case={case} mode={mode} steps={steps}")
    print("[sim] rendering charts", flush=True)
    charts = guard.renderer.render(case, series, baseline, results, str(png_path)) or []
    if os.environ.get("DEMO_NO_ARTIFACT"):
        charts = []
    with open(json_path, "w") as f:
        json.dump(
            {
                "case": case,
                "mode": mode,
                "steps": steps,
                "source": source,
                **comparison,
                "overall": overall,
                "curves": {k: [round(v, 4) for v in vals] for k, vals in series.items()},
                "results": [r.as_dict() for r in results],
                "localization": [r.as_dict() for r in guard.localization],
                "violations": {r.metric: r.violations for r in results if r.violations},
            },
            f,
            indent=2,
        )
    print(f"[perf] metrics written to {json_path}")

    files = list(charts) + [str(json_path)]
    if history_run is None and log_path.exists():
        files.append(str(log_path))
    report = pc.markdown_table(case, results, guard.localization, overall)
    json_path.with_suffix(".md").write_text(report, encoding="utf-8")
    print("[sim] reporting", flush=True)
    demo_summary.publish_job(annotation, overall, results, report, charts)
    for reporter in guard.reporters:
        reporter.emit(case, results, None, guard.localization, overall, files)

    print(f"[sim] overall: {overall.upper()}")
    return 1 if overall == "fail" else 0
