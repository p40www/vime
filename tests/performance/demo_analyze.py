"""Judge a run from a captured training log.

The log path is passed on the command line (or defaults to the demo console
log), so this works the same way when the log is fetched from CI storage.

Environment:
    DEMO_CASE=qwen3_4B
    PERF_OUT_DIR=perf_output
"""

import os
import sys
from pathlib import Path

import perf_utils as pc

case = os.environ.get("DEMO_CASE", "qwen3_4B")
out_dir = Path(os.environ.get("PERF_OUT_DIR", Path.cwd() / "perf_output")) / "console"
console_log = Path(sys.argv[1]) if len(sys.argv) > 1 else out_dir / f"{case}_console.log"
baseline_log = out_dir / f"{case}_baseline.log"
if not console_log.exists():
    raise SystemExit(f"[analyze] log not found: {console_log}")

guard = pc.PerfGuard(
    reporters=(
        pc.ConsoleReporter(),
        pc.JsonReporter(),
        pc.AnnotationReporter(context=f"perf-log-{case}"),
    ),
    renderer=pc.QuadChart(),
)
png_path = console_log.parent / f"{case}_judged.png"
json_path = console_log.parent / f"{case}_judged.json"

if os.environ.get("PERF_UPDATE_BASELINE") == "1":
    if not baseline_log.exists():
        raise SystemExit(f"[analyze] baseline log not found: {baseline_log}")
    series = pc.parse_metrics(baseline_log)
    path = guard.store.save(case, series, train_args="--simulated")
    charts = guard.renderer.render(case, series, None, [], str(png_path)) or []
    pc.AnnotationReporter(context=f"perf-log-{case}-calibration").emit_images(case, charts)
    print(f"[analyze] baseline calibrated from {baseline_log}", flush=True)
    print(f"[analyze] charts written (single curve): {len(charts)}", flush=True)
    raise SystemExit(0)

series = pc.parse_metrics(console_log)
parsed = len(series.get("step_time", []))
print(f"[analyze] parsed {parsed} steps from {console_log}", flush=True)
if parsed < 10:
    raise SystemExit(f"[analyze] only {parsed} steps parsed; nothing to judge")

stored = guard.store.load(case)
if stored is not None:
    baseline = stored
    print(f"[analyze] using stored baseline for {case}", flush=True)
elif os.environ.get("PERF_BASELINE_BUILD"):
    print("[analyze] no baseline artifact downloaded; comparison skipped", flush=True)
    baseline = {"case": case, "curves": {}}
else:
    if not baseline_log.exists():
        raise SystemExit(f"[analyze] baseline log not found: {baseline_log}")
    baseline = {"case": case, "curves": pc.parse_metrics(baseline_log)}

results = guard.evaluate(series, baseline)
overall = guard.overall

charts = guard.renderer.render(case, series, baseline, results, str(png_path)) or []
files = list(charts) + [str(json_path)]
for reporter in guard.reporters:
    is_json = isinstance(reporter, pc.JsonReporter)
    reporter.emit(case, results, str(json_path) if is_json else None, guard.localization, overall, files)

print(f"[analyze] overall: {overall.upper()}", flush=True)
raise SystemExit(1 if overall == "fail" else 0)
