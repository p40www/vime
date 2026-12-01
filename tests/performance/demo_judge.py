"""Judge a performance run by parsing the log emitted by demo_emit_log.py.

This is the second half of the demo: the previous step streamed a training log
to the Buildkite job log and to disk; this step reads that log, extracts the
per-step metrics, compares them with the baseline log and posts the report.

Environment:
    DEMO_CASE=qwen3_4B
    PERF_OUT_DIR=perf_output
"""

import os
from pathlib import Path

import perf_utils as pc

case = os.environ.get("DEMO_CASE", "qwen3_4B")
out_dir = Path(os.environ.get("PERF_OUT_DIR", Path.cwd() / "perf_output")) / "console"

console_log = out_dir / f"{case}_console.log"
baseline_log = out_dir / f"{case}_baseline.log"
if not console_log.exists() or not baseline_log.exists():
    raise SystemExit(f"[judge] missing logs in {out_dir}; run the emit step first")

series = pc.parse_metrics(console_log)
baseline = {"case": case, "curves": pc.parse_metrics(baseline_log)}
steps = len(series.get("step_time", []))
print(f"[judge] parsed {steps} steps from {console_log}", flush=True)
if steps < 10:
    raise SystemExit(f"[judge] only {steps} steps parsed; nothing to judge")

guard = pc.PerfGuard(
    reporters=(
        pc.ConsoleReporter(),
        pc.JsonReporter(),
        pc.AnnotationReporter(context=f"perf-log-{case}"),
    ),
    renderer=pc.QuadChart(),
)
results = guard.evaluate(series, baseline)
overall = guard.overall

png_path = out_dir / f"{case}_judged.png"
json_path = out_dir / f"{case}_judged.json"
charts = guard.renderer.render(case, series, baseline, results, str(png_path)) or []
files = list(charts) + [str(json_path)]
for reporter in guard.reporters:
    is_json = isinstance(reporter, pc.JsonReporter)
    reporter.emit(case, results, str(json_path) if is_json else None,
                  guard.localization, overall, files)

print(f"[judge] overall: {overall.upper()}", flush=True)
raise SystemExit(1 if overall == "fail" else 0)
