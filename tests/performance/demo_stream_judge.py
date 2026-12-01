"""Demo: stream a simulated training log and judge it in the same step.

The log is printed line by line to stdout (so it appears in the Buildkite job
log) and written to ``$PERF_OUT_DIR/console/<case>_console.log``; the same file
is then parsed, compared with the baseline log and reported.

Environment:
    DEMO_CASE=qwen3_4B
    DEMO_MODE=PASS|FAIL
    DEMO_STEPS=100
    PERF_OUT_DIR=perf_output
"""

import os
import sys
from pathlib import Path

import perf_sim as ps
import perf_utils as pc

case = os.environ.get("DEMO_CASE", "qwen3_4B")
mode = os.environ.get("DEMO_MODE", "PASS").upper()
steps = int(os.environ.get("DEMO_STEPS", "100"))
out_dir = Path(os.environ.get("PERF_OUT_DIR", ps.REPO_ROOT / "perf_output")) / "console"
out_dir.mkdir(parents=True, exist_ok=True)

scale = 1.20 if mode == "FAIL" else 1.00
baseline_metrics = ps._generate(case, seed=1, steps=steps, scale=1.00)
run_metrics = ps._generate(case, seed=7, steps=steps, scale=scale)
baseline_log = out_dir / f"{case}_baseline.log"
console_log = out_dir / f"{case}_console.log"
ps._write_log(baseline_metrics, baseline_log)
ps._write_log(run_metrics, console_log)

print(f"[demo] case={case} mode={mode} steps={steps}", flush=True)
print(f"[demo] streaming {console_log}", flush=True)
count = 0
with open(console_log, encoding="utf-8", errors="ignore") as f:
    for line in f:
        sys.stdout.write(line)
        sys.stdout.flush()
        count += 1
print(f"[demo] streamed {count} log lines", flush=True)

series = pc.parse_metrics(console_log)
baseline = {"case": case, "curves": pc.parse_metrics(baseline_log)}
parsed = len(series.get("step_time", []))
print(f"[demo] parsed {parsed} steps from the streamed log", flush=True)
if parsed < 10:
    raise SystemExit(f"[demo] only {parsed} steps parsed; nothing to judge")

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

print(f"[demo] overall: {overall.upper()}", flush=True)
raise SystemExit(1 if overall == "fail" else 0)
