"""Shared performance-guard framework for NPU RL training tests.

Used by ``tests/performance/test_*.py``: each test script keeps its training
parameters exactly like a normal vime test script, then calls
:func:`run_guarded_training` instead of ``U.execute_train``.

Extension points (each is one class or one line):

    MetricSpec      add a metric: append one entry to DEFAULT_METRICS
    Check (ABC)     add a judgement rule: subclass + register in CHECKS
    ChartRenderer   add a chart layout: subclass + pass to PerfGuard
    Reporter (ABC)  add an output sink: subclass + add to REPORTERS
    BaselineStore   change where baselines live: pass another store

A run without a baseline still checks absolute and trend rules, skips the
band comparison and exits 0, so the first nightly run can be calibrated.

Environment knobs:
    PERF_UPDATE_BASELINE=1   write this run's curves as the new baseline
    PERF_OUT_DIR=<dir>       artifact directory (default: ./perf_output)
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterable, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
ANSI_RE = r"\x1b\[[0-9;]*m"
WINDOW = (5, 15)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MetricSpec:
    """One per-step metric plus the rules used to judge it."""

    name: str
    pattern: str
    label: str
    checks: tuple[str, ...] = ("band",)
    direction: str = "lower"  # "lower" or "higher" is better
    tolerance: float = 0.15
    absolute: float | None = None
    panel: bool = True


DEFAULT_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("step_time", r"perf/step_time':\s*([\d.]+)",
               "step_time (s)", checks=("band", "drift")),
    MetricSpec("rollout_time", r"perf/rollout_time':\s*([\d.]+)",
               "rollout_time (s)"),
    MetricSpec("train_time", r"perf/train_time':\s*([\d.]+)",
               "train_time (s)"),
    MetricSpec("update_weights_time", r"perf/update_weights_time':\s*([\d.]+)",
               "update_weights (s)"),
    MetricSpec("tokens_per_gpu_per_sec",
               r"perf/tokens_per_gpu_per_sec':\s*([\d.]+)",
               "rollout tokens / gpu / s", direction="higher"),
    MetricSpec("actor_train_tok_per_s",
               r"perf/actor_train_tok_per_s':\s*([\d.]+)",
               "train tokens / s", direction="higher"),
    MetricSpec("abs_diff", r"train_rollout_logprob_abs_diff':\s*([\d.]+)",
               "train_rollout_logprob_abs_diff",
               checks=("absolute",), absolute=0.1),
    MetricSpec("raw_reward", r"rollout/raw_reward':\s*([\d.]+)",
               "raw_reward", checks=("trend",)),
)

METRICS_BY_NAME = {spec.name: spec for spec in DEFAULT_METRICS}


def parse_metrics(log_path, specs: Sequence[MetricSpec] = DEFAULT_METRICS):
    """Return {metric: [per-step values]} parsed from the training log."""
    import re

    text = open(log_path, encoding="utf-8", errors="ignore").read()
    text = re.sub(ANSI_RE, "", text)
    return {
        spec.name: [float(m) for m in re.findall(spec.pattern, text)]
        for spec in specs
    }


# ---------------------------------------------------------------------------
# Judgement
# ---------------------------------------------------------------------------

@dataclass
class CheckResult:
    metric: str
    actual: object
    limit: object
    passed: bool
    violations: list[int] = field(default_factory=list)
    skipped: bool = False

    def as_dict(self):
        return {
            "metric": self.metric,
            "actual": self.actual,
            "limit": self.limit,
            "pass": self.passed,
        }


class Check(ABC):
    """A judgement rule. ``evaluate`` returns None when it cannot judge."""

    name: str = ""

    @abstractmethod
    def evaluate(self, spec: MetricSpec, series: Sequence[float],
                 baseline_curves: dict) -> CheckResult | None:
        ...


class BandCheck(Check):
    """Per-step band: each value must stay within baseline[i] * (1 +/- tol)."""

    name = "band"
    allowance = 0.20  # up to 20% of steps may leave the band

    def evaluate(self, spec, series, baseline_curves):
        base_curve = baseline_curves.get(spec.name)
        if not series or not base_curve:
            return None
        allowed = int(len(series) * self.allowance)
        bad = []
        for i, value in enumerate(series):
            base = base_curve[i] if i < len(base_curve) else base_curve[-1]
            if base <= 0:
                continue
            limit = base * (1 + spec.tolerance) if spec.direction == "lower" \
                else base * (1 - spec.tolerance)
            if (value > limit) if spec.direction == "lower" else (value < limit):
                bad.append(i)
        window = series[WINDOW[0]:WINDOW[1]] if len(series) > WINDOW[1] else series
        return CheckResult(
            metric=spec.name,
            actual=round(_mean(window), 2),
            limit=(f"band +/-{spec.tolerance:.0%} of baseline curve, "
                   f"{len(bad)}/{len(series)} out (allowed {allowed})"),
            passed=len(bad) <= allowed,
            violations=bad,
        )


class AbsoluteCheck(Check):
    """Absolute upper bound, independent of any baseline."""

    name = "absolute"

    def evaluate(self, spec, series, baseline_curves):
        if not series or spec.absolute is None:
            return None
        worst = max(series)
        return CheckResult(
            metric=spec.name,
            actual=round(worst, 4),
            limit=spec.absolute,
            passed=worst <= spec.absolute,
        )


class TrendCheck(Check):
    """Quarter-over-quarter trend: Q4 must beat Q1 and hold near Q3."""

    name = "trend"
    min_points = 20

    def evaluate(self, spec, series, baseline_curves):
        if len(series) < self.min_points:
            return None
        q = len(series) // 4
        q1 = _mean(series[:q])
        q3 = _mean(series[2 * q:3 * q])
        q4 = _mean(series[3 * q:])
        return CheckResult(
            metric=f"{spec.name}_trend",
            actual=f"Q1={q1:.2f} Q3={q3:.2f} Q4={q4:.2f}",
            limit="Q4>Q1 and Q4>=0.9*Q3",
            passed=q4 > q1 and q4 >= q3 * 0.9,
        )


class DriftCheck(Check):
    """Within-run drift: the tail must not be slower than the early window."""

    name = "drift"
    max_ratio = 1.10
    min_points = 25

    def evaluate(self, spec, series, baseline_curves):
        if len(series) < self.min_points:
            return None
        early = _mean(series[WINDOW[0]:WINDOW[1]])
        late = _mean(series[-10:])
        return CheckResult(
            metric="within_run_drift",
            actual=round(late / early, 3) if early else 0.0,
            limit=self.max_ratio,
            passed=late <= early * self.max_ratio,
        )


CHECKS: dict[str, Check] = {
    "band": BandCheck(),
    "absolute": AbsoluteCheck(),
    "trend": TrendCheck(),
    "drift": DriftCheck(),
}


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _rolling(values, n):
    if len(values) < n:
        return []
    return [sum(values[i:i + n]) / n for i in range(len(values) - n + 1)]


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

class BaselineStore:
    """Baselines live next to the test scripts as <case>.baseline.json."""

    def __init__(self, directory: str = HERE):
        self.directory = directory

    def path(self, case: str) -> str:
        return os.path.join(self.directory, f"{case}.baseline.json")

    def load(self, case: str):
        path = self.path(case)
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return json.load(f)

    def save(self, case: str, metrics: dict, train_args: str) -> str:
        import datetime

        payload = {
            "case": case,
            "updated_at": datetime.date.today().isoformat(),
            "commit": os.environ.get("BUILDKITE_COMMIT", "")[:8],
            "config_hash": config_fingerprint(train_args),
            "curves": {k: [round(v, 4) for v in vals]
                       for k, vals in metrics.items()},
        }
        path = self.path(case)
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        print(f"[perf] baseline written to {path}")
        print("[perf] review the diff and commit it together with the change "
              "that requires re-calibration")
        return path


def config_fingerprint(train_args: str) -> str:
    """Hash the training parameters, ignoring the rollout count."""
    import re

    normalized = re.sub(r"--num-rollout\s+\d+", "--num-rollout N", train_args)
    return hashlib.sha1(normalized.encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

class ChartRenderer(ABC):
    """Renders per-step curves with the threshold bands drawn in."""

    @abstractmethod
    def render(self, case: str, series: dict, baseline, results,
               out_path: str) -> str | None:
        ...


class QuadChart(ChartRenderer):
    """Grid layout covering every guarded metric (4 rows x 2 cols)."""

    panels = (
        "step_time", "rollout_time",
        "train_time", "update_weights_time",
        "raw_reward", "abs_diff",
        "tokens_per_gpu_per_sec", "actor_train_tok_per_s",
    )

    def render(self, case, series, baseline, results, out_path):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("[perf] matplotlib not available, skipping chart")
            return None

        curves = (baseline or {}).get("curves") or {}
        judged = {r.metric: r.passed for r in results}
        ok = all(judged.values()) if judged else None
        rows = (len(self.panels) + 1) // 2
        # Narrow, taller canvas: the annotation panel caps the display width,
        # so fewer pixels per row keep the fonts readable after downscaling.
        plt.rcParams.update({
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
        })
        fig, axes = plt.subplots(rows, 2, figsize=(12, 4.2 * rows))
        fig.suptitle(
            f"{case} performance guard - "
            + ("PASS" if ok else "FAIL" if ok is False else "NOT CALIBRATED"),
            fontsize=17, fontweight="bold",
        )

        for ax, name in zip(axes.flat, self.panels):
            spec = METRICS_BY_NAME.get(name)
            values = series.get(name, [])
            if not spec or not values:
                ax.set_visible(False)
                continue
            ax.plot(range(len(values)), values, color="#1f77b4", lw=1.4,
                    label="this run")

            base_curve = curves.get(name)
            if base_curve and "band" in spec.checks:
                n = min(len(values), len(base_curve))
                ax.fill_between(
                    range(n),
                    [base_curve[i] * (1 - spec.tolerance) for i in range(n)],
                    [base_curve[i] * (1 + spec.tolerance) for i in range(n)],
                    color="gray", alpha=0.20, label="baseline band",
                )
                ax.plot(range(n), base_curve[:n], color="gray", lw=0.8, ls="--")

            if spec.absolute is not None:
                lo, hi = min(values), max(values)
                span = max(hi - lo, 1e-12)
                if spec.absolute <= hi + 3 * span:
                    ax.axhline(spec.absolute, color="crimson", ls="--", lw=1,
                               label=f"limit {spec.absolute}")
                else:
                    # Keep the y axis scaled to the data, not to a far limit.
                    ax.text(0.99, 0.02, f"limit {spec.absolute} (off-scale)",
                            transform=ax.transAxes, ha="right", va="bottom",
                            fontsize=8, color="crimson")

            if "trend" in spec.checks:
                rolling = _rolling(values, 10)
                if rolling:
                    ax.plot(range(9, 9 + len(rolling)), rolling,
                            color="darkorange", lw=2, label="rolling mean (10)")

            ax.set_title(f"{spec.label}  [{'PASS' if judged.get(name, True) else 'FAIL'}]",
                         fontsize=11, fontweight="bold")
            ax.set_xlabel("rollout_step")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc="best")

        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(out_path, dpi=130)
        plt.close(fig)
        print(f"[perf] chart written to {out_path}")
        return out_path


# ---------------------------------------------------------------------------
# Reporters
# ---------------------------------------------------------------------------

class Reporter(ABC):
    """A place a judgement result is sent to."""

    @abstractmethod
    def emit(self, case: str, results: list[CheckResult], path: str | None) -> None:
        ...


class ConsoleReporter(Reporter):
    def emit(self, case, results, path):
        print("\n" + markdown_table(case, results) + "\n")


class AnnotationReporter(Reporter):
    """Post the result table plus any chart images to the build page.

    ``artifacts`` are uploaded right before annotating so the ``artifact://``
    links resolve as soon as the annotation renders.
    """

    def __init__(self, context: str = "performance-guard",
                 artifacts: Sequence[str] = ()):
        self.context = context
        self.artifacts = tuple(artifacts)

    @staticmethod
    def _agent() -> str | None:
        return shutil.which("buildkite-agent") or shutil.which("buildkite-agent.exe")

    def emit(self, case, results, path):
        if os.environ.get("BUILDKITE") != "true":
            return
        agent = self._agent()
        if not agent:
            return
        markdown = markdown_table(case, results)
        for artifact in self.artifacts:
            if not os.path.exists(artifact):
                continue
            subprocess.run([agent, "artifact", "upload", artifact], check=False)
            rel = os.path.relpath(artifact).replace("\\", "/")
            url = f"artifact://{rel}"
            # width="100%" lets the chart follow the annotation panel width;
            # the link opens the full-size artifact.
            markdown += (
                f'\n\n<a href="{url}"><img src="{url}" '
                f'alt="{case} chart" width="100%"></a>'
            )
        style = "success" if "**FAIL**" not in markdown else "error"
        subprocess.run(
            [agent, "annotate", "--append",
             "--style", style, "--context", self.context],
            input=markdown, text=True, check=False,
        )


class JsonReporter(Reporter):
    def emit(self, case, results, path):
        if not path:
            return
        with open(path, "w") as f:
            json.dump({
                "case": case,
                "results": [r.as_dict() for r in results],
                "pass": all(r.passed for r in results),
            }, f, indent=2)
        print(f"[perf] metrics written to {path}")


def _display_metric(metric: str) -> str:
    """Use the human label in tables; keep unknown (derived) names as-is."""
    trend = metric.endswith("_trend")
    base = metric[:-6] if trend else metric
    spec = METRICS_BY_NAME.get(base)
    label = spec.label if spec else base
    return f"{label} (trend)" if trend else label


def markdown_table(case, results: Iterable[CheckResult]) -> str:
    lines = [
        f"**Performance guard: `{case}`**",
        "",
        "| metric | actual | limit | result |",
        "|---|---|---|---|",
    ]
    for row in results:
        status = "PASS" if row.passed else "**FAIL**"
        lines.append(f"| {_display_metric(row.metric)} | {row.actual} | {row.limit} | {status} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Guard
# ---------------------------------------------------------------------------

class PerfGuard:
    """Runs every registered check for a case and fans out the results."""

    def __init__(self,
                 store: BaselineStore | None = None,
                 metrics: Sequence[MetricSpec] = DEFAULT_METRICS,
                 checks: dict[str, Check] | None = None,
                 renderer: ChartRenderer | None = None,
                 reporters: Sequence[Reporter] | None = None):
        self.store = store or BaselineStore()
        self.metrics = tuple(metrics)
        self.checks = dict(checks or CHECKS)
        self.renderer = renderer or QuadChart()
        self.reporters = tuple(reporters or (
            ConsoleReporter(), AnnotationReporter(), JsonReporter()))

    def evaluate(self, series: dict, baseline) -> list[CheckResult]:
        curves = (baseline or {}).get("curves") or {}
        results = []
        for spec in self.metrics:
            for check_name in spec.checks:
                check = self.checks.get(check_name)
                if check is None:
                    raise KeyError(f"unknown check {check_name!r} for {spec.name}")
                result = check.evaluate(spec, series.get(spec.name, []), curves)
                if result is not None:
                    results.append(result)
        return results


# ---------------------------------------------------------------------------
# Training + guard orchestration
# ---------------------------------------------------------------------------

class _Tee:
    def __init__(self, terminal, file):
        self.terminal = terminal
        self.file = file

    def write(self, text):
        self.terminal.write(text)
        self.file.write(text)

    def flush(self):
        self.terminal.flush()
        self.file.flush()


def run_guarded_training(case, train_args, num_gpus, megatron_model_type,
                         extra_env=None, num_rollout=None, guard=None):
    """Run training, then judge/plot/report and return the exit code.

    ``guard`` lets a test script pass a custom PerfGuard (extra metrics,
    different checks, another chart layout or reporter).
    """
    import vime.utils.external_utils.command_utils as U

    guard = guard or PerfGuard()

    out_dir = os.environ.get("PERF_OUT_DIR", os.path.join(os.getcwd(), "perf_output"))
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"perf_{case}.log")
    json_path = os.path.join(out_dir, f"perf_{case}.json")
    png_path = os.path.join(out_dir, f"perf_{case}.png")

    env = {
        "VIME_PLATFORM": "npu",
        "DISABLE_L2_CACHE": "1",
        "VLLM_USE_AOT_COMPILE": "0",
    }
    env.update(extra_env or {})

    print(f"[perf] case={case} gpus={num_gpus} rollout={num_rollout} log={log_path}")
    with open(log_path, "w") as log_file:
        old_stdout = sys.stdout
        sys.stdout = _Tee(old_stdout, log_file)
        try:
            U.execute_train(
                train_args=train_args,
                num_gpus_per_node=num_gpus,
                megatron_model_type=megatron_model_type,
                extra_env_vars=env,
            )
        finally:
            sys.stdout = old_stdout

    series = parse_metrics(log_path, guard.metrics)
    print(f"[perf] parsed {len(series.get('step_time', []))} steps")

    if os.environ.get("PERF_UPDATE_BASELINE") == "1":
        guard.store.save(case, series, train_args)
        return 0

    baseline = guard.store.load(case)
    if baseline is not None and \
            baseline.get("config_hash") != config_fingerprint(train_args):
        print("[perf] training parameters changed since the baseline was taken "
              f"({baseline.get('config_hash')} != "
              f"{config_fingerprint(train_args)}); re-calibrate with "
              "PERF_UPDATE_BASELINE=1")
        return 2
    if baseline is None:
        print(f"[perf] no baseline for {case}; band checks are skipped. Run once "
              "with PERF_UPDATE_BASELINE=1 on a known-good build first")

    results = guard.evaluate(series, baseline)
    for reporter in guard.reporters:
        reporter.emit(case, results, json_path if isinstance(reporter, JsonReporter)
                      else None)

    guard.renderer.render(case, series, baseline, results, png_path)

    if baseline is None:
        return 0
    return 0 if all(r.passed for r in results) else 1
