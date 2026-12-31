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

import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

HERE = os.path.dirname(os.path.abspath(__file__))
ANSI_RE = r"\x1b\[[0-9;]*m"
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
    MetricSpec(
        "step_time",
        r"perf/step_time':\s*([\d.]+)",
        "step_time (s)",
        checks=("ratio", "stability", "window"),
        tolerance=0.05,
    ),
    MetricSpec(
        "rollout_time",
        r"perf/rollout_time':\s*([\d.]+)",
        "rollout_time (s)",
        checks=("ratio",),
        tolerance=0.05,
    ),
    MetricSpec("train_time", r"perf/train_time':\s*([\d.]+)", "train_time (s)", checks=("ratio",), tolerance=0.05),
    MetricSpec(
        "update_weights_time",
        r"perf/update_weights_time':\s*([\d.]+)",
        "update_weights_time",
        checks=("ratio",),
        tolerance=0.05,
    ),
    MetricSpec(
        "tokens_per_gpu_per_sec",
        r"perf/tokens_per_gpu_per_sec':\s*([\d.]+)",
        "rollout tokens / gpu / s",
        checks=("ratio",),
        direction="higher",
        tolerance=0.05,
    ),
    MetricSpec(
        "actor_train_tok_per_s",
        r"perf/actor_train_tok_per_s':\s*([\d.]+)",
        "train tokens / s",
        checks=("ratio",),
        direction="higher",
        tolerance=0.05,
    ),
    MetricSpec(
        "raw_reward",
        r"rollout/raw_reward':\s*([\d.]+)",
        "raw_reward",
        checks=("mean_ratio",),
        direction="higher",
        tolerance=0.05,
    ),
    MetricSpec(
        "abs_diff",
        r"train_rollout_logprob_abs_diff':\s*([\d.]+)",
        "train_rollout_logprob_abs_diff",
        checks=("gate",),
        absolute=0.1,
        tolerance=0.10,
    ),
)

METRICS_BY_NAME = {spec.name: spec for spec in DEFAULT_METRICS}


def parse_metrics(log_path, specs: Sequence[MetricSpec] = DEFAULT_METRICS):
    """Return {metric: [per-step values]} parsed from the training log."""
    import re

    with open(log_path, encoding="utf-8", errors="ignore") as log:
        text = log.read()
    text = re.sub(ANSI_RE, "", text)
    return {spec.name: [float(m) for m in re.findall(spec.pattern, text)] for spec in specs}


MAX_STEPS = int(os.environ.get("PERF_MAX_STEPS", "20"))
WINDOW_SIZE = 5
WINDOW_LIMIT = 0.10
STABILITY_LIMIT = 0.03
SPEEDUP_EXEMPTION = 0.05
MODEL_TOLERANCES = {"qwen3_4B": {"update_weights_time": 0.10}}


def _limit_series(series):
    return {name: list(values)[:MAX_STEPS] for name, values in series.items()}


def _limit_baseline(baseline):
    if not baseline:
        return baseline
    limited = dict(baseline)
    limited["curves"] = _limit_series(baseline.get("curves") or {})
    return limited


# ---------------------------------------------------------------------------
# Judgement
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    metric: str
    actual: object
    limit: object
    passed: bool
    verdict: str = ""  # "pass" / "fail" / "inconclusive"; derived when empty
    violations: list[int] = field(default_factory=list)
    skipped: bool = False
    detail: dict = field(default_factory=dict)

    def result_verdict(self) -> str:
        return self.verdict or ("pass" if self.passed else "fail")

    def as_dict(self):
        return {
            "metric": self.metric,
            "actual": self.actual,
            "limit": self.limit,
            "pass": self.passed,
            "verdict": self.result_verdict(),
            "detail": self.detail,
        }


class Check(ABC):
    """A judgement rule. ``evaluate`` returns None when it cannot judge."""

    name: str = ""

    @abstractmethod
    def evaluate(self, spec: MetricSpec, series: Sequence[float], baseline_curves: dict) -> CheckResult | None: ...


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _var(values):
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    return sum((v - m) ** 2 for v in values) / (len(values) - 1)


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def _median(values: Sequence[float]) -> float:
    return _quantile(values, 0.5)


class BaselineStore:
    """Baselines live in the repo next to the test scripts."""

    def __init__(self, directory: str = None):
        self.directory = directory or os.environ.get("PERF_BASELINE_PATH") or HERE

    def path(self, case: str) -> str:
        name = os.environ.get("PERF_BASELINE_NAME") or f"test_{case}_baseline.json"
        return os.path.join(self.directory, name)

    def load(self, case: str):
        path = self.path(case)
        if not os.path.exists(path):
            return None
        with open(path) as f:
            data = json.load(f)
        print(f"[perf] baseline loaded from {path}")
        return data

    def save(self, case: str, metrics: dict, merge: bool = False) -> str:
        path = self.path(case)
        if merge and os.path.exists(path):
            with open(path) as f:
                previous = json.load(f).get("curves") or {}
            merged = {}
            for key, vals in metrics.items():
                prev_vals = previous.get(key) or []
                n = min(len(prev_vals), len(vals))
                merged[key] = [round(_median([prev_vals[i], vals[i]]), 4) for i in range(n)]
                merged[key] += [round(v, 4) for v in vals[n:]]
            metrics = merged

        payload = {
            "case": case,
            "curves": {k: [round(v, 4) for v in vals] for k, vals in metrics.items()},
        }
        path = self.path(case)
        os.makedirs(self.directory, exist_ok=True)
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        print(f"[perf] baseline written to {path}")
        return path


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

UNITS = {
    "step_time": "seconds",
    "rollout_time": "seconds",
    "train_time": "seconds",
    "update_weights_time": "seconds",
    "tokens_per_gpu_per_sec": "tokens/s/NPU",
    "actor_train_tok_per_s": "tokens/s",
    "raw_reward": "reward",
    "abs_diff": "logprob diff",
}


class ChartRenderer(ABC):
    """Renders the per-step curves; returns the produced image paths."""

    @abstractmethod
    def render(self, case: str, series: dict, baseline, results, out_path: str) -> list[str]: ...


class QuadChart(ChartRenderer):
    """Two equally sized columns of four plots, in the same order as the results."""

    groups = (
        ("time", ("step_time", "train_time", "rollout_time", "update_weights_time"), 4.5),
        ("throughput_accuracy", ("tokens_per_gpu_per_sec", "actor_train_tok_per_s", "abs_diff", "raw_reward"), 4.5),
    )

    # Tune only the display, independently of the performance gates.
    relative_range = 0.25
    max_expansion = 2.0

    @classmethod
    def _y_limits(cls, samples, guides=()):
        """Use both curves for relative variation. Keep guide lines in view."""
        low, high = min(samples), max(samples)
        spread = high - low
        mean = abs(_mean(samples))
        # A spread >= 25% of the mean needs no extra space. Cap the
        # expansion for very quiet curves so small changes stay visible.
        target = min(cls.max_expansion * spread, cls.relative_range * mean)
        if guides:
            low, high = min(low, min(guides)), max(high, max(guides))
        span = high - low or mean * cls.relative_range or 1.0
        extra = max(0.0, target - span) / 2
        return low - extra - 0.12 * span, high + extra + 0.18 * span

    def render(self, case, series, baseline, results, out_path):
        stem = os.path.splitext(out_path)[0]
        paths = []
        for label, panels, row_height in self.groups:
            path = f"{stem}_{label}.png"
            self._render_group(label, panels, row_height, case, series, baseline, results, path)
            paths.append(path)

        # Optional per-metric images (PERF_CHART_ARTIFACTS=all). By default
        # only the two grouped images are kept so the Artifacts tab stays
        # readable; the annotation always embeds the grouped ones.
        if os.environ.get("PERF_CHART_ARTIFACTS") == "all":
            for _, panels, row_height in self.groups:
                for name in panels:
                    single = f"{stem}_{name}.png"
                    self._render_group(name, (name,), row_height, case, series, baseline, results, single)
        return paths

    def _render_group(self, label, panels, row_height, case, series, baseline, results, out_path):
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from matplotlib.ticker import MaxNLocator
        except ImportError:
            print("[perf] matplotlib not available, skipping chart")
            return None

        curves = (baseline or {}).get("curves") or {}
        checks = {r.metric: r for r in results}
        failed = _failures(results)
        judged = {r.metric: "fail" if r.metric in failed else r.result_verdict() for r in results}
        verdicts = [judged[k] for k in panels if k in judged]
        overall = (
            "FAIL"
            if "fail" in verdicts
            else "INCONCLUSIVE" if "inconclusive" in verdicts else "PASS" if verdicts else "NOT CALIBRATED"
        )
        rows = len(panels)
        plt.rcParams.update(
            {
                "font.size": 10,
                "axes.titlesize": 11,
                "axes.labelsize": 9,
                "xtick.labelsize": 12,
                "ytick.labelsize": 12,
                "legend.fontsize": 8,
            }
        )
        fig, axes = plt.subplots(rows, 1, figsize=(14, row_height * rows), squeeze=False)
        axes = axes.ravel()
        heading = {"time": "Time", "throughput_accuracy": "Throughput & accuracy"}.get(label, label)
        fig.suptitle(f"{MODEL_NAMES.get(case, case)} · {heading} · {overall}", fontsize=16, fontweight="bold")

        for ax, name in zip(axes, panels, strict=True):
            spec = METRICS_BY_NAME.get(name)
            values = series.get(name, [])
            if not spec or not values:
                # Keep the slot so a missing metric does not silently shrink
                # the chart into a "swallowed" panel.
                ax.text(
                    0.5,
                    0.5,
                    f"no data: {name}",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=12,
                    color="gray",
                )
                ax.set_title(name, fontsize=13, fontweight="bold")
                ax.set_xticks([])
                ax.set_yticks([])
                continue

            base_curve = curves.get(name)
            samples = list(values)
            guides = []
            if base_curve:
                n = min(len(values), len(base_curve))
                ax.plot(range(n), base_curve[:n], color="#2563eb", lw=1.9, label="Baseline")
                samples.extend(base_curve[:n])
            ax.plot(range(len(values)), values, color="#ea580c", lw=1.9, marker=".", label="Current")

            if name == "step_time" and "step_time_window" in checks:
                window = checks["step_time_window"]
                d = window.detail
                ax.axvspan(
                    d["start"] - 0.45,
                    d["end"] + 0.45,
                    color="#fee2e2" if not window.passed else "#e0f2fe",
                    zorder=0,
                    label=f"Worst window {d['start']}-{d['end']}",
                )
                ends = range(WINDOW_SIZE, len(values))
                limits = [_mean(base_curve[i + 1 - WINDOW_SIZE : i + 1]) * window.limit for i in ends]
                ax.plot(ends, limits, color="#b45309", lw=1.5, ls=":", label="5-step limit (end step)")
                guides.extend(limits)
            if name in checks and "threshold" in checks[name].detail:
                detail = checks[name].detail
                limit = detail["baseline"] * detail["threshold"]
                ax.axhline(limit, color="#64748b", ls="--", lw=1.3, label=f"Mean gate {limit:.2f}")
                guides.append(limit)

            bottom, top = self._y_limits(samples, guides)
            ax.set_ylim(bottom, top)

            if spec.absolute is not None:
                if bottom <= spec.absolute <= top:
                    ax.axhline(spec.absolute, color="crimson", ls="--", lw=1, label=f"limit {spec.absolute}")
                else:
                    ax.text(
                        0.99,
                        0.02,
                        f"limit {spec.absolute} (off-scale)",
                        transform=ax.transAxes,
                        ha="right",
                        va="bottom",
                        fontsize=11,
                        color="crimson",
                    )

            title = ax.set_title(LABELS[name], loc="left", fontsize=15, color="#173554", fontweight="bold", pad=10)
            verdict = judged.get(name, "n/a")
            status = verdict.upper()
            if name in failed:
                status += " / " + ", ".join(failed[name])
            color, fill = {
                "pass": ("#046c4e", "#d1fae5"),
                "fail": ("#b42318", "#fee2e2"),
            }.get(verdict, ("#475569", "#e2e8f0"))
            ax.annotate(
                status,
                xy=(1, 0.5),
                xycoords=title,
                xytext=(12, 0),
                textcoords="offset points",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=color,
                annotation_clip=False,
                bbox=dict(boxstyle="round,pad=0.3", fc=fill, ec="none"),
            )
            ax.set_xlim(-0.4, len(values) - 0.6)
            ax.set_xlabel("Rollout step", fontsize=12)
            ax.set_ylabel(UNITS.get(name, ""), fontsize=12)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.25, color="gray", lw=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(fontsize=12, loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=3, frameon=False)

        # Keep the group title clear of long first-panel failure badges.
        fig.tight_layout(h_pad=1.5, rect=(0, 0, 1, 0.985))
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        print(f"[perf] chart written to {out_path}")
        return out_path


# ---------------------------------------------------------------------------
# Reporters
# ---------------------------------------------------------------------------


def _run_agent(args, input=None, timeout=120):
    """Run buildkite-agent without letting it block the job forever."""
    try:
        subprocess.run(args, input=input, encoding="utf-8", check=False, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError) as exc:
        print(f"[perf] {args[1]} failed: {exc}")


class Reporter(ABC):
    """A place a judgement result is sent to."""

    @abstractmethod
    def emit(
        self,
        case: str,
        results: list[CheckResult],
        path: str | None,
        localization: Sequence[CheckResult] = (),
        overall: str | None = None,
        artifacts: Sequence[str] = (),
    ) -> None: ...


class ConsoleReporter(Reporter):
    def emit(self, case, results, path, localization=(), overall=None, artifacts=()):
        print("\n" + markdown_table(case, results, localization, overall) + "\n")


def _params_table_html(params, parallel_params):
    parts = []
    if parallel_params:
        parts.extend(
            [
                "<h3>Parallelism</h3>",
                '<table class="col-12 left-align"><tr><th>Dimension</th><th>Training (Megatron)</th>'
                "<th>Inference (vLLM) · per engine</th></tr>",
            ]
        )
        for dim, training, inference in parallel_params:
            parts.append(
                f"<tr><td>{html.escape(dim)}</td><td>{html.escape(str(training))}</td>"
                f"<td>{html.escape(str(inference))}</td></tr>"
            )
        parts.append("</table>")
    if params:
        parts.append('<h4>Run parameters</h4><table class="col-12">')
        # Curve-only archives carry long file names and no parallelism metadata.
        pairs = 2 if parallel_params else 1
        for i in range(0, len(params), pairs):
            cells = "".join(
                f'<td>{html.escape(key)}</td><td class="bold">{html.escape(str(value))}</td>'
                for key, value in params[i : i + pairs]
            )
            parts.append(f"<tr>{cells}</tr>")
        parts.append("</table>")
    return "\n".join(parts)


def _report_row(cells):
    # Buildkite permits Basscss flex and responsive widths. Leave blank lines
    # around each cell's content so CommonMark parses the metric tables.
    if len(cells) < 2:
        return "".join(cells)
    columns = "\n".join(
        f'<div class="col-12 lg-col-6"><div class="px1 overflow-auto">\n\n{cell}\n\n</div></div>' for cell in cells
    )
    return f'<div class="flex flex-wrap items-start">\n{columns}\n</div>'


def _job_details(case, status, summary, body):
    """Keep the pipeline's job label intact, including script names and run IDs."""
    label = os.environ.get("BUILDKITE_LABEL", "").strip() or case
    label = html.escape(" ".join(label.splitlines()))
    color = {"pass": "green", "fail": "red", "baseline": "blue"}.get(status, "orange")
    # Blank lines separate the raw HTML blocks from the Markdown tables inside.
    return (
        "<details>\n<summary>"
        f'<span class="bg-{color} white px1 mr2">{html.escape(status.upper())}</span>'
        f'<span class="inline-block md-col-5 bold pr2">{label}</span> '
        f"{html.escape(summary)}</summary>\n\n{body}\n\n</details>"
    )


def job_metrics(results, labels=None):
    """Return the failed/total main metrics and the most relevant changes."""
    labels = labels or LABELS
    rows = {row.metric: row for row in results}
    failed = _failures(rows.values())
    count = sum(name in rows for name in LABELS)
    if not count:
        return 0, 0, []
    parts = []
    for name, reasons in list(failed.items())[:2]:
        metric = labels.get(name, name)
        if name == "step_time" and reasons != ["Mean"]:
            metric += f" ({', '.join(reasons)})"
        elif name in rows and "ratio" in rows[name].detail:
            metric += f" {rows[name].detail['ratio'] - 1:+.2%}"
        parts.append(metric)
    if not failed and "step_time" in rows:
        parts.append(f"{labels['step_time']} {rows['step_time'].detail['ratio'] - 1:+.2%}")
    return len(failed), count, parts


class AnnotationReporter(Reporter):
    """Post one collapsible report per job, including its tables and artifact images."""

    def __init__(
        self,
        context: str = "performance-guard",
        artifacts: Sequence[str] = (),
        scope: str | None = None,
        params: Sequence[tuple[str, str | int | float]] | None = None,
        parallel_params: Sequence[tuple[str, str | int, str | int]] | None = None,
    ):
        self.context = context
        self.artifacts = tuple(artifacts)
        self.params = list(params or ())
        self.parallel_params = list(parallel_params or ())
        # "job" posts one panel per step: it shows on the step page and in the
        # build's Annotations tab (labelled by job), so there is no duplicate.
        # "build" keeps it only on the build page; "both" posts two copies.
        self.scope = scope or os.environ.get("PERF_ANNOTATION_SCOPE", "job")

    @staticmethod
    def _agent() -> str | None:
        return shutil.which("buildkite-agent") or shutil.which("buildkite-agent.exe")

    def render_body(self, table, artifacts):
        # Artifacts are published by the step's artifact_paths. The annotation
        # embeds the chart images via artifact:// links, which Buildkite
        # resolves when the annotation is viewed.
        images = []
        for artifact in artifacts or self.artifacts:
            if not os.path.exists(artifact):
                continue
            name = os.path.basename(artifact)
            if not name.lower().endswith((".png", ".jpg", ".jpeg", ".svg")):
                continue
            rel = os.path.relpath(artifact).replace("\\", "/")
            url = html.escape(f"artifact://{rel}")
            images.append(f'<a href="{url}"><img src="{url}" alt="{html.escape(name)}" width="100%"></a>')
        config = _params_table_html(self.params, self.parallel_params)
        top = _report_row([table, config]) if config else table
        return top + "\n\n" + _report_row(images) if images else top

    def emit(self, case, results, path, localization=(), overall=None, artifacts=()):
        if os.environ.get("BUILDKITE") != "true":
            return
        agent = self._agent()
        if not agent:
            return
        markdown = self.render_body(markdown_table(case, results, localization, overall, full_width=True), artifacts)
        if overall is None:
            verdicts = [r.result_verdict() for r in results]
            overall = "fail" if "fail" in verdicts else ("inconclusive" if "inconclusive" in verdicts else "pass")
        style = {"fail": "error", "inconclusive": "warning"}.get(overall, "success")
        failed, count, changes = job_metrics(results)
        if failed > 2:
            changes.append(f"+{failed - 2} more")
        summary = " · ".join([f"{failed}/{count} failed", *changes]) if count else "No metrics"
        markdown = _job_details(case, overall, summary, markdown)
        scopes = ["build", "job"] if self.scope == "both" else [self.scope]
        for scope in scopes:
            _run_agent(
                [agent, "annotate", "--append", "--scope", scope, "--style", style, "--context", self.context],
                input=markdown,
            )

    def emit_images(self, case, artifacts, context=None, style="info"):
        """Post only the chart images, without a comparison table.

        Calibration runs have no baseline to compare against, so the annotation
        shows the single-curve charts and nothing else.
        """
        if os.environ.get("BUILDKITE") != "true":
            return
        agent = self._agent()
        if not agent:
            return
        markdown = f"**{case} baseline calibrated** (single curve, no comparison)"
        for artifact in artifacts or self.artifacts:
            if not os.path.exists(artifact):
                continue
            name = os.path.basename(artifact)
            if not name.lower().endswith((".png", ".jpg", ".jpeg", ".svg")):
                continue
            rel = os.path.relpath(artifact).replace("\\", "/")
            url = f"artifact://{rel}"
            markdown += f'\n\n<a href="{url}"><img src="{url}" alt="{name}" width="50%"></a>'
        markdown = _job_details(case, "baseline", "No comparison", markdown)
        scopes = ["build", "job"] if self.scope == "both" else [self.scope]
        for scope in scopes:
            _run_agent(
                [
                    agent,
                    "annotate",
                    "--append",
                    "--scope",
                    scope,
                    "--style",
                    style,
                    "--context",
                    context or self.context,
                ],
                input=markdown,
            )


class JsonReporter(Reporter):
    def emit(self, case, results, path, localization=(), overall=None, artifacts=()):
        if not path:
            return
        with open(path, "w") as f:
            json.dump(
                {
                    "case": case,
                    "results": [r.as_dict() for r in results],
                    "localization": [r.as_dict() for r in localization],
                    "overall": overall,
                },
                f,
                indent=2,
            )
        print(f"[perf] metrics written to {path}")


MODEL_NAMES = {"qwen3_4B": "Qwen3-4B", "qwen3_30B_A3B": "Qwen3-30B-A3B", "qwen3_5_35B_A3B": "Qwen3.5-35B-A3B"}
LABELS = {
    "step_time": "Step time",
    "train_time": "Train time",
    "rollout_time": "Rollout time",
    "update_weights_time": "update_weights_time",
    "tokens_per_gpu_per_sec": "Rollout tok/s/NPU",
    "actor_train_tok_per_s": "Actor tok/s",
    "abs_diff": "Logprob gap (max)",
    "raw_reward": "Reward (mean)",
}
SUBCHECKS = {"step_time_stability": "Stability", "step_time_window": "Window"}


def _failures(results):
    failures = {}
    for row in results:
        if not row.passed:
            name = row.metric
            parent = "step_time" if name in SUBCHECKS else name
            failures.setdefault(parent, []).append(SUBCHECKS.get(name, "Max" if name == "abs_diff" else "Mean"))
    return failures


def markdown_table(case, results, localization=(), overall=None, *, full_width=False):
    rows = {row.metric: row for row in results}
    failed = _failures(rows.values())
    overall = overall or ("fail" if failed else "pass" if rows else "inconclusive")
    model = MODEL_NAMES.get(case, case)
    count = sum(name in rows for name in LABELS)
    lines = [f"### {model} · {overall.upper()}", "", f"**{len(failed)} of {count} metrics failed**"]
    if "step_time" in rows:
        n = rows["step_time"].detail["n"]
        lines[-1] += f" · {n + 1} rollouts · {n} timed steps · warmup at step 0"
    if failed:
        lines += [
            "",
            "**Regressions**  "
            + " · ".join(
                f"{LABELS[k]} ({', '.join(v)})" if k == "step_time" else LABELS.get(k, k) for k, v in failed.items()
            ),
        ]

    headings = ("Metric", "Baseline", "Current", "Change", "Gate", "Result")
    table_rows = []

    def write_table(title):
        lines.extend(["", f"#### {title}", ""])
        if full_width:
            lines.append('<table class="col-12">')
            for index, cells in enumerate([headings, *table_rows]):
                tag = "th" if index == 0 else "td"
                fields = []
                for i, cell in enumerate(cells):
                    align = "left-align" if i in (0, 5) else "right-align"
                    fields.append(f'<{tag} class="{align}">{cell}</{tag}>')
                lines.append("<tr>" + "".join(fields) + "</tr>")
            lines.append("</table>")
        else:
            lines.extend(["| " + " | ".join(headings) + " |", "|:---|---:|---:|---:|---:|:---|"])
            lines.extend("| " + " | ".join(row) + " |" for row in table_rows)
        table_rows.clear()

    def add(label, base, current, delta, gate, reasons):
        status = '<span class="bg-green white px1">PASS</span>'
        if reasons:
            suffix = " · " + ", ".join(reasons) if label == LABELS["step_time"] else ""
            status = '<span class="bg-red white px1">FAIL</span>' + suffix
            delta = f"<strong>{delta}</strong>" if full_width else f"**{delta}**"
        table_rows.append((label, base, current, delta, gate, status))

    for name, label in LABELS.items():
        if name not in rows:
            continue
        row = rows[name]
        d = row.detail
        b, c = d["baseline"], d["candidate"]
        if name == "abs_diff":
            add(label, f"{b:.5f}", f"{c:.5f}", f"{c - b:+.5f}", f"≤ {row.limit:g}", failed.get(name))
            continue
        fmt = ".4f" if name == "raw_reward" else ".3f" if name == "update_weights_time" else ".2f"
        unit = " s" if name.endswith("_time") else ""
        limit = d.get("threshold", RewardMeanCheck.floor)
        gate = ("≤ " if limit > 1 else "≥ ") + f"{limit - 1:+.0%}"
        add(label, format(b, fmt) + unit, format(c, fmt) + unit, f"{d['ratio'] - 1:+.2%}", gate, failed.get(name))
    write_table("Performance overview")
    if "raw_reward" in rows:
        samples = rows["raw_reward"].detail["n"]
        lines.extend(
            [
                "",
                f"Reward mean uses the first {samples} positive values from each run, including step 0 when positive.",
            ]
        )
    if "step_time_window" in rows:
        for name, label in [
            ("step_time", "Mean"),
            ("step_time_stability", "Stability"),
            ("step_time_window", "Worst window"),
        ]:
            row = rows[name]
            d = row.detail
            b, c = d["baseline"], d["candidate"]
            reasons = [] if row.passed else [label]
            if name == "step_time_stability":
                add(
                    label, f"{b:.2%}", f"{c:.2%}", f"{100 * d['delta']:+.2f} pp", f"≤ +{100 * row.limit:g} pp", reasons
                )
            else:
                if name == "step_time_window":
                    label += f" · steps {d['start']}–{d['end']}"
                add(
                    label,
                    f"{b:.2f} s",
                    f"{c:.2f} s",
                    f"{d['ratio'] - 1:+.2%}",
                    f"≤ {d.get('threshold', row.limit) - 1:+.0%}",
                    reasons,
                )
        write_table("Step time · steady state")
        lines.extend(
            [
                "",
                f"Stability measures mean absolute step-to-step change / mean time. Exempt when mean time improves by more than {SPEEDUP_EXEMPTION:.0%}.",
            ]
        )
    return "\n".join(lines)


class PerfGuard:
    """Runs every registered check for a case and fans out the results."""

    def __init__(
        self,
        store: BaselineStore | None = None,
        metrics: Sequence[MetricSpec] = DEFAULT_METRICS,
        checks: dict[str, Check] | None = None,
        renderer: ChartRenderer | None = None,
        reporters: Sequence[Reporter] | None = None,
    ):
        self.store = store or BaselineStore()
        self.metrics = tuple(metrics)
        self.checks = dict(checks or CHECKS)
        self.renderer = renderer or QuadChart()
        self.reporters = tuple(reporters or (ConsoleReporter(), AnnotationReporter(), JsonReporter()))

    def evaluate(self, series: dict, baseline) -> list[CheckResult]:
        curves = (baseline or {}).get("curves") or {}
        results = []
        if baseline:
            n = len(series.get("step_time", []))
            if n < WINDOW_SIZE + 1:
                raise ValueError("Too few rollouts for the steady-state window")
            for spec in self.metrics:
                for source, data in (("current", series), ("baseline", curves)):
                    vals = data.get(spec.name, [])
                    if len(vals) != n or not all(math.isfinite(v) for v in vals):
                        raise ValueError(f"{source} {spec.name}: expected {n} finite values, found {len(vals)}")
                    if spec.name not in ("abs_diff", "raw_reward") and min(vals) <= 0:
                        raise ValueError(f"{source} {spec.name}: expected positive values")
        overrides = MODEL_TOLERANCES.get((baseline or {}).get("case"), {})
        for spec in self.metrics:
            if not baseline:
                continue
            if spec.name in overrides:
                spec = replace(spec, tolerance=overrides[spec.name])
            for check_name in spec.checks:
                check = self.checks.get(check_name)
                if check is None:
                    raise KeyError(f"unknown check {check_name!r} for {spec.name}")
                result = check.evaluate(spec, series.get(spec.name, []), curves)
                if result is not None:
                    results.append(result)
        self.last_results = results
        self.localization = []
        return results

    @property
    def overall(self) -> str:
        verdicts = [r.result_verdict() for r in getattr(self, "last_results", [])]
        if "fail" in verdicts:
            return "fail"
        if not verdicts:
            return "inconclusive"
        return "pass"


# ---------------------------------------------------------------------------
# Training + guard orchestration
# ---------------------------------------------------------------------------


class _FdTee:
    """Mirror fd 1/2 to the terminal and keep only metric lines on disk."""

    def __init__(self, log_path):
        self._log = open(log_path, "wb", buffering=0)
        self._pattern = re.compile("|".join(f"(?:{spec.pattern})" for spec in DEFAULT_METRICS))
        self._saved_stdout = os.dup(1)
        self._saved_stderr = os.dup(2)
        read_fd, write_fd = os.pipe()
        os.dup2(write_fd, 1)
        os.dup2(write_fd, 2)
        os.close(write_fd)
        self._thread = threading.Thread(target=self._pump, args=(read_fd,), daemon=True)
        self._thread.start()

    def _pump(self, read_fd):
        pending = b""
        with os.fdopen(read_fd, "rb", buffering=0) as source:
            while True:
                chunk = source.read(65536)
                if not chunk:
                    break
                try:
                    os.write(self._saved_stdout, chunk)
                except OSError:
                    pass
                pending += chunk
                lines = pending.split(b"\n")
                pending = lines.pop()
                for line in lines:
                    self._write_metric(line)
        if pending:
            self._write_metric(pending)

    def _write_metric(self, raw):
        text = raw.decode("utf-8", errors="ignore")
        if self._pattern.search(text):
            self._log.write(raw + b"\n")

    def stop(self):
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(self._saved_stdout, 1)
        os.dup2(self._saved_stderr, 2)
        self._thread.join(timeout=30)
        os.close(self._saved_stdout)
        os.close(self._saved_stderr)
        self._log.close()


def run_guarded_training(
    case, train_args, num_gpus, megatron_model_type, extra_env=None, num_rollout=None, guard=None
):
    """Run training, then judge/plot/report and return the exit code.

    ``guard`` lets a test script pass a custom PerfGuard (extra metrics,
    different checks, another chart layout or reporter).
    """
    import vime.utils.external_utils.command_utils as U

    out_dir = os.environ.get("PERF_OUT_DIR", os.path.join(os.getcwd(), "perf_output"))
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"perf_{case}.log")
    json_path = os.path.join(out_dir, f"perf_{case}.json")
    png_path = os.path.join(out_dir, f"perf_{case}.png")

    guard = guard or PerfGuard(
        reporters=(
            ConsoleReporter(),
            JsonReporter(),
            AnnotationReporter(),
        )
    )

    env = {
        "VIME_PLATFORM": "npu",
        "DISABLE_L2_CACHE": "1",
        "VLLM_USE_AOT_COMPILE": "0",
    }
    env.update(extra_env or {})

    print(f"[perf] case={case} gpus={num_gpus} rollout={num_rollout} log={log_path}")
    tee = _FdTee(log_path)
    try:
        U.execute_train(
            train_args=train_args,
            num_gpus_per_node=num_gpus,
            megatron_model_type=megatron_model_type,
            extra_env_vars=env,
        )
    finally:
        tee.stop()

    series = _limit_series(parse_metrics(log_path, guard.metrics))
    print(f"[perf] parsed {len(series.get('step_time', []))} steps")

    baseline = _limit_baseline(guard.store.load(case))
    if baseline is None:
        guard.store.save(case, series, merge=os.environ.get("PERF_BASELINE_MERGE") == "1")
        charts = guard.renderer.render(case, series, None, [], png_path) or []
        for reporter in guard.reporters:
            if isinstance(reporter, AnnotationReporter):
                reporter.emit_images(case, charts)
        return 0

    results = guard.evaluate(series, baseline)
    charts = guard.renderer.render(case, series, baseline, results, png_path) or []
    files = list(charts) + [json_path]
    if os.path.exists(log_path):
        files.append(log_path)
    for reporter in guard.reporters:
        reporter.emit(
            case,
            results,
            json_path if isinstance(reporter, JsonReporter) else None,
            guard.localization,
            guard.overall,
            files,
        )

    if os.environ.get("PERF_UPDATE_BASELINE") == "1" and guard.overall == "pass":
        guard.store.save(case, series, merge=os.environ.get("PERF_BASELINE_MERGE") == "1")
    return 1 if guard.overall == "fail" else 0


# ---------------------------------------------------------------------------
# Calculation per the "性能看护计算方式" document (binary pass/fail)
# ---------------------------------------------------------------------------

NOISE_BAND = 0.01


def _ratio_result(spec, cand, base, ratio, verdict, extra, **detail):
    payload = {
        "candidate": round(_mean(cand), 4),
        "baseline": round(_mean(base), 4),
        "ratio": round(ratio, 4),
        "extra": extra,
    }
    payload.update(detail)
    return CheckResult(
        metric=spec.name,
        actual=f"R={ratio:.4f}",
        limit=detail.get("threshold", 0.95),
        passed=verdict == "pass",
        verdict=verdict,
        detail=payload,
    )


class MeanRatioCheck(Check):
    """Compare matched steady-state time or throughput, excluding rollout 0."""

    name = "ratio"

    def evaluate(self, spec, series, curves):
        cand, base = series[1:], curves[spec.name][1:]
        ratio = _mean(cand) / _mean(base)
        higher = spec.direction == "higher"
        limit = 1 - spec.tolerance if higher else 1 + spec.tolerance
        ok = ratio >= limit if higher else ratio <= limit
        return _ratio_result(
            spec, cand, base, ratio, "pass" if ok else "fail", f"mean ratio={ratio:.4f}", threshold=limit, n=len(cand)
        )


def _jitter(values):
    return _mean([abs(values[i] - values[i - 1]) for i in range(1, len(values))]) / _mean(values)


class StabilityCheck(Check):
    name = "stability"

    def evaluate(self, spec, series, curves):
        cand, base = series[1:], curves[spec.name][1:]
        current, reference = _jitter(cand), _jitter(base)
        delta = current - reference
        faster = _mean(cand) < (1 - SPEEDUP_EXEMPTION) * _mean(base)
        ok = delta <= STABILITY_LIMIT or faster
        return CheckResult(
            "step_time_stability",
            delta,
            STABILITY_LIMIT,
            ok,
            detail=dict(
                candidate=current,
                baseline=reference,
                delta=delta,
                exempt=faster and delta > STABILITY_LIMIT,
                n=len(cand),
            ),
        )


class WindowCheck(Check):
    name = "window"

    def evaluate(self, spec, series, curves):
        base = curves[spec.name]
        windows = []
        for start in range(1, len(series) - WINDOW_SIZE + 1):
            stop = start + WINDOW_SIZE
            current, reference = _mean(series[start:stop]), _mean(base[start:stop])
            windows.append((current / reference, start, current, reference))
        ratio, start, current, reference = max(windows, key=lambda w: w[0])
        return CheckResult(
            "step_time_window",
            ratio,
            1 + WINDOW_LIMIT,
            ratio <= 1 + WINDOW_LIMIT,
            detail=dict(
                candidate=current,
                baseline=reference,
                ratio=ratio,
                start=start,
                end=start + WINDOW_SIZE - 1,
                n=WINDOW_SIZE,
            ),
        )


class RewardMeanCheck(Check):
    """Legacy demo reward mean over positive values, including step 0."""

    name = "mean_ratio"
    floor = 0.95

    def evaluate(self, spec, series, curves):
        cand = [v for v in series if v and v > 0]
        base = [v for v in (curves.get(spec.name) or []) if v and v > 0]
        n = min(len(cand), len(base))
        if n < 1:
            return None
        cand, base = cand[:n], base[:n]
        ratio = _mean(cand) / _mean(base)
        noise = abs(ratio - 1) < NOISE_BAND
        if noise:
            verdict, note = "pass", "within noise (+/-1%)"
        elif ratio < self.floor:
            verdict, note = "fail", f"R < {self.floor}"
        else:
            verdict, note = "pass", f"R >= {self.floor}"
        extra = f"mean ratio={ratio:.3f} ({note})"
        return _ratio_result(spec, cand, base, ratio, verdict, extra, threshold=self.floor, noise=noise, n=n)


class AbsDiffGateCheck(Check):
    name = "gate"

    def evaluate(self, spec, series, curves):
        current = max(series)
        return CheckResult(
            spec.name,
            current,
            spec.absolute,
            current <= spec.absolute,
            detail=dict(candidate=current, baseline=max(curves[spec.name]), n=len(series)),
        )


CHECKS = {
    c.name: c for c in (MeanRatioCheck(), StabilityCheck(), WindowCheck(), RewardMeanCheck(), AbsDiffGateCheck())
}
