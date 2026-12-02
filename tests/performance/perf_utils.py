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
import math
import os
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Iterable, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
ANSI_RE = r"\x1b\[[0-9;]*m"
WINDOW = (5, 15)
# Filled by PerfGuard.evaluate so cross-metric checks (reward joint
# constraints) can see series other than their own.
_CHECK_CONTEXT: dict = {}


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
    # Trendless metrics get a wider y range so the noise reads as a wavy line.
    flat: bool = False


DEFAULT_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("step_time", r"perf/step_time':\s*([\d.]+)", "step_time (s)", checks=("ratio",), tolerance=0.05),
    MetricSpec(
        "rollout_time", r"perf/rollout_time':\s*([\d.]+)", "rollout_time (s)", checks=("ratio",), tolerance=0.05
    ),
    MetricSpec("train_time", r"perf/train_time':\s*([\d.]+)", "train_time (s)", checks=("ratio",), tolerance=0.05),
    MetricSpec(
        "update_weights_time",
        r"perf/update_weights_time':\s*([\d.]+)",
        "update_weights (s)",
        checks=("weight",),
        tolerance=0.05,
        flat=True,
    ),
    MetricSpec(
        "tokens_per_gpu_per_sec",
        r"perf/tokens_per_gpu_per_sec':\s*([\d.]+)",
        "rollout tokens / gpu / s",
        checks=("mean_ratio",),
        direction="higher",
        tolerance=0.05,
        flat=True,
    ),
    MetricSpec(
        "actor_train_tok_per_s",
        r"perf/actor_train_tok_per_s':\s*([\d.]+)",
        "train tokens / s",
        checks=("mean_ratio",),
        direction="higher",
        tolerance=0.05,
        flat=True,
    ),
    MetricSpec(
        "abs_diff",
        r"train_rollout_logprob_abs_diff':\s*([\d.]+)",
        "train_rollout_logprob_abs_diff",
        checks=("gate",),
        absolute=0.1,
        tolerance=0.10,
        flat=True,
    ),
    MetricSpec(
        "raw_reward",
        r"rollout/raw_reward':\s*([\d.]+)",
        "raw_reward",
        checks=("auc",),
        direction="higher",
        tolerance=0.05,
    ),
    # Series used only by the reward joint constraints and the chart.
    MetricSpec("response_len", r"response_len/mean':\s*([\d.]+)", "response_len (mean)", checks=()),
    MetricSpec("kl", r"train/kl_loss':\s*([-\d.eE+]+)", "kl_loss", checks=(), panel=False),
    MetricSpec("entropy", r"rollout/entropy':\s*([-\d.eE+]+)", "entropy", checks=(), panel=False),
)

METRICS_BY_NAME = {spec.name: spec for spec in DEFAULT_METRICS}


def parse_metrics(log_path, specs: Sequence[MetricSpec] = DEFAULT_METRICS):
    """Return {metric: [per-step values]} parsed from the training log."""
    import re

    text = open(log_path, encoding="utf-8", errors="ignore").read()
    text = re.sub(ANSI_RE, "", text)
    return {spec.name: [float(m) for m in re.findall(spec.pattern, text)] for spec in specs}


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
    """Always save this run's baseline; compare only when one was downloaded.

    ``save()`` writes to PERF_BASELINE_PATH so the file can be uploaded as an
    artifact. When a build UUID is supplied, the pinned baseline is downloaded
    into PERF_BASELINE_DIR and ``load()`` reads that copy first.
    """

    def __init__(self, directory: str = None):
        self.directory = directory or os.environ.get("PERF_BASELINE_PATH") or HERE
        downloaded = os.environ.get("PERF_BASELINE_DIR")
        self.load_dirs = [downloaded, self.directory, HERE] if downloaded else [self.directory, HERE]

    def path(self, case: str) -> str:
        return os.path.join(self.directory, f"{case}.baseline.json")

    def load(self, case: str):
        seen = set()
        for directory in self.load_dirs:
            if directory in seen:
                continue
            seen.add(directory)
            path = os.path.join(directory, f"{case}.baseline.json")
            if not os.path.exists(path):
                continue
            with open(path) as f:
                data = json.load(f)
            print(f"[perf] baseline loaded from {path}")
            return data
        return None

    def save(self, case: str, metrics: dict, train_args: str, merge: bool = False) -> str:
        import datetime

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
            "updated_at": datetime.date.today().isoformat(),
            "commit": os.environ.get("BUILDKITE_COMMIT", "")[:8],
            "build_number": os.environ.get("BUILDKITE_BUILD_NUMBER", ""),
            "build_id": os.environ.get("BUILDKITE_BUILD_ID", ""),
            "config_hash": config_fingerprint(train_args),
            "curves": {k: [round(v, 4) for v in vals] for k, vals in metrics.items()},
        }
        path = self.path(case)
        os.makedirs(self.directory, exist_ok=True)
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        print(f"[perf] baseline written to {path}")
        print(f"[perf] calibration build number={payload['build_number']} " f"id={payload['build_id']}", flush=True)
        return path


def prepare_baseline_from_artifact():
    """Download the baseline artifact of PERF_BASELINE_BUILD, if requested.

    The download lands in PERF_BASELINE_DOWNLOAD_DIR (default:
    ``./perf_output/_baseline/build_<uuid>``), not in HF_HOME, so the job
    machine keeps the baselines next to its other perf output.
    """
    build = os.environ.get("PERF_BASELINE_BUILD")
    if not build:
        return
    path = os.environ.get("PERF_BASELINE_PATH")
    if not path:
        print("[perf] PERF_BASELINE_PATH not set; using the repository baseline", flush=True)
        return
    if os.environ.get("PERF_BASELINE_DIR"):
        return
    import shutil

    root = os.environ.get("PERF_BASELINE_DOWNLOAD_DIR") or os.path.join(os.getcwd(), "perf_output", "_baseline")
    dest = os.path.join(root, f"build_{build}")
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest, exist_ok=True)
    query = f"{path}/*.baseline.json"
    cmd = ["buildkite-agent", "artifact", "download", query, dest, "--build", build]
    print(f"[perf] baseline build={build}, downloading {query} -> {dest}", flush=True)
    try:
        subprocess.run(cmd, check=True)
    except Exception as exc:
        print(f"[perf] baseline download failed: {exc}", flush=True)
        if build.isdigit():
            print(
                "[perf] PERF_BASELINE_BUILD must be the build UUID "
                "(BUILDKITE_BUILD_ID), not the build number; copy it from that "
                "build's Environment tab",
                flush=True,
            )
        return
    directory = os.path.join(dest, *path.split("/"))
    if os.path.isdir(directory) and any(n.endswith(".baseline.json") for n in os.listdir(directory)):
        os.environ["PERF_BASELINE_DIR"] = directory
        print(f"[perf] baseline artifact saved to {directory}", flush=True)
        return
    print(f"[perf] no *.baseline.json in the artifact of build {build}")


def config_fingerprint(train_args: str) -> str:
    """Hash the training parameters, ignoring the rollout count."""
    import re

    normalized = re.sub(r"--num-rollout\s+\d+", "--num-rollout N", train_args)
    return hashlib.sha1(normalized.encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

UNITS = {
    "step_time": "seconds",
    "rollout_time": "seconds",
    "train_time": "seconds",
    "update_weights_time": "seconds",
    "tokens_per_gpu_per_sec": "tokens/s/gpu",
    "actor_train_tok_per_s": "tokens/s",
    "raw_reward": "reward",
    "abs_diff": "logprob diff",
}


class ChartRenderer(ABC):
    """Renders the per-step curves; returns the produced image paths."""

    @abstractmethod
    def render(self, case: str, series: dict, baseline, results, out_path: str) -> list[str]: ...


class QuadChart(ChartRenderer):
    """Three charts so each one stays readable in the annotation panel."""

    groups = (
        ("time", ("step_time", "rollout_time", "train_time", "update_weights_time"), 4.2),
        ("throughput", ("tokens_per_gpu_per_sec", "actor_train_tok_per_s"), 4.0),
        ("quality", ("raw_reward", "abs_diff"), 4.0),
    )

    def render(self, case, series, baseline, results, out_path):
        stem = os.path.splitext(out_path)[0]
        paths = []
        for label, panels, row_height in self.groups:
            path = f"{stem}_{label}.png"
            self._render_group(label, panels, row_height, case, series, baseline, results, path)
            paths.append(path)

        # Optional per-metric images (PERF_CHART_ARTIFACTS=all). By default
        # only the three grouped images are kept so the Artifacts tab stays
        # readable; the annotation always embeds the grouped ones.
        if os.environ.get("PERF_CHART_ARTIFACTS") == "all":
            for _, panels, _ in self.groups:
                for name in panels:
                    single = f"{stem}_{name}.png"
                    self._render_group(name, (name,), 3.0, case, series, baseline, results, single)
        return paths

    def _render_group(self, label, panels, row_height, case, series, baseline, results, out_path):
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("[perf] matplotlib not available, skipping chart")
            return None

        curves = (baseline or {}).get("curves") or {}
        judged = {r.metric: r.result_verdict() for r in results}
        verdicts = list(judged.values())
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
                "xtick.labelsize": 9,
                "ytick.labelsize": 9,
                "legend.fontsize": 8,
            }
        )
        fig, axes = plt.subplots(rows, 1, figsize=(12, row_height * rows), squeeze=False)
        axes = axes.ravel()
        fig.suptitle(f"{case} {label} - {overall}", fontsize=13, fontweight="bold")

        for ax, name in zip(axes, panels):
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
            plotted = list(values)
            if base_curve:
                n = min(len(values), len(base_curve))
                ax.plot(range(n), base_curve[:n], color="#4c78a8", lw=1.1, label="baseline")
                plotted.extend(base_curve[:n])
            ax.plot(range(len(values)), values, color="#c0392b", lw=1.1, ls="--", label="new")

            lo, hi = min(plotted), max(plotted)
            span = hi - lo
            if span <= 0:
                span = abs(hi) * 0.1 or 1.0
            if spec.flat:
                data_mean = _mean(plotted)
                data_sd = math.sqrt(_var(plotted))
                half = max(5.0 * data_sd, span * 0.5, 1e-9)
                lower = data_mean - half
                if min(plotted) >= 0:
                    lower = max(0.0, lower)
                ax.set_ylim(lower, data_mean + half)
            else:
                ax.set_ylim(lo - 0.06 * span, hi + 0.12 * span)

            if spec.absolute is not None:
                lo, hi = min(values), max(values)
                span = max(hi - lo, 1e-12)
                if spec.absolute <= hi + 3 * span:
                    ax.axhline(spec.absolute, color="crimson", ls="--", lw=1, label=f"limit {spec.absolute}")
                else:
                    ax.text(
                        0.99,
                        0.02,
                        f"limit {spec.absolute} (off-scale)",
                        transform=ax.transAxes,
                        ha="right",
                        va="bottom",
                        fontsize=8,
                        color="crimson",
                    )

            ax.set_title(
                f"{spec.label}  [{judged.get(name, 'n/a').upper()}]", loc="left", fontsize=11, fontweight="bold"
            )
            ax.set_xlabel("rollout step", fontsize=9)
            ax.set_ylabel(UNITS.get(name, ""), fontsize=9)
            ax.grid(alpha=0.25, color="gray", lw=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(fontsize=8, loc="upper right", framealpha=0.9)

        fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=1.5)
        fig.savefig(out_path, dpi=120, bbox_inches="tight", pad_inches=0.3)
        plt.close(fig)
        print(f"[perf] chart written to {out_path}")
        return out_path


# ---------------------------------------------------------------------------
# Reporters
# ---------------------------------------------------------------------------


def _run_agent(args, input=None, timeout=120):
    """Run buildkite-agent without letting it block the job forever."""
    try:
        subprocess.run(args, input=input, text=True, check=False, timeout=timeout)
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


class AnnotationReporter(Reporter):
    """Post the result table plus any chart images to the build page.

    ``artifacts`` are uploaded right before annotating so the ``artifact://``
    links resolve as soon as the annotation renders.
    """

    def __init__(self, context: str = "performance-guard", artifacts: Sequence[str] = (), scope: str | None = None):
        self.context = context
        self.artifacts = tuple(artifacts)
        # "job" posts one panel per step: it shows on the step page and in the
        # build's Annotations tab (labelled by job), so there is no duplicate.
        # "build" keeps it only on the build page; "both" posts two copies.
        self.scope = scope or os.environ.get("PERF_ANNOTATION_SCOPE", "job")

    @staticmethod
    def _agent() -> str | None:
        return shutil.which("buildkite-agent") or shutil.which("buildkite-agent.exe")

    def emit(self, case, results, path, localization=(), overall=None, artifacts=()):
        if os.environ.get("BUILDKITE") != "true":
            return
        agent = self._agent()
        if not agent:
            return
        # Artifacts are published by the step's artifact_paths. The annotation
        # embeds the chart images via artifact:// links, which Buildkite
        # resolves when the annotation is viewed.
        markdown = markdown_table(case, results, localization, overall)
        for artifact in artifacts or self.artifacts:
            if not os.path.exists(artifact):
                continue
            name = os.path.basename(artifact)
            if not name.lower().endswith((".png", ".jpg", ".jpeg", ".svg")):
                continue
            rel = os.path.relpath(artifact).replace("\\", "/")
            url = f"artifact://{rel}"
            markdown += f'\n\n<a href="{url}"><img src="{url}" ' f'alt="{name}" width="100%"></a>'
        if overall is None:
            verdicts = [r.result_verdict() for r in results]
            overall = "fail" if "fail" in verdicts else ("inconclusive" if "inconclusive" in verdicts else "pass")
        style = {"fail": "error", "inconclusive": "warning"}.get(overall, "success")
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
            markdown += f'\n\n<a href="{url}"><img src="{url}" alt="{name}" width="100%"></a>'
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


def _display_metric(metric: str) -> str:
    """Use the human label in tables; keep unknown (derived) names as-is."""
    trend = metric.endswith("_trend")
    base = metric[:-6] if trend else metric
    spec = METRICS_BY_NAME.get(base)
    label = spec.label if spec else base
    return f"{label} (trend)" if trend else label


def _fmt(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    magnitude = abs(value)
    if magnitude >= 100:
        return f"{value:.1f}"
    if magnitude >= 10:
        return f"{value:.2f}"
    return f"{value:.4f}"


def markdown_table(
    case, results: Iterable[CheckResult], localization: Iterable[CheckResult] = (), overall: str | None = None
) -> str:
    results = list(results)
    if overall is None:
        verdicts = [r.result_verdict() for r in results]
        overall = "fail" if "fail" in verdicts else ("inconclusive" if "inconclusive" in verdicts else "pass")
    lines = [
        f"**Performance guard: `{case}`**",
        "",
        f"Overall: **{overall.upper()}**",
    ]
    lines += [
        "",
        "| metric | new | baseline | vs baseline | verdict |",
        "|---|---|---|---|---|",
    ]
    for row in results:
        detail = row.detail or {}
        ratio = detail.get("ratio")
        if isinstance(ratio, (int, float)):
            pct = (ratio - 1) * 100
            if abs(pct) < 0.05:
                delta = "0.0%"
            else:
                base_name = row.metric[:-6] if row.metric.endswith("_trend") else row.metric
                spec = METRICS_BY_NAME.get(base_name)
                direction = spec.direction if spec else "lower"
                improved = (direction == "lower" and pct < 0) or (direction == "higher" and pct > 0)
                css = "bg-green" if improved else "bg-red"
                delta = f'<span class="{css} white px1">' f"{pct:+.1f}%</span>"
        else:
            delta = "—"
        raw_verdict = row.result_verdict().upper()
        label = raw_verdict
        css = {"PASS": "bg-green white", "FAIL": "bg-red white", "INCONCLUSIVE": "bg-yellow black"}.get(raw_verdict)
        verdict = f'<span class="{css} px1">{label}</span>' if css else label
        lines.append(
            f"| {_display_metric(row.metric)} "
            f"| {_fmt(detail.get('candidate'))} "
            f"| {_fmt(detail.get('baseline'))} "
            f"| {delta} "
            f"| {verdict} |"
        )
    notes = [
        (row, (row.detail or {}).get("extra"))
        for row in results
        if row.result_verdict() != "pass" and (row.detail or {}).get("extra")
    ]
    if notes:
        lines.append("")
        for row, text in notes:
            lines.append(f"- `{_display_metric(row.metric)}`: {text}")
    constraints = [(row, row.detail.get("constraints")) for row in results if (row.detail or {}).get("constraints")]
    if constraints:
        for row, text in constraints:
            lines.append(f"- `{_display_metric(row.metric)}` constraints: {text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Guard
# ---------------------------------------------------------------------------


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
        prepare_baseline_from_artifact()
        self.store = store or BaselineStore()
        self.metrics = tuple(metrics)
        self.checks = dict(checks or CHECKS)
        self.renderer = renderer or QuadChart()
        self.reporters = tuple(reporters or (ConsoleReporter(), AnnotationReporter(), JsonReporter()))

    def evaluate(self, series: dict, baseline) -> list[CheckResult]:
        curves = (baseline or {}).get("curves") or {}
        _CHECK_CONTEXT["series"] = series
        results = []
        for spec in self.metrics:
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
        guard.store.save(case, series, train_args, merge=os.environ.get("PERF_BASELINE_MERGE") == "1")
        return 0

    baseline = guard.store.load(case)
    if baseline is not None and baseline.get("config_hash") != config_fingerprint(train_args):
        print(
            "[perf] training parameters changed since the baseline was taken "
            f"({baseline.get('config_hash')} != "
            f"{config_fingerprint(train_args)}); performance metrics are not "
            "judged, reward is still judged (re-calibrate with "
            "PERF_UPDATE_BASELINE=1)"
        )
        guard.metrics = tuple(m for m in guard.metrics if m.name == "raw_reward")
    if baseline is None:
        print(
            f"[perf] no baseline for {case}; band checks are skipped. Run once "
            "with PERF_UPDATE_BASELINE=1 on a known-good build first"
        )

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

    if baseline is None:
        return 0
    return 1 if guard.overall == "fail" else 0


# ---------------------------------------------------------------------------
# Calculation per the "性能看护计算方式" document (binary pass/fail)
# ---------------------------------------------------------------------------

THRESHOLD = 0.05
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
        limit="threshold in detail",
        passed=verdict == "pass",
        verdict=verdict,
        detail=payload,
    )


class MeanRatioCheck(Check):
    """Time metrics: mean(c)/mean(b) <= 1.05, +/-1% counts as noise."""

    name = "ratio"

    def evaluate(self, spec, series, curves):
        cand = [v for v in series if v and v > 0][1:]  # drop the cold step
        base = [v for v in (curves.get(spec.name) or []) if v and v > 0][1:]
        n = min(len(cand), len(base))
        if n < 10:
            return None
        cand, base = cand[:n], base[:n]
        ratio = _mean(cand) / _mean(base)
        noise = abs(ratio - 1) < NOISE_BAND
        if noise:
            verdict, note = "pass", "within noise (+/-1%)"
        elif ratio > 1 + THRESHOLD:
            verdict, note = "fail", f"R > {1 + THRESHOLD:.2f}"
        else:
            verdict, note = "pass", f"R <= {1 + THRESHOLD:.2f}"
        extra = f"mean ratio={ratio:.3f} ({note})"
        return _ratio_result(spec, cand, base, ratio, verdict, extra, noise=noise, n=n)


class WeightSyncCheck(Check):
    """update_weights: mean(c)/mean(b) <= 1.05, +/-1% noise."""

    name = "weight"

    def evaluate(self, spec, series, curves):
        cand = [v for v in series if v and v > 0][1:]
        base = [v for v in (curves.get(spec.name) or []) if v and v > 0][1:]
        n = min(len(cand), len(base))
        if n < 10:
            return None
        cand, base = cand[:n], base[:n]
        ratio = _mean(cand) / _mean(base)
        noise = abs(ratio - 1) < NOISE_BAND
        if noise:
            verdict, note = "pass", "within noise (+/-1%)"
        elif ratio > 1 + THRESHOLD:
            verdict, note = "fail", f"R > {1 + THRESHOLD:.2f}"
        else:
            verdict, note = "pass", f"R <= {1 + THRESHOLD:.2f}"
        extra = f"mean ratio={ratio:.3f} ({note})"
        return _ratio_result(spec, cand, base, ratio, verdict, extra, noise=noise, n=n)


class ThroughputMeanCheck(Check):
    """Throughput: mean(c)/mean(b) >= 0.95, +/-1% noise."""

    name = "mean_ratio"
    floor = 0.95

    def evaluate(self, spec, series, curves):
        cand = [v for v in series if v and v > 0]
        base = [v for v in (curves.get(spec.name) or []) if v and v > 0]
        n = min(len(cand), len(base))
        if n < 10:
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
        return _ratio_result(spec, cand, base, ratio, verdict, extra, noise=noise, n=n)


class AbsDiffGateCheck(Check):
    """abs_diff: absolute gates mean <= 0.1 and max <= 0.3."""

    name = "gate"
    mean_limit = 0.1
    max_limit = 0.3

    def evaluate(self, spec, series, curves):
        values = [v for v in series if v == v]
        if len(values) < 10:
            return None
        mean_c = _mean(values)
        max_c = max(values)
        failed = max_c > self.max_limit or mean_c > self.mean_limit
        verdict = "fail" if failed else "pass"
        base_vals = [v for v in (curves.get(spec.name) or []) if v == v]
        base_mean = _mean(base_vals) if base_vals else None
        extra = f"mean={mean_c:.5f} (<= {self.mean_limit}), " f"max={max_c:.5f} (<= {self.max_limit})"
        return CheckResult(
            metric=spec.name,
            actual=f"mean={mean_c:.5f} max={max_c:.5f}",
            limit=f"mean<={self.mean_limit}, max<={self.max_limit}",
            passed=verdict == "pass",
            verdict=verdict,
            detail={
                "candidate": round(mean_c, 5),
                "baseline": round(base_mean, 5) if base_mean is not None else None,
                "ratio": round(mean_c / base_mean, 4) if base_mean else None,
                "extra": extra,
                "mean_c": round(mean_c, 6),
                "max_c": round(max_c, 6),
                "n": len(values),
            },
        )


class RewardAucCheck(Check):
    """reward: mean(c)/mean(b) over the common range, 5% floor, +/-1% noise."""

    name = "auc"
    floor = 0.95

    def evaluate(self, spec, series, curves):
        cand = [v for v in series if v == v]
        base = [v for v in (curves.get("raw_reward") or []) if v == v]
        n = min(len(cand), len(base))
        if n < 10:
            return None
        cand, base = cand[:n], base[:n]
        auc_c = _mean(cand)
        auc_b = _mean(base)
        ratio = auc_c / auc_b if auc_b else 0.0
        noise = abs(ratio - 1) < NOISE_BAND
        if noise:
            verdict, note = "pass", "within noise (+/-1%)"
        elif ratio < self.floor:
            verdict, note = "fail", f"R < {self.floor}"
        else:
            verdict, note = "pass", f"R >= {self.floor}"
        extra = f"mean ratio={ratio:.3f} ({note})"
        return _ratio_result(spec, cand, base, ratio, verdict, extra, noise=noise, n=n)


CHECKS = {
    "ratio": MeanRatioCheck(),
    "weight": WeightSyncCheck(),
    "mean_ratio": ThroughputMeanCheck(),
    "gate": AbsDiffGateCheck(),
    "auc": RewardAucCheck(),
}
