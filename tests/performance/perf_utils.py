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
import random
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
    MetricSpec("step_time", r"perf/step_time':\s*([\d.]+)",
               "step_time (s)", checks=("ratio",), tolerance=0.05),
    MetricSpec("rollout_time", r"perf/rollout_time':\s*([\d.]+)",
               "rollout_time (s)", checks=("ratio",), tolerance=0.05),
    MetricSpec("train_time", r"perf/train_time':\s*([\d.]+)",
               "train_time (s)", checks=("ratio",), tolerance=0.05),
    MetricSpec("update_weights_time", r"perf/update_weights_time':\s*([\d.]+)",
               "update_weights (s)", checks=("ratio",), tolerance=0.05,
               flat=True),
    MetricSpec("tokens_per_gpu_per_sec",
               r"perf/tokens_per_gpu_per_sec':\s*([\d.]+)",
               "rollout tokens / gpu / s", checks=("tput",), direction="higher",
               tolerance=0.05, flat=True),
    MetricSpec("actor_train_tok_per_s",
               r"perf/actor_train_tok_per_s':\s*([\d.]+)",
               "train tokens / s", checks=("tput",), direction="higher",
               tolerance=0.05, flat=True),
    MetricSpec("abs_diff", r"train_rollout_logprob_abs_diff':\s*([\d.]+)",
               "train_rollout_logprob_abs_diff",
               checks=("ucb",), absolute=0.1, tolerance=0.10, flat=True),
    MetricSpec("raw_reward", r"rollout/raw_reward':\s*([\d.]+)",
               "raw_reward", checks=("reward",), direction="higher",
               tolerance=0.05),
    # Series used only by the reward joint constraints and the chart.
    MetricSpec("response_len", r"response_len/mean':\s*([\d.]+)",
               "response_len (mean)", checks=()),
    MetricSpec("kl", r"train/kl_loss':\s*([-\d.eE+]+)",
               "kl_loss", checks=(), panel=False),
    MetricSpec("entropy", r"rollout/entropy':\s*([-\d.eE+]+)",
               "entropy", checks=(), panel=False),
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


def _norm_ppf(p: float) -> float:
    return NormalDist().inv_cdf(p)


def _log_batch_means(series, batch):
    out = []
    for i in range(0, len(series), batch):
        chunk = [v for v in series[i:i + batch] if v and v > 0]
        if chunk:
            out.append(math.log(_mean(chunk)))
    return out


class TimeRatioCheck(Check):
    """Total-time gate on the CI of the candidate/baseline ratio.

    R = mean(candidate) / mean(baseline) in log space. Series are cut into
    batches first (batch means), so step-to-step autocorrelation does not
    shrink the standard error. With too few batches it falls back to Welch
    on the log values.
    """

    name = "ratio"
    threshold = 1.05
    alpha = 0.05
    power = 0.80
    min_batches = 3

    def evaluate(self, spec: MetricSpec, series: Sequence[float],
                 baseline_curves: dict) -> CheckResult | None:
        base = baseline_curves.get(spec.name)
        cand = [v for v in series if v and v > 0]
        bass = [v for v in (base or []) if v and v > 0]
        if len(cand) < 10 or len(bass) < 10:
            return None
        # Drop the cold first step on both sides (rollout_id == 0).
        cand = cand[1:]
        bass = bass[1:]

        if len(cand) == len(bass):
            # Paired by step: log differences cancel the shared within-run
            # trend (responses shorten over time), then batch means handle
            # the remaining autocorrelation. Batch size follows sqrt(n)
            # (100 steps -> 10, 196 steps -> 14).
            diffs = [math.log(c) - math.log(b) for c, b in zip(cand, bass)]
            batch = max(5, int(round(math.sqrt(len(diffs)))))
            db = [ _mean(diffs[i:i + batch])
                   for i in range(0, len(diffs), batch) ]
            if len(db) >= self.min_batches:
                effect = _mean(db)
                se = math.sqrt(_var(db) / len(db))
                n_eff = len(db)
                method = f"paired batch means (batch={batch})"
            else:
                effect = _mean(diffs)
                se = math.sqrt(_var(diffs) / len(diffs))
                n_eff = len(diffs)
                method = "paired on logs"
        else:
            batch_c = max(5, int(round(math.sqrt(len(cand)))))
            batch_b = max(5, int(round(math.sqrt(len(bass)))))
            lc = _log_batch_means(cand, batch_c)
            lb = _log_batch_means(bass, batch_b)
            if len(lc) >= self.min_batches and len(lb) >= self.min_batches:
                effect = _mean(lc) - _mean(lb)
                se = math.sqrt(_var(lc) / len(lc) + _var(lb) / len(lb))
                n_eff = len(lc) + len(lb)
                method = f"batch means (batch={batch_c}/{batch_b})"
            else:
                logc = [math.log(v) for v in cand]
                logb = [math.log(v) for v in bass]
                effect = _mean(logc) - _mean(logb)
                se = math.sqrt(_var(logc) / len(logc) + _var(logb) / len(logb))
                n_eff = len(cand) + len(bass)
                method = "welch on logs"

        ratio = math.exp(effect)
        z = _norm_ppf(1 - self.alpha)
        df = (len(db) - 1) if method.startswith("paired batch") else \
             (len(diffs) - 1) if "paired" in method else max(n_eff - 1, 1)
        tq = _t_ppf(1 - self.alpha, df) if df >= 3 else z
        lo = math.exp(effect - tq * se)
        hi = math.exp(effect + tq * se)
        if hi <= self.threshold:
            verdict = "pass"
        elif ratio > self.threshold or lo > self.threshold:
            verdict = "fail"
        else:
            verdict = "inconclusive"

        sigma_log = se * math.sqrt(max(n_eff, 1))
        z_beta = _norm_ppf(self.power)
        n_required = int(math.ceil(
            ((z + z_beta) * sigma_log / math.log(self.threshold)) ** 2
        )) if sigma_log > 0 else 0

        return CheckResult(
            metric=spec.name,
            actual=f"R={ratio:.3f} CI=[{lo:.3f}, {hi:.3f}] n={len(cand)}",
            limit=f"CI_upper <= {self.threshold}",
            passed=verdict == "pass",
            verdict=verdict,
            detail={
                "candidate": round(_mean(cand), 4),
                "baseline": round(_mean(bass), 4),
                "ratio": round(_mean(cand) / _mean(bass), 4) if _mean(bass) else 0.0,
                "extra": f"CI [{lo:.4f}, {hi:.4f}] n={len(cand)}",
                "R": round(ratio, 4),
                "ci_lower": round(lo, 4),
                "ci_upper": round(hi, 4),
                "n": len(cand),
                "n_required": n_required,
                "method": method,
            },
        )


class RewardCheck(Check):
    """Paired reward non-inferiority, plateau check and joint constraints."""

    name = "reward"
    window_frac = 0.20
    alpha = 0.05
    power = 0.80
    length_tol = 0.15
    kl_budget = 0.01
    entropy_floor = 0.2
    logp_limit = 0.1

    def evaluate(self, spec, series, baseline_curves):
        all_series = _CHECK_CONTEXT.get("series") or {}
        cand = [v for v in series if v == v]
        base = [v for v in baseline_curves.get("raw_reward", []) if v == v]
        if len(cand) < 10 or len(base) < 10:
            return None

        n = min(len(cand), len(base))
        # Judge only the common step range: windows must come from the same
        # steps on both sides, otherwise a long baseline would contribute its
        # own tail while the candidate contributes a different segment.
        cand = cand[:n]
        base = base[:n]
        diffs = [cand[i] - base[i] for i in range(n)]
        d_clean = _mad_filter(diffs)
        if len(d_clean) < 10:
            return None
        d_mean, d_lo, d_hi, se, m = _paired_batch_ci(d_clean, self.alpha)

        delta = max(0.05 * abs(_mean(base[:n])), 0.02)
        if d_lo > -delta:
            verdict = "pass"
        elif d_hi < -delta:
            verdict = "fail"
        else:
            verdict = "inconclusive"

        # Plateau: HAC (Newey-West) slope of the candidate tail.
        start_c = int(len(cand) * (1 - self.window_frac))
        slope = _nw_slope(cand[start_c:], self.alpha)
        plateau = bool(slope and slope["ci_low"] <= 0 <= slope["ci_high"])

        # Tail medians: reference values; only meaningful when the tail is flat.
        start_b = int(len(base) * (1 - self.window_frac))
        wc = _mad_filter(cand[start_c:])
        wb = _mad_filter(base[start_b:])
        if wc and wb:
            m_c, m_b = _median(wc), _median(wb)
            tail_lo, tail_hi = _bootstrap_median_diff_ci(wc, wb, self.alpha)
        else:
            m_c = m_b = None
            tail_lo = tail_hi = None

        # Budget-relative AUC over the common prefix.
        auc_c = _mean(cand[:n])
        auc_b = _mean(base[:n])
        auc_delta = auc_c - auc_b
        auc_lo = auc_delta - _norm_ppf(1 - self.alpha) * se

        notes = {}
        forced = []

        lengths_c = _mad_filter(all_series.get("response_len", []))
        lengths_b = _mad_filter(baseline_curves.get("response_len", []))
        if lengths_c and lengths_b:
            dl = _median(lengths_c) - _median(lengths_b)
            ok = abs(dl) <= self.length_tol * max(abs(_median(lengths_b)), 1e-9)
            notes["delta_len"] = f"{dl:+.1f} ({'ok' if ok else 'FAIL'})"
            if not ok:
                forced.append("length")
        else:
            notes["delta_len"] = "unknown"

        kls = _mad_filter(all_series.get("kl", []))
        if kls:
            kl = _mean(kls)
            ok = kl <= self.kl_budget
            notes["kl"] = f"{kl:.4f} ({'ok' if ok else 'FAIL'})"
            if not ok:
                forced.append("kl")
        else:
            notes["kl"] = "unknown"

        ent = all_series.get("entropy", [])
        if len(ent) >= 10:
            k = max(1, len(ent) // 10)
            init, tail = _mean(ent[:k]), _mean(ent[-k:])
            ratio = tail / init if init else 0.0
            ok = ratio >= self.entropy_floor
            notes["entropy_ratio"] = f"{ratio:.3f} ({'ok' if ok else 'FAIL'})"
            if not ok:
                forced.append("entropy")
        else:
            notes["entropy_ratio"] = "unknown"

        logp = _mad_filter(all_series.get("abs_diff", []))
        if logp:
            ucb, _, _ = _ucb(logp, self.alpha)
            ok = ucb <= self.logp_limit
            notes["logprob_ucb"] = f"{ucb:.4f} ({'ok' if ok else 'FAIL'})"
            if not ok:
                forced.append("logprob")
        else:
            notes["logprob_ucb"] = "unknown"

        if forced:
            verdict = "fail"

        z_alpha = _norm_ppf(1 - self.alpha)
        z_beta = _norm_ppf(self.power)
        sigma_d = math.sqrt(_var(d_clean))
        n_required = int(math.ceil(((z_alpha + z_beta) * sigma_d / delta) ** 2)) \
            if sigma_d > 0 and delta > 0 else 0

        extra = (f"d={d_mean:+.3f} CI [{d_lo:+.3f}, {d_hi:+.3f}] "
                 f"AUCd={auc_delta:+.3f} plateau={plateau}")
        constraints = ", ".join(f"{k}={v}" for k, v in notes.items())
        return CheckResult(
            metric="raw_reward",
            actual=f"d={d_mean:+.3f}",
            limit=f"CI_lower > -{delta:.3f}",
            passed=verdict == "pass",
            verdict=verdict,
            detail={
                "candidate": round(auc_c, 4),
                "baseline": round(auc_b, 4),
                "ratio": round(auc_c / auc_b, 4) if auc_b else 0.0,
                "extra": extra,
                "constraints": constraints,
                "d_mean": round(d_mean, 4),
                "d_ci_lower": round(d_lo, 4),
                "d_ci_upper": round(d_hi, 4),
                "delta": round(delta, 4),
                "auc_delta": round(auc_delta, 4),
                "auc_ci_lower": round(auc_lo, 4),
                "plateau": plateau,
                "slope": round(slope["slope"], 5) if slope else None,
                "tail_median_c": round(m_c, 4) if m_c is not None else None,
                "tail_median_b": round(m_b, 4) if m_b is not None else None,
                "tail_ci_lower": round(tail_lo, 4) if tail_lo is not None else None,
                "tail_ci_upper": round(tail_hi, 4) if tail_hi is not None else None,
                "n": n,
                "n_before_mad": len(diffs),
                "n_after_mad": len(d_clean),
                "n_required": n_required,
                "joint": notes,
                "forced_by": forced,
            },
        )

class AbsDiffUCBCheck(Check):
    """Paired relative non-inferiority plus absolute hard gates."""

    name = "ucb"
    alpha = 0.05
    power = 0.80
    delta_rel = 0.10     # allowed relative increase over the baseline mean
    delta_hard = 0.1     # disaster line on the mean upper bound
    delta_max = 0.03     # per-step ceiling
    min_n = 10

    def evaluate(self, spec, series, baseline_curves):
        cand = [v for v in series if v == v]
        base = [v for v in (baseline_curves.get(spec.name) or []) if v == v]
        n = min(len(cand), len(base))
        if n < self.min_n:
            return CheckResult(
                metric=spec.name,
                actual=f"n={n}",
                limit="paired steps >= 10",
                passed=False,
                verdict="inconclusive",
                detail={"candidate": None, "baseline": None, "ratio": None,
                        "extra": f"not enough paired steps (n={n})"},
            )

        cand = cand[:n]
        base = base[:n]
        diffs = [c - b for c, b in zip(cand, base)]
        d_clean = _mad_filter(diffs)
        d_mean, d_lo, d_hi, se, m = _paired_batch_ci(d_clean, self.alpha)
        ci_upper = d_hi
        mean_b = _mean(base)
        delta_rel_abs = self.delta_rel * abs(mean_b)

        # Absolute hard gates: mean upper bound and per-step ceiling.
        ucb_hard, lcb_hard, sd = _ucb(cand, self.alpha)
        max_c = max(cand)

        rel_ok = ci_upper <= delta_rel_abs
        rel_fail = d_lo > delta_rel_abs
        hard_ok = ucb_hard <= self.delta_hard and max_c <= self.delta_max
        hard_fail = ucb_hard > self.delta_hard or max_c > self.delta_max

        if rel_fail or hard_fail:
            verdict = "fail"
        elif rel_ok and hard_ok:
            verdict = "pass"
        else:
            verdict = "inconclusive"

        trend = _two_group_trend(base, cand, self.alpha)
        mean_c = _mean(cand)
        z_alpha = _norm_ppf(1 - self.alpha)
        z_beta = _norm_ppf(self.power)
        sigma_d = math.sqrt(_var(d_clean))
        n_required = int(math.ceil(
            ((z_alpha + z_beta) * sigma_d / delta_rel_abs) ** 2
        )) if sigma_d > 0 and delta_rel_abs > 0 else 0

        extra = (f"d={d_mean:+.5f} CI_upper={ci_upper:+.5f} "
                 f"drel={delta_rel_abs:.5f} UCB={ucb_hard:.5f} max={max_c:.4f}")
        return CheckResult(
            metric=spec.name,
            actual=f"d={d_mean:+.5f}",
            limit=f"CI_upper <= +{delta_rel_abs:.5f}",
            passed=verdict == "pass",
            verdict=verdict,
            detail={
                "candidate": round(mean_c, 5),
                "baseline": round(mean_b, 5),
                "ratio": round(mean_c / mean_b, 4) if mean_b else None,
                "extra": extra,
                "d_mean": round(d_mean, 6),
                "d_ci_lower": round(d_lo, 6),
                "d_ci_upper": round(ci_upper, 6),
                "delta_rel_abs": round(delta_rel_abs, 6),
                "ucb_hard": round(ucb_hard, 6),
                "max_c": round(max_c, 5),
                "n": n,
                "n_before_mad": len(diffs),
                "n_after_mad": len(d_clean),
                "batches": m,
                "n_required": n_required,
                "trend": trend,
            },
        )

class ThroughputRatioCheck(Check):
    """Bootstrap ratio of means; the lower bound must stay above the floor."""

    name = "tput"
    alpha = 0.05
    iterations = 10000
    floor = 0.95
    power = 0.80

    def evaluate(self, spec, series, baseline_curves):
        cand = [v for v in series if v and v > 0]
        base = [v for v in baseline_curves.get(spec.name, []) if v and v > 0]
        if len(cand) < 10 or len(base) < 10:
            return None
        ratio = _mean(cand) / _mean(base)
        lo, hi = _bootstrap_ratio_ci(cand, base, self.alpha, self.iterations)
        if lo >= self.floor:
            verdict = "pass"
        elif hi < self.floor:
            verdict = "fail"
        else:
            verdict = "inconclusive"

        cv_c = math.sqrt(_var(cand)) / _mean(cand) if _mean(cand) else 0.0
        cv_b = math.sqrt(_var(base)) / _mean(base) if _mean(base) else 0.0
        z = _norm_ppf(1 - self.alpha)
        z_beta = _norm_ppf(self.power)
        sigma_rel = math.sqrt(cv_c ** 2 + cv_b ** 2)
        n_required = int(math.ceil(
            2 * ((z + z_beta) * sigma_rel / (1 - self.floor)) ** 2
        )) if sigma_rel > 0 else 0

        return CheckResult(
            metric=spec.name,
            actual=f"R={ratio:.3f} CI=[{lo:.3f}, {hi:.3f}] n={len(cand)}",
            limit=f"CI_lower >= {self.floor}",
            passed=verdict == "pass",
            verdict=verdict,
            detail={
                "candidate": round(_mean(cand), 4),
                "baseline": round(_mean(base), 4),
                "ratio": round(ratio, 4),
                "extra": f"CI [{lo:.4f}, {hi:.4f}] n={len(cand)}",
                "R": round(ratio, 4),
                "ci_lower": round(lo, 4),
                "ci_upper": round(hi, 4),
                "n": len(cand),
                "cv_ratio": round(cv_c / cv_b, 3) if cv_b else 0.0,
                "n_required": n_required,
                "method": "bootstrap ratio",
                "seqlen_control": "not applied",
            },
        )


CHECKS: dict[str, Check] = {
    "band": BandCheck(),
    "absolute": AbsoluteCheck(),
    "trend": TrendCheck(),
    "ratio": TimeRatioCheck(),
    "reward": RewardCheck(),
    "ucb": AbsDiffUCBCheck(),
    "tput": ThroughputRatioCheck(),
}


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


def _mad_filter(values: Sequence[float], k: float = 3.5) -> list[float]:
    """Drop |x - median| > k * 1.4826 * MAD (no-op when MAD is 0)."""
    vals = [v for v in values if v == v]  # drop NaN
    if len(vals) < 5:
        return vals
    med = _median(vals)
    mad = _median([abs(v - med) for v in vals])
    if mad <= 0:
        return vals
    scale = 1.4826 * mad
    return [v for v in vals if abs(v - med) / scale <= k]


def _bootstrap_median_diff_ci(a: Sequence[float], b: Sequence[float],
                              alpha: float = 0.05, iterations: int = 10000,
                              seed: int = 0):
    rng = random.Random(seed)
    diffs = []
    for _ in range(iterations):
        ma = _median(rng.choices(a, k=len(a)))
        mb = _median(rng.choices(b, k=len(b)))
        diffs.append(ma - mb)
    return _quantile(diffs, alpha), _quantile(diffs, 1 - alpha)


def _bootstrap_ratio_ci(a: Sequence[float], b: Sequence[float],
                        alpha: float = 0.05, iterations: int = 10000,
                        seed: int = 0):
    rng = random.Random(seed)
    ratios = []
    for _ in range(iterations):
        ma = _mean(rng.choices(a, k=len(a)))
        mb = _mean(rng.choices(b, k=len(b)))
        if mb > 0:
            ratios.append(ma / mb)
    return _quantile(ratios, alpha), _quantile(ratios, 1 - alpha)


def _t_ppf(p: float, df: int) -> float:
    """Cornish-Fisher expansion of the Student t quantile (df >= 3)."""
    z = _norm_ppf(p)
    if df < 3:
        return z
    z2 = z * z
    return (z
            + (z ** 3 + z) / (4 * df)
            + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))


def _batch_means(values, batch):
    return [_mean(values[i:i + batch]) for i in range(0, len(values), batch)]


def _paired_batch_ci(diffs, alpha: float = 0.05):
    """Mean of the differences with a batch-means CI (sqrt(n) batches)."""
    n = len(diffs)
    batch = max(5, int(round(math.sqrt(n))))
    batches = _batch_means(diffs, batch)
    if len(batches) >= 3:
        mean = _mean(batches)
        se = math.sqrt(_var(batches) / len(batches))
    else:
        mean = _mean(diffs)
        se = math.sqrt(_var(diffs) / n)
    z = _norm_ppf(1 - alpha)
    return mean, mean - z * se, mean + z * se, se, len(batches)


def _nw_slope(values, alpha: float = 0.05):
    """OLS slope with Newey-West (HAC) standard errors."""
    n = len(values)
    if n < 5:
        return None
    x = list(range(n))
    xm, ym = _mean(x), _mean(values)
    sxx = sum((xi - xm) ** 2 for xi in x)
    if sxx <= 0:
        return None
    sxy = sum((x[i] - xm) * (values[i] - ym) for i in range(n))
    slope = sxy / sxx
    intercept = ym - slope * xm
    resid = [values[i] - (intercept + slope * x[i]) for i in range(n)]
    lag = max(1, int(4 * (n / 100.0) ** (2.0 / 9.0)))
    s = sum(e * e for e in resid)
    for l in range(1, min(lag, n - 1) + 1):
        weight = 1 - l / (lag + 1)
        s += 2 * weight * sum(resid[t] * resid[t - l] for t in range(l, n))
    var = s / (sxx ** 2) if sxx else 0.0
    se = math.sqrt(var) if var > 0 else 0.0
    z = _norm_ppf(1 - alpha)
    return {"slope": slope, "se": se,
            "ci_low": slope - z * se, "ci_high": slope + z * se}

def _two_group_trend(baseline, candidate, alpha: float = 0.05):
    """OLS y ~ 1 + step + group + step*group with Newey-West errors."""
    try:
        import numpy as np
    except ImportError:
        return None
    nb, nc = len(baseline), len(candidate)
    if min(nb, nc) < 5:
        return None
    y = np.array(list(baseline) + list(candidate), dtype=float)
    steps = np.array(list(range(nb)) + list(range(nc)), dtype=float)
    group = np.array([0.0] * nb + [1.0] * nc)
    X = np.column_stack([np.ones_like(y), steps, group, steps * group])
    xtx = X.T @ X
    try:
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        return None
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    n = len(y)
    lag = max(1, int(4 * (n / 100.0) ** (2.0 / 9.0)))
    S = np.zeros((4, 4))
    for t in range(n):
        u = X[t] * resid[t]
        S += np.outer(u, u)
    for l in range(1, min(lag, n - 1) + 1):
        weight = 1 - l / (lag + 1)
        for t in range(l, n):
            u1 = X[t] * resid[t]
            u2 = X[t - l] * resid[t - l]
            S += weight * (np.outer(u1, u2) + np.outer(u2, u1))
    var = xtx_inv @ S @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(var), 0))
    z = _norm_ppf(1 - alpha)
    out = {}
    for name, idx in (("beta1", 1), ("beta2", 2), ("beta3", 3)):
        out[name] = round(float(beta[idx]), 6)
        out[name + "_lo"] = round(float(beta[idx] - z * se[idx]), 6)
        out[name + "_hi"] = round(float(beta[idx] + z * se[idx]), 6)
    return out

def _ucb(values: Sequence[float], alpha: float = 0.05) -> tuple[float, float, float]:
    n = len(values)
    mean = _mean(values)
    if n < 2:
        return mean, mean, mean
    sd = math.sqrt(_var(values))
    t = _t_ppf(1 - alpha, n - 1)
    half = t * sd / math.sqrt(n)
    return mean + half, mean - half, sd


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
    def render(self, case: str, series: dict, baseline, results,
               out_path: str) -> list[str]:
        ...


class QuadChart(ChartRenderer):
    """Three charts so each one stays readable in the annotation panel."""

    groups = (
        ("time", ("step_time", "rollout_time", "train_time",
                  "update_weights_time"), 4.2),
        ("throughput", ("tokens_per_gpu_per_sec", "actor_train_tok_per_s"), 4.0),
        ("quality", ("raw_reward", "abs_diff"), 4.0),
    )

    def render(self, case, series, baseline, results, out_path):
        stem = os.path.splitext(out_path)[0]
        paths = []
        for label, panels, row_height in self.groups:
            path = f"{stem}_{label}.png"
            self._render_group(label, panels, row_height, case, series,
                               baseline, results, path)
            paths.append(path)

        # Optional per-metric images (PERF_CHART_ARTIFACTS=all). By default
        # only the three grouped images are kept so the Artifacts tab stays
        # readable; the annotation always embeds the grouped ones.
        if os.environ.get("PERF_CHART_ARTIFACTS") == "all":
            for _, panels, _ in self.groups:
                for name in panels:
                    single = f"{stem}_{name}.png"
                    self._render_group(name, (name,), 3.0, case, series,
                                       baseline, results, single)
        return paths

    def _render_group(self, label, panels, row_height, case, series,
                      baseline, results, out_path):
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
        overall = ("FAIL" if "fail" in verdicts else
                   "INCONCLUSIVE" if "inconclusive" in verdicts else
                   "PASS" if verdicts else "NOT CALIBRATED")
        rows = len(panels)
        plt.rcParams.update({
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
        })
        fig, axes = plt.subplots(rows, 1, figsize=(12, row_height * rows),
                                 squeeze=False)
        axes = axes.ravel()
        fig.suptitle(f"{case} {label} - {overall}",
                     fontsize=13, fontweight="bold")

        for ax, name in zip(axes, panels):
            spec = METRICS_BY_NAME.get(name)
            values = series.get(name, [])
            if not spec or not values:
                # Keep the slot so a missing metric does not silently shrink
                # the chart into a "swallowed" panel.
                ax.text(0.5, 0.5, f"no data: {name}", transform=ax.transAxes,
                        ha="center", va="center", fontsize=12, color="gray")
                ax.set_title(name, fontsize=13, fontweight="bold")
                ax.set_xticks([])
                ax.set_yticks([])
                continue

            base_curve = curves.get(name)
            plotted = list(values)
            if base_curve:
                n = min(len(values), len(base_curve))
                ax.plot(range(n), base_curve[:n], color="#4c78a8", lw=1.1,
                        label="baseline")
                plotted.extend(base_curve[:n])
            ax.plot(range(len(values)), values, color="#c0392b", lw=1.1,
                    ls="--", label="new")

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
                    ax.axhline(spec.absolute, color="crimson", ls="--", lw=1,
                               label=f"limit {spec.absolute}")
                else:
                    ax.text(0.99, 0.02, f"limit {spec.absolute} (off-scale)",
                            transform=ax.transAxes, ha="right", va="bottom",
                            fontsize=8, color="crimson")

            ax.set_title(f"{spec.label}  [{judged.get(name, 'n/a').upper()}]",
                         loc="left", fontsize=11, fontweight="bold")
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
        subprocess.run(args, input=input, text=True, check=False,
                       timeout=timeout)
    except (subprocess.TimeoutExpired, OSError) as exc:
        print(f"[perf] {args[1]} failed: {exc}")

class Reporter(ABC):
    """A place a judgement result is sent to."""

    @abstractmethod
    def emit(self, case: str, results: list[CheckResult], path: str | None,
             localization: Sequence[CheckResult] = (),
             overall: str | None = None,
             artifacts: Sequence[str] = ()) -> None:
        ...


class ConsoleReporter(Reporter):
    def emit(self, case, results, path, localization=(), overall=None,
             artifacts=()):
        print("\n" + markdown_table(case, results, localization, overall) + "\n")


class AnnotationReporter(Reporter):
    """Post the result table plus any chart images to the build page.

    ``artifacts`` are uploaded right before annotating so the ``artifact://``
    links resolve as soon as the annotation renders.
    """

    def __init__(self, context: str = "performance-guard",
                 artifacts: Sequence[str] = (),
                 scope: str | None = None):
        self.context = context
        self.artifacts = tuple(artifacts)
        # "job" posts one panel per step: it shows on the step page and in the
        # build's Annotations tab (labelled by job), so there is no duplicate.
        # "build" keeps it only on the build page; "both" posts two copies.
        self.scope = scope or os.environ.get("PERF_ANNOTATION_SCOPE", "job")

    @staticmethod
    def _agent() -> str | None:
        return shutil.which("buildkite-agent") or shutil.which("buildkite-agent.exe")

    def emit(self, case, results, path, localization=(), overall=None,
             artifacts=()):
        if os.environ.get("BUILDKITE") != "true":
            return
        agent = self._agent()
        if not agent:
            return
        markdown = markdown_table(case, results, localization, overall)
        for artifact in (artifacts or self.artifacts):
            if not os.path.exists(artifact):
                continue
            _run_agent([agent, "artifact", "upload", artifact])
            rel = os.path.relpath(artifact).replace("\\", "/")
            url = f"artifact://{rel}"
            # width="100%" lets the chart follow the annotation panel width;
            # the link opens the full-size artifact.
            markdown += (
                f'\n\n<a href="{url}"><img src="{url}" '
                f'alt="{os.path.basename(artifact)}" width="100%"></a>'
            )
        if overall is None:
            verdicts = [r.result_verdict() for r in results]
            overall = "fail" if "fail" in verdicts else (
                "inconclusive" if "inconclusive" in verdicts else "pass")
        style = {"fail": "error", "inconclusive": "warning"}.get(overall, "success")
        scopes = (["build", "job"] if self.scope == "both" else [self.scope])
        for scope in scopes:
            _run_agent(
                [agent, "annotate", "--append", "--scope", scope,
                 "--style", style, "--context", self.context],
                input=markdown,
            )


class JsonReporter(Reporter):
    def emit(self, case, results, path, localization=(), overall=None,
             artifacts=()):
        if not path:
            return
        with open(path, "w") as f:
            json.dump({
                "case": case,
                "results": [r.as_dict() for r in results],
                "localization": [r.as_dict() for r in localization],
                "overall": overall,
            }, f, indent=2)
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


def markdown_table(case, results: Iterable[CheckResult],
                   localization: Iterable[CheckResult] = (),
                   overall: str | None = None) -> str:
    results = list(results)
    if overall is None:
        verdicts = [r.result_verdict() for r in results]
        overall = "fail" if "fail" in verdicts else (
            "inconclusive" if "inconclusive" in verdicts else "pass")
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
                improved = (direction == "lower" and pct < 0) or \
                           (direction == "higher" and pct > 0)
                css = "bg-green" if improved else "bg-red"
                delta = (f'<span class="{css} white px1">'
                         f'{pct:+.1f}%</span>')
        else:
            delta = "—"
        verdict = row.result_verdict().upper()
        css = {"PASS": "bg-green white",
               "FAIL": "bg-red white",
               "INCONCLUSIVE": "bg-yellow black"}.get(verdict)
        if css:
            verdict = f'<span class="{css} px1">{verdict}</span>'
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
    constraints = [
        (row, row.detail.get("constraints"))
        for row in results if (row.detail or {}).get("constraints")
    ]
    if constraints:
        for row, text in constraints:
            lines.append(f"- `{_display_metric(row.metric)}` constraints: {text}")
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
        if not verdicts:
            return "inconclusive"
        if "fail" in verdicts:
            return "fail"
        if "inconclusive" in verdicts:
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


def run_guarded_training(case, train_args, num_gpus, megatron_model_type,
                         extra_env=None, num_rollout=None, guard=None):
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

    guard = guard or PerfGuard(reporters=(
        ConsoleReporter(),
        AnnotationReporter(),
        JsonReporter(),
    ))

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
    charts = guard.renderer.render(case, series, baseline, results, png_path) or []
    for reporter in guard.reporters:
        reporter.emit(case, results, json_path if isinstance(reporter, JsonReporter)
                      else None, guard.localization, guard.overall, charts)

    if baseline is None:
        return 0
    return 1 if guard.overall == "fail" else 0
