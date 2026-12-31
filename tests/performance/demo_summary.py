"""Buildkite's Annotations tab lists each job report automatically."""

import html
import os

import perf_utils as pc

METRICS = {
    "step_time": "步耗时",
    "train_time": "训练",
    "rollout_time": "Rollout 耗时",
    "update_weights_time": "update_weights_time",
    "tokens_per_gpu_per_sec": "Rollout 吞吐",
    "actor_train_tok_per_s": "Actor 吞吐",
    "abs_diff": "Logprob 偏差",
    "raw_reward": "Reward 均值",
}
STATES = {
    "fail": ("FAIL", "red", "error"),
    "inconclusive": ("待查", "orange", "warning"),
    "baseline": ("基线", "blue", "info"),
    "pass": ("PASS", "green", "success"),
}


def publish_job(reporter, status, results, table, charts):
    if os.environ.get("BUILDKITE") != "true":
        return
    agent = reporter._agent()
    if not agent:
        raise RuntimeError("Buildkite agent required to publish a job report")

    # Buildkite owns the small job link. Repeat only the bracketed title in larger type.
    context = os.environ.get("BUILDKITE_STEP_KEY") or reporter.context
    label = os.environ.get("BUILDKITE_LABEL", "").strip() or context
    title, separator, _ = label.partition("】")
    if separator and title.startswith("【"):
        label = title[1:]

    verdict, color, style = STATES[status]
    failed, count, changes = pc.job_metrics(results, METRICS)
    score = f'<span class="bold mr2">{failed}/{count} 失败</span>' if count else ""
    change = "、".join(changes) if count else "未执行指标比较"
    if failed > 2:
        change += f" 等 {failed} 项"
    summary = (
        f'<span class="h3 bold mr2">{html.escape(label)}</span> '
        f'<span class="{color} bold mr2">{verdict}</span> '
        f"{score} {html.escape(change)}"
    )
    body = reporter.render_body(table, charts)
    report = f"<details>\n<summary>{summary}</summary>\n\n{body}\n\n</details>"
    pc._run_agent(
        [agent, "annotate", "--scope", "job", "--context", context, "--style", style],
        input=report,
    )
