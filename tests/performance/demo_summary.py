"""Publish per-job demo reports and collect them for the build overview."""

import html
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

import perf_utils as pc

PIPELINE = ".buildkite/pipeline-npu-demo.yaml"
REPORT_DIR = Path("perf_output", ".summary")
METRICS = {
    "step_time": "步耗时",
    "train_time": "训练",
    "rollout_time": "Rollout 耗时",
    "update_weights_time": "权重同步",
    "tokens_per_gpu_per_sec": "Rollout 吞吐",
    "actor_train_tok_per_s": "Actor 吞吐",
    "abs_diff": "Logprob 偏差",
    "raw_reward": "Reward 均值",
}
STATES = {
    "fail": ("FAIL", "red", "失败"),
    "missing": ("异常", "orange", "报告异常"),
    "inconclusive": ("待查", "orange", "待查"),
    "baseline": ("基线", "blue", "仅基线"),
    "pass": ("PASS", "green", "通过"),
}


def _row_path(key):
    # The demo agent intentionally shares a checkout across jobs and builds.
    return REPORT_DIR / os.environ["BUILDKITE_BUILD_ID"] / f"{key}.json"


def write_row(status="missing", results=(), body=""):
    path = _row_path(os.environ["BUILDKITE_STEP_KEY"])
    path.parent.mkdir(parents=True, exist_ok=True)
    failed, count, changes = pc.job_metrics(results, METRICS)
    change = "、".join(changes) if count else "未执行指标比较"
    if failed > 2:
        change += f" 等 {failed} 项"
    if status == "missing":
        change = "未生成完整报告"
        body = "任务未生成完整报告，请查看执行日志。"
    data = {
        "label": os.environ["BUILDKITE_LABEL"],
        "job": os.environ["BUILDKITE_JOB_ID"],
        "status": status,
        "score": f"{failed}/{count}" if count else "—",
        "change": change,
        "body": body,
    }
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def publish_job(status, results, body):
    # Keep the overview independent of the job annotation request.
    row = write_row(status, results, body)
    agent = pc.AnnotationReporter._agent()
    if not agent:
        raise RuntimeError("Buildkite agent required to publish a job report")
    # Buildkite already displays the job label above each job-scoped annotation.
    title, color, _ = STATES[status]
    score = f' · {row["score"]} 失败' if row["score"] != "—" else ""
    summary = f'<span class="{color} bold">{title}</span>{score} · {html.escape(row["change"])}'
    report = f"<details>\n<summary>{summary}</summary>\n\n{body}\n\n</details>"
    style = {"fail": "error", "pass": "success", "inconclusive": "warning"}.get(status, "info")
    pc._run_agent(
        [agent, "annotate", "--scope", "job", "--context", os.environ["BUILDKITE_STEP_KEY"], "--style", style],
        input=report,
    )


def _load_row(step):
    key = step["key"]
    try:
        row = json.loads(_row_path(key).read_text(encoding="utf-8"))
        if not all(isinstance(row[k], str) for k in ("label", "job", "status", "score", "change", "body")):
            raise ValueError("invalid report fields")
        if row["status"] not in STATES or not row["body"]:
            raise ValueError("incomplete report")
        return row
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[summary] {key}: {exc}")
        return {
            "label": step["label"],
            "job": "",
            "status": "missing",
            "score": "—",
            "change": "缺少有效报告",
            "body": f"请检查任务 <code>{html.escape(key)}</code> 的执行日志。",
        }


def _columns(status, label, score, change):
    # Reserve space for the native disclosure marker. Use only Buildkite's allowed CSS classes.
    return (
        f'<span class="inline-block align-middle sm-col-1">{status}</span> '
        f'<span class="inline-block align-middle sm-col-5 md-col-4 lg-col-3 bold pr1">{html.escape(label)}</span> '
        f'<span class="inline-block align-middle sm-col-1 bold">{html.escape(score)}</span> '
        f'<span class="inline-block align-middle sm-col-4 md-col-5 lg-col-6">{html.escape(change)}</span>'
    )


def render(steps, build_url):
    rows = [_load_row(step) for step in steps]
    counts = Counter(row["status"] for row in rows)
    stats = [f"{len(rows)} 个性能任务"]
    for status, (_, color, title) in STATES.items():
        if counts[status]:
            stats.append(f'<span class="{color} bold">{counts[status]} {title}</span>')
    header = _columns("状态", "任务名称", "失败项", "异常指标或步耗时变化")
    parts = [
        "### Vime 性能看护",
        " · ".join(stats),
        f'<div class="pl2 py1 bold border-bottom">{header}</div>',
    ]
    # Stable sort keeps the pipeline order within each outcome.
    priority = {status: rank for rank, status in enumerate(STATES)}
    for row in sorted(rows, key=lambda r: priority[r["status"]]):
        title, color, _ = STATES[row["status"]]
        badge = f'<span class="bg-{color} white bold rounded px1">{title}</span>'
        columns = _columns(badge, row["label"], row["score"], row["change"])
        body = row["body"]
        if row["job"]:
            query = urlencode({"jid": row["job"], "tab": "output"})
            url = html.escape(f"{build_url}/annotations?{query}")
            body = f'<a href="{url}">查看任务日志</a>\n\n{body}'
        parts.append(f'<details class="mb1">\n<summary class="py1">{columns}</summary>\n\n{body}\n\n</details>')
    print(f"[summary] {len(rows)} jobs: {dict(counts)}")
    return "\n\n".join(parts), counts["missing"]


def main():
    agent = pc.AnnotationReporter._agent()
    if not agent or os.environ.get("BUILDKITE") != "true":
        raise RuntimeError("Run this step on the Buildkite demo agent")
    # Use the agent as a local YAML parser so missing jobs still have names.
    config = subprocess.check_output(
        [agent, "pipeline", "upload", "--dry-run", "--no-interpolation", "--format", "json", PIPELINE],
        timeout=30,
    )
    steps = [
        step
        for group in json.loads(config)["steps"]
        for step in group.get("steps", [])
        if step.get("env", {}).get("PERF_SIM") == "1"
    ]
    if not steps:
        raise ValueError("No performance steps in the demo pipeline")
    report, missing = render(steps, os.environ["BUILDKITE_BUILD_URL"])
    # Replace the same build context on retries. The individual jobs own the gate exit codes.
    subprocess.run(
        [agent, "annotate", "--scope", "build", "--context", "vime-performance", "--priority", "10"],
        input=report.encode("utf-8"),
        check=True,
        timeout=120,
    )
    return int(bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
