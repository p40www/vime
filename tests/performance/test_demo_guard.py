"""Offline tests for the NPU demo. Run with unittest discover in tests/performance."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import demo_summary as summary
import perf_utils as pc


class DemoGuardTest(unittest.TestCase):
    def setUp(self):
        self.base = {key: [100.0] * 20 for key in pc.METRICS_BY_NAME}
        self.base["abs_diff"] = [0.01] * 20
        self.base["raw_reward"] = [0.2] * 20
        self.current = {key: values.copy() for key, values in self.base.items()}
        self.guard = pc.PerfGuard()

    def judge(self, case="qwen3_4B"):
        results = self.guard.evaluate(self.current, {"case": case, "curves": self.base})
        return {row.metric: row for row in results}

    def test_limits_and_warmup(self):
        self.current["update_weights_time"] = [900] + [110] * 19
        self.current["actor_train_tok_per_s"][0] = 1
        self.assertTrue(all(row.passed for row in self.judge().values()))
        for case in ("qwen3_30B_A3B", "qwen3_5_35B_A3B"):
            self.assertFalse(self.judge(case)["update_weights_time"].passed)
        self.current["abs_diff"][0] = 0.101
        self.assertFalse(self.judge()["abs_diff"].passed)

    def test_window_only(self):
        self.current["step_time"][8:11] = [120] * 3
        rows = self.judge()
        self.assertEqual([k for k, r in rows.items() if not r.passed], ["step_time_window"])
        self.assertAlmostEqual(rows["step_time_window"].detail["ratio"], 1.12)
        self.assertEqual(self.guard.overall, "fail")

    def test_annotation_groups_failures(self):
        self.current["step_time"] = [95, 105] * 10
        rows = self.judge()
        self.assertEqual([k for k, r in rows.items() if not r.passed], ["step_time_stability"])
        reporter = pc.AnnotationReporter(scope="job")
        with (
            patch.dict(os.environ, BUILDKITE="true"),
            patch.object(reporter, "_agent", return_value="agent"),
            patch.object(pc, "_run_agent") as agent,
        ):
            reporter.emit("qwen3_4B", list(rows.values()), None, overall=self.guard.overall)
        args = agent.call_args
        self.assertIn("job", args.args[0])
        self.assertIn("error", args.args[0])
        self.assertIn("1 of 8 metrics failed", args.kwargs["input"])
        self.assertIn("Step time (Stability)", args.kwargs["input"])
        summary = args.kwargs["input"].split("</summary>")[0]
        self.assertIn("1/8 failed", summary)
        self.assertIn("Step time (Stability)", summary)

    def test_job_title_and_details(self):
        rows = list(self.judge().values())
        reporter = pc.AnnotationReporter(params=[("NPU", "8")])
        label = "30B · 真实训练日志回放（20 步）"
        with (
            patch.dict(os.environ, BUILDKITE="true", BUILDKITE_LABEL=label),
            patch.object(reporter, "_agent", return_value="agent"),
            patch.object(pc, "_run_agent") as agent,
            patch("os.path.exists", return_value=True),
        ):
            reporter.emit("qwen3_30B_A3B", rows, None, artifacts=["time.png", "throughput.png", "precision.png"])
        report = agent.call_args.kwargs["input"]
        self.assertTrue(report.startswith("<details>\n<summary>"))
        self.assertTrue(report.endswith("</details>"))
        summary, details = report.split("</summary>\n\n")
        self.assertIn(label, summary)
        self.assertIn("0/8 failed", summary)
        self.assertIn("Step time +0.00%", summary)
        self.assertIn("Performance overview", details)
        self.assertIn("Step time · steady state", details)
        self.assertIn("Run parameters", details)
        self.assertEqual(details.count("<img "), 3)

    def test_baseline_uses_untranslated_job_label_or_case(self):
        reporter = pc.AnnotationReporter()
        script = "nightly [A3 npu-8] performance/test_qwen3_5_35B_A3B.py [run3]"
        for label, expected in [(script, script), ("A & B <test>", "A &amp; B &lt;test&gt;"), ("", "qwen3_5_35B_A3B")]:
            with (
                self.subTest(label=label),
                patch.dict(os.environ, BUILDKITE="true", BUILDKITE_LABEL=label),
                patch.object(reporter, "_agent", return_value="agent"),
                patch.object(pc, "_run_agent") as agent,
            ):
                reporter.emit_images("qwen3_5_35B_A3B", [])
                summary = agent.call_args.kwargs["input"].split("</summary>")[0]
                self.assertIn(expected, summary)
                self.assertIn("BASELINE", summary)
                self.assertNotIn("PASS", summary)

    def test_speedup_exemption(self):
        self.current["step_time"] = [75, 85] * 10
        self.assertTrue(self.judge()["step_time_stability"].detail["exempt"])
        self.assertEqual(self.guard.overall, "pass")

    def test_reward_mean_only(self):
        self.current["raw_reward"][-2:] = [0, 0]
        rows = self.judge()
        self.assertTrue(rows["raw_reward"].passed)
        self.assertEqual(rows["raw_reward"].detail["n"], 18)
        self.assertEqual([key for key in rows if key.startswith("raw_reward")], ["raw_reward"])
        self.assertEqual(self.guard.overall, "pass")
        table = pc.markdown_table("qwen3_4B", rows.values())
        self.assertNotIn("P5", table)
        self.assertIn("18 positive values", table)

    def test_reward_mean_regression(self):
        self.current["raw_reward"] = [0.18] * 20
        rows = self.judge()
        self.assertEqual([k for k, r in rows.items() if not r.passed], ["raw_reward"])
        self.assertEqual(self.guard.overall, "fail")
        table = pc.markdown_table("qwen3_4B", rows.values())
        self.assertIn("1 of 8 metrics failed", table)
        self.assertIn("**Regressions**  Reward (mean)", table)

    def test_missing_data(self):
        self.current["train_time"].pop()
        with self.assertRaisesRegex(ValueError, "train_time"):
            self.judge()


class DemoSummaryTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(patch.object(summary, "REPORT_DIR", Path(directory.name)))
        self.enterContext(
            patch.dict(
                os.environ,
                BUILDKITE="true",
                BUILDKITE_BUILD_ID="build1",
                BUILDKITE_BUILD_URL="https://example.org/builds/1",
            )
        )
        self.steps = [
            {"key": "fast", "label": "A & B", "env": {"PERF_SIM": "1"}},
            {"key": "slow", "label": "Slow", "env": {"PERF_SIM": "1", "DEMO_MODE": "FAIL"}},
        ]

    def save(self, step, status, results=()):
        with patch.dict(
            os.environ,
            BUILDKITE_STEP_KEY=step["key"],
            BUILDKITE_JOB_ID=f"job-{step['key']}",
            BUILDKITE_LABEL=step["label"],
        ):
            if status == "missing":
                summary.write_row()
            else:
                summary.write_row(status, results, "<table></table>")

    def test_one_build_annotation_with_failed_jobs_first(self):
        mean = pc.CheckResult("step_time", 1.01, 1.05, True, detail={"ratio": 1.01})
        window = pc.CheckResult("step_time_window", 1.15, 1.10, False)
        self.save(self.steps[0], "pass", [mean])
        self.save(self.steps[1], "fail", [mean, window])
        config = {"steps": [{"steps": self.steps}, {"key": "summary"}]}
        with (
            patch.object(pc.AnnotationReporter, "_agent", return_value="agent"),
            patch("subprocess.check_output", return_value=json.dumps(config)) as parse,
            patch("subprocess.run") as post,
        ):
            self.assertEqual(summary.main(), 0)
        self.assertIn("--dry-run", parse.call_args.args[0])
        post.assert_called_once()
        self.assertEqual(
            post.call_args.args[0],
            ["agent", "annotate", "--scope", "build", "--context", "vime-performance", "--priority", "10"],
        )
        body = post.call_args.kwargs["input"].decode()
        self.assertEqual(body.count("<details "), 2)
        self.assertEqual(body.count("</details>"), 2)
        self.assertNotIn("<details open", body)
        self.assertLess(body.index("Slow"), body.index("A &amp; B"))
        stats = body.split("\n\n")[1]
        self.assertIn("2 个性能任务", stats)
        self.assertIn("1 失败", stats)
        self.assertIn("1 通过", stats)
        self.assertNotIn("预期失败", stats)
        self.assertIn("1/1", body)
        self.assertIn("步耗时 (Window)", body)
        self.assertIn("步耗时 +1.00%", body)
        self.assertIn("jid=job-slow&amp;tab=output", body)

    def test_job_annotation_and_summary_share_report(self):
        step = self.steps[1]
        mean = pc.CheckResult("step_time", 1.15, 1.05, False, detail={"ratio": 1.15})
        report = "### Performance overview"
        for status, results, style in [("fail", [mean], "error"), ("baseline", [], "info"), ("pass", [], "success")]:
            with (
                self.subTest(status=status),
                patch.dict(os.environ, BUILDKITE_STEP_KEY=step["key"], BUILDKITE_JOB_ID="id", BUILDKITE_LABEL="Slow"),
                patch.object(pc.AnnotationReporter, "_agent", return_value="agent"),
                patch.object(pc, "_run_agent") as post,
            ):
                summary.publish_job(status, results, report)
                post.assert_called_once()
                self.assertEqual(
                    post.call_args.args[0],
                    ["agent", "annotate", "--scope", "job", "--context", "slow", "--style", style],
                )
                body = post.call_args.kwargs["input"]
                self.assertIn(report, body)
                self.assertIn("<details>", body)
                self.assertNotIn("Slow", body)
                row = summary._load_row(step)
                self.assertEqual(row["status"], status)
                self.assertEqual(row["body"], report)

    def test_retry_and_damaged_report_are_not_passes(self):
        for step in self.steps:
            self.save(step, "pass")
        self.save(self.steps[0], "missing")
        summary._row_path("slow").write_text("{", encoding="utf-8")
        body, missing = summary.render(self.steps, "https://example.org")
        self.assertEqual(missing, 2)
        self.assertIn("2 报告异常", body)
        self.assertIn("jid=job-fast", body)
        self.assertNotIn("PASS", body)

    def test_ignore_previous_build_and_distinguish_calibration(self):
        self.save(self.steps[0], "pass")
        with patch.dict(os.environ, BUILDKITE_BUILD_ID="build2"):
            self.save(self.steps[1], "baseline")
            body, missing = summary.render(self.steps, "https://example.org")
        self.assertEqual(missing, 1)
        self.assertIn("1 仅基线", body)
        self.assertNotIn("PASS", body)


class ChartLimitsTest(unittest.TestCase):
    def test_relative_range_and_cap(self):
        for spread, expected_width in [(4, 9.2), (20, 31), (25, 32.5), (40, 52)]:
            with self.subTest(spread=spread):
                low, high = pc.QuadChart._y_limits([100 - spread / 2, 100 + spread / 2])
                self.assertAlmostEqual(high - low, expected_width)

    def test_same_spread_different_means(self):
        low, high = pc.QuadChart._y_limits([1, 3])
        self.assertAlmostEqual(high - low, 2.6)
        low, high = pc.QuadChart._y_limits([99, 101])
        self.assertAlmostEqual(high - low, 4.6)

    def test_guides_do_not_bias_sample_mean(self):
        limits = pc.QuadChart._y_limits
        self.assertEqual(limits([90, 110]), limits([90, 110], [109] * 20))
        low, high = limits([99, 101], [80, 120])
        self.assertAlmostEqual(low, 75.2)
        self.assertAlmostEqual(high, 127.2)

    def test_flat_and_zero_mean_curves(self):
        for samples in ([0, 0], [10, 10], [-1, 1]):
            low, high = pc.QuadChart._y_limits(samples)
            self.assertLess(low, min(samples))
            self.assertGreater(high, max(samples))
