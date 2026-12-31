"""Offline tests for the NPU demo. Run with unittest discover in tests/performance."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import demo_summary as summary
import perf_sim as sim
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

    def test_window_only_warns_and_uses_first_tied_window(self):
        self.current["step_time"][8:11] = [120] * 3
        rows = self.judge()
        self.assertEqual(set(rows), set(pc.LABELS))
        self.assertEqual(self.guard.overall, "pass")
        self.assertEqual(pc.job_metrics(rows.values())[:2], (0, 8))
        warning = rows["step_time"].detail["window_warning"]
        self.assertEqual((warning["start"], warning["end"]), (6, 10))
        self.assertAlmostEqual(warning["ratio"], 1.12)
        report = pc.markdown_table("qwen3_4B", rows.values())
        self.assertIn("WARN", report)
        self.assertIn("steps 6–10 averaged +12.00%", report)
        self.assertNotIn("FAIL", report)

    def test_window_threshold_and_warmup(self):
        self.current["step_time"][:6] = [900] + [110] * 5
        rows = self.judge()
        self.assertNotIn("window_warning", rows["step_time"].detail)
        self.assertNotIn("WARN", pc.markdown_table("qwen3_4B", rows.values()))
        self.current["step_time"][5] = 111
        warning = self.judge()["step_time"].detail["window_warning"]
        self.assertEqual((warning["start"], warning["end"]), (1, 5))

    def test_window_uses_relative_change_and_includes_last_step(self):
        self.base["step_time"][1:6] = [200] * 5
        self.current["step_time"][1:6] = [201] * 5
        self.current["step_time"][-5:] = [115] * 5
        warning = self.judge()["step_time"].detail["window_warning"]
        self.assertEqual((warning["start"], warning["end"]), (15, 19))
        self.assertAlmostEqual(warning["ratio"], 1.15)
        self.assertEqual(self.guard.overall, "pass")

    def test_fewer_than_five_timed_steps_still_checks_mean(self):
        self.base = {k: v[:5] for k, v in self.base.items()}
        self.current = {k: v[:5] for k, v in self.current.items()}
        self.current["step_time"][1:] = [106] * 4
        step = self.judge()["step_time"]
        self.assertNotIn("window_warning", step.detail)
        self.assertFalse(step.passed)
        self.assertEqual(self.guard.overall, "fail")

    def test_annotation_counts_only_the_mean_failure(self):
        self.current["step_time"] = [120] * 20
        rows = self.judge()
        self.assertEqual([k for k, r in rows.items() if not r.passed], ["step_time"])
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
        self.assertIn("WARN", args.kwargs["input"])
        summary = args.kwargs["input"].split("</summary>")[0]
        self.assertIn("1/8 failed", summary)
        self.assertIn("Step time +20.00%", summary)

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
            reporter.emit("qwen3_30B_A3B", rows, None, artifacts=["time.png", "throughput_accuracy.png"])
        report = agent.call_args.kwargs["input"]
        self.assertTrue(report.startswith("<details>\n<summary>"))
        self.assertTrue(report.endswith("</details>"))
        summary, details = report.split("</summary>\n\n")
        self.assertIn(label, summary)
        self.assertIn("0/8 failed", summary)
        self.assertIn("Step time +0.00%", summary)
        self.assertIn("Performance overview", details)
        self.assertNotIn("Step time · steady state", details)
        self.assertNotIn("Stability", details)
        self.assertIn("Run parameters", details)
        self.assertEqual(details.count('<table class="col-12">'), 2)
        self.assertEqual(details.count("</table>"), 2)
        self.assertEqual(details.count("<img "), 2)

    def test_two_chart_columns_match_the_main_metrics(self):
        with patch.object(pc.QuadChart, "_render_group") as render:
            paths = pc.QuadChart().render("qwen3_4B", self.current, {"curves": self.base}, [], "perf.png")
        self.assertEqual(paths, ["perf_time.png", "perf_throughput_accuracy.png"])
        left, right = (call.args[1] for call in render.call_args_list)
        self.assertEqual(left, ("step_time", "train_time", "rollout_time", "update_weights_time"))
        self.assertEqual(right, ("tokens_per_gpu_per_sec", "actor_train_tok_per_s", "abs_diff", "raw_reward"))

    def test_weight_label_matches_log_key_in_table_chart_and_summary(self):
        key = "update_weights_time"
        self.current[key] = [120] * 20
        rows = self.judge().values()
        self.assertEqual(pc.LABELS[key], key)
        self.assertIn(f"| {key} |", pc.markdown_table("qwen3_4B", rows))
        self.assertEqual(pc.job_metrics(rows, summary.METRICS), (1, 8, [f"{key} +20.00%"]))

    def test_baseline_uses_untranslated_job_label_or_case(self):
        reporter = pc.AnnotationReporter()
        script = "nightly [A3 npu-16] performance/test_qwen3_5_35B_A3B.py [run3]"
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

    def test_jitter_no_longer_fails_step_time(self):
        self.current["step_time"] = [95, 105] * 10
        rows = self.judge()
        self.assertEqual(set(rows), set(pc.LABELS))
        self.assertNotIn("window_warning", rows["step_time"].detail)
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


class DemoLogHistoryTest(unittest.TestCase):
    case = "qwen3_30B_A3B"

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root / "output"
        self.enterContext(
            patch.dict(
                os.environ,
                PERF_LOG_DIR=str(self.root),
                PERF_30B_HISTORY_PREFIX="build1066-run",
                PERF_OUT_DIR=str(self.out),
                BUILDKITE="false",
            )
        )
        self.base = sim._generate(self.case, seed=1, steps=pc.MAX_STEPS)
        sim._write_log(self.base, self.root / "build1066-run1.log")

    def test_engine_values_override_requested_tp_and_context(self):
        log = self.root / "args.log"
        log.write_text(
            "vllm_tensor_parallel_size .... 8\nvllm_max_model_len .... None\n"
            "Engine: max_seq_len=40960, tensor_parallel_size=4, pipeline_parallel_size=1, data_parallel_size=1\n"
        )
        args = sim._logged_options(log)
        self.assertEqual(args["vllm_tensor_parallel_size"], "4")
        self.assertEqual(args["vllm_max_model_len"], "40960")

    def test_35b_training_group_and_engine_sizes(self):
        params, parallel = sim._report_parameters("qwen3_5_35B_A3B")
        values = dict(params)
        self.assertEqual(values["Total NPUs"], 16)
        self.assertEqual(values["Training group"], "1 × 8 NPUs")
        self.assertEqual(values["Rollout engines"], "2 × 4 NPUs")
        self.assertIn(("TP · Tensor", 2, 4), parallel)
        self.assertIn(("DP · Data", 4, 1), parallel)
        self.assertEqual(values["GDN implementation"], "fused_tp")
        self.assertEqual(len(sim._report_parameters("qwen3_4B")[1]), 5)

    def test_30b_log_settings_take_precedence_over_simulation(self):
        values = sim._simulated_options(self.case)
        values.update(rollout_batch_size=32, global_batch_size=256, vllm_gpu_memory_utilization=0.5)
        values.update(vllm_tensor_parallel_size=8, vllm_max_model_len=None)
        log = self.root / "old-30b.log"
        log.write_text(
            "".join(f"{k} .... {v}\n" for k, v in values.items())
            + "max_seq_len=40960, tensor_parallel_size=4, pipeline_parallel_size=1, data_parallel_size=1\n",
            encoding="utf-8",
        )
        params, parallel = sim._report_parameters(self.case, log)
        self.assertEqual(dict(params)["Rollout batch"], "32 × 8")
        self.assertEqual(dict(params)["Global batch"], "256")
        self.assertEqual(dict(params)["vLLM memory fraction"], "0.5")
        self.assertEqual(dict(params)["vLLM context limit"], "40960 tokens")
        self.assertIn(("TP · Tensor", 4, 4), parallel)

    def test_30b_reads_both_logs_and_exports_only_the_chosen_baseline(self):
        with (
            patch.object(pc.BaselineStore, "load", side_effect=AssertionError("Unexpected default baseline")),
            patch.object(pc.QuadChart, "render", return_value=[]),
            patch.object(pc.ConsoleReporter, "emit"),
            patch.object(summary, "publish_job") as publish,
            patch("builtins.print"),
        ):
            for run in ("2", "3", "4", "5"):
                with self.subTest(run=run), patch.dict(os.environ, PERF_HISTORY_RUN=run):
                    current = sim._generate(self.case, seed=int(run), steps=pc.MAX_STEPS)
                    sim._write_log(current, self.root / f"build1066-run{run}.log")
                    sim.run_simulated_case(self.case)
                    params = dict(publish.call_args.args[0].params)
                    self.assertNotIn("Baseline", params)
                    self.assertNotIn("Current", params)
                    result = json.loads((self.out / f"perf_{self.case}.json").read_text())
                    self.assertEqual(result["mode"], f"HISTORY-1-VS-{run}")
                    self.assertEqual(result["baseline"], "build1066-run1.log")
                    self.assertEqual(result["candidate"], f"build1066-run{run}.log")
                    self.assertEqual(result["curves"]["step_time"], [round(t, 4) for t in current["step_time"]])
                    baseline = json.loads((self.out / f"test_{self.case}_baseline_1.json").read_text())
                    self.assertEqual(baseline["curves"], self.base)
                    self.assertEqual(len(result["results"]), 8)

    def test_30b_rejects_self_comparison_and_missing_or_incomplete_logs(self):
        with self.assertRaises(ValueError):
            sim._history_pair(self.case, "1")
        with self.assertRaises(FileNotFoundError):
            sim._history_pair(self.case, "3")
        (self.root / "build1066-run3.log").write_text("partial log", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "step_time"):
            sim._history_pair(self.case, "3")


class DemoJobAnnotationTest(unittest.TestCase):
    def setUp(self):
        self.reporter = pc.AnnotationReporter(context="perf-demo", params=[("NPU", "8")])
        self.enterContext(
            patch.dict(
                os.environ,
                BUILDKITE="true",
                BUILDKITE_LABEL="【35B-EP · 历史第 1 次】对比第 2 次基线（20 步）",
                BUILDKITE_STEP_KEY="history",
            )
        )
        self.enterContext(patch.object(self.reporter, "_agent", return_value="agent"))
        self.post = self.enterContext(patch.object(pc, "_run_agent"))

    def test_one_job_annotation_with_short_title_and_charts(self):
        mean = pc.CheckResult("step_time", 1.08, 1.05, False, detail={"ratio": 1.08})
        charts = ["time.png", "throughput_accuracy.png"]
        with patch("os.path.exists", return_value=True):
            summary.publish_job(self.reporter, "fail", [mean], "### Performance overview", charts)
        self.post.assert_called_once()
        self.assertEqual(
            self.post.call_args.args[0],
            ["agent", "annotate", "--scope", "job", "--context", "history", "--style", "error"],
        )
        report = self.post.call_args.kwargs["input"]
        self.assertTrue(report.startswith("<details>\n<summary>"))
        self.assertTrue(report.endswith("</details>"))
        title, body = report.split("</summary>\n\n")
        self.assertIn('<span class="h3 bold mr2">35B-EP · 历史第 1 次</span>', title)
        self.assertNotIn("对比第 2 次基线", title)
        self.assertIn("1/1 失败", title)
        self.assertIn("步耗时 +8.00%", title)
        self.assertIn("Performance overview", body)
        self.assertIn("Run parameters", body)
        self.assertEqual(body.count("<img "), 2)
        _, top, bottom = body.split('<div class="flex flex-wrap items-start">')
        self.assertEqual(top.count("lg-col-6"), 2)
        self.assertLess(top.index("Performance overview"), top.index("Run parameters"))
        self.assertNotIn("<img ", top)
        self.assertEqual(bottom.count("lg-col-6"), 2)
        self.assertLess(bottom.index("artifact://time.png"), bottom.index("artifact://throughput_accuracy.png"))

    def test_configuration_without_images(self):
        params, parallel = sim._report_parameters("qwen3_30B_A3B")
        reporter = pc.AnnotationReporter(params=params, parallel_params=parallel)
        body = reporter.render_body("### Results", [])
        self.assertEqual(body.count("lg-col-6"), 2)
        self.assertIn("Training (Megatron)", body)
        self.assertIn("Inference (vLLM) · per engine", body)
        self.assertIn("Colocated", body)
        self.assertNotIn("<img ", body)

    def test_plain_label_and_pass(self):
        mean = pc.CheckResult("step_time", 1.01, 1.05, True, detail={"ratio": 1.01})
        with patch.dict(os.environ, BUILDKITE_LABEL="A & B <test>"):
            summary.publish_job(self.reporter, "pass", [mean], "## Report", [])
        title = self.post.call_args.kwargs["input"].split("</summary>")[0]
        self.assertIn("A &amp; B &lt;test&gt;", title)
        self.assertIn("PASS", title)
        self.assertIn("0/1 失败", title)
        self.assertIn("步耗时 +1.00%", title)

    def test_baseline_does_not_show_pass(self):
        summary.publish_job(self.reporter, "baseline", [], "仅生成基线", [])
        self.post.assert_called_once()
        self.assertIn("job", self.post.call_args.args[0])
        self.assertIn("info", self.post.call_args.args[0])
        body = self.post.call_args.kwargs["input"]
        self.assertIn("未执行指标比较", body)
        self.assertNotIn("PASS", body)
        self.assertNotIn("0/0", body)

    def test_offline_run_does_not_post(self):
        with patch.dict(os.environ, BUILDKITE="false"):
            summary.publish_job(self.reporter, "pass", [], "## Report", [])
        self.post.assert_not_called()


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
