"""CPU-only checks for the A2 diagnostic branch."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

NUM_GPUS = 0


def load(relative):
    path = Path(__file__).resolve().parents[1] / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_disabled():
    trace = load("vime/backends/megatron_utils/npu_trace.py")
    assert trace.trace_step(len) is len
    assert trace.wrap(len, "forward") is len


@pytest.mark.parametrize("fail", [False, True])
def test_trace(monkeypatch, tmp_path, fail):
    trace = load("vime/backends/megatron_utils/npu_trace.py")
    report = load("scripts/npu_oom/report.py")
    dest = tmp_path / "ranks"
    dest.mkdir()
    monkeypatch.setenv("VIME_NPU_TRACE_DIR", str(dest))
    npu = SimpleNamespace(
        current_device=lambda: 6,
        mem_get_info=lambda d: (100, 200),
        memory_allocated=lambda d: 60,
        memory_reserved=lambda d: 70,
        max_memory_allocated=lambda d: 75,
        max_memory_reserved=lambda d: 80,
    )

    class Hybrid:
        def step(self):
            self._set_sub_optimizer_grads()

        def _set_sub_optimizer_grads(self):
            if fail:
                raise RuntimeError("simulated failure")

    original = Hybrid.step
    schedules = SimpleNamespace(forward_step=lambda: 3, backward_step=lambda: None)
    forward = schedules.forward_step
    monkeypatch.setitem(sys.modules, "megatron.core.pipeline_parallel", SimpleNamespace(schedules=schedules))
    monkeypatch.setitem(sys.modules, "megatron.core.optimizer.cpu_offloading.hybrid_optimizer", SimpleNamespace(HybridDeviceOptimizer=Hybrid))
    optimizer = SimpleNamespace(step=lambda: Hybrid().step())

    def step(*args):
        for _ in range(2):
            assert schedules.forward_step() == 3
            schedules.backward_step()
        optimizer.step()
        return 42

    for rank in range(8):
        npu.current_device = lambda rank=rank: rank
        trace.start(rank, npu)
        try:
            for rollout in range(5):
                trace.rollout(rollout)
                run = trace.trace_step(step)
                if fail:
                    with pytest.raises(RuntimeError, match="simulated"):
                        run(None, rollout, 0, None, None, optimizer)
                    break
                assert run(None, rollout, 0, None, None, optimizer) == 42
        finally:
            trace._file.close()
        assert schedules.forward_step is forward and Hybrid.step is original

    rows = [json.loads(line) for line in next(dest.glob("rank6-*.jsonl")).read_text().splitlines()]
    assert [(r["micro"], r["used"]) for r in rows if r["event"] == "backward.end"][:2] == [(1, 100), (2, 100)]
    assert rows[-1]["event"] == ("train_step.error" if fail else "train_step.end")
    assert report.report(tmp_path) == (not fail)
    with next(dest.glob("rank6-*.jsonl")).open("a") as file:
        file.write('{"partial":')
    assert not report.report(tmp_path)
