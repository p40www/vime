"""CPU-only checks for the A2 diagnostic branch."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

NUM_GPUS = 0


@pytest.mark.parametrize("running", [True, False])
def test_cleanup_archives_before_removal(tmp_path, monkeypatch, running):
    cleanup = load("scripts/npu_oom/cleanup.py")
    out = tmp_path / "logs" / "35b_ep_05f1224c_run_BZlcLC6z"
    out.mkdir(parents=True)
    repo = tmp_path / "code"
    info = {
        "Id": "abc",
        "Image": "image",
        "Name": "/vime-35b-ep-oom",
        "Config": {"Cmd": ["bash", "scripts/npu_oom/train.sh", "run"], "Env": ["SECRET=private"]},
        "HostConfig": {"PidMode": ""},
        "Mounts": [
            {"Type": "bind", "Destination": "/root/vime", "Source": str(repo)},
            {"Type": "bind", "Destination": "/tmp/ray", "Source": str(out / "ray")},
        ],
        "State": {"Running": running, "OOMKilled": False},
    }
    assert cleanup.run_directory(info, repo / "other", tmp_path) is None
    assert cleanup.run_directory(dict(info, HostConfig={"PidMode": "host"}), repo, tmp_path) is None
    assert cleanup.run_directory(dict(info, Name="/vime-" + out.name), repo, tmp_path) == out
    events = []

    def docker(cmd, **kwargs):
        events.append(cmd[1])
        if cmd[1] == "stop":
            info["State"]["Running"] = False
        if cmd[1] == "logs":
            kwargs["stdout"].write(b"diagnostic output")

    monkeypatch.setattr(cleanup, "candidates", lambda: ["abc"])
    monkeypatch.setattr(cleanup, "inspect_container", lambda cid: info)
    monkeypatch.setattr(cleanup, "wait_idle", lambda: events.append("idle"))
    monkeypatch.setattr(cleanup.subprocess, "run", docker)
    cleanup.retire(repo, tmp_path)
    assert events == (["logs", "exec", "stop"] if running else []) + ["logs", "idle", "rm"]
    assert (out / "docker-exit.log").read_bytes() == b"diagnostic output"
    state = json.loads((out / "docker-exit.json").read_text())
    assert not state["State"]["Running"] and "Config" not in state


def load(relative):
    path = Path(__file__).resolve().parents[1] / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_disabled():
    trace = load("vime/utils/npu_trace.py")
    with trace.operation("noop", None):
        pass
    assert trace.trace_step(len) is len
    assert trace.wrap(len, "forward") is len


@pytest.mark.parametrize("fail", [False, True])
def test_trace(monkeypatch, tmp_path, fail):
    trace = load("vime/utils/npu_trace.py")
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
    tensor = SimpleNamespace(shape=(8448, 124160), dtype="torch.bfloat16",
                             numel=lambda: 8448 * 124160, is_contiguous=lambda: True)
    def convert(val):
        return val

    module = SimpleNamespace(float16_to_fp32=convert)
    monkeypatch.setitem(sys.modules, "megatron.core.transformer", SimpleNamespace(module=module))
    schedules = SimpleNamespace(forward_step=lambda: 3, backward_step=lambda: None)
    forward = schedules.forward_step
    monkeypatch.setitem(sys.modules, "megatron.core.pipeline_parallel", SimpleNamespace(schedules=schedules))
    monkeypatch.setitem(sys.modules, "megatron.core.optimizer.cpu_offloading.hybrid_optimizer", SimpleNamespace(HybridDeviceOptimizer=Hybrid))
    optimizer = SimpleNamespace(step=lambda: Hybrid().step())

    def step(*args):
        for _ in range(2):
            assert schedules.forward_step() == 3
            assert module.float16_to_fp32(tensor) is tensor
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
        assert module.float16_to_fp32 is convert

    rows = [json.loads(line) for line in next(dest.glob("rank6-*.jsonl")).read_text().splitlines()]
    assert [(r["micro"], r["used"]) for r in rows if r["event"] == "backward.end"][:2] == [(1, 100), (2, 100)]
    assert rows[-1]["event"] == ("train_step.error" if fail else "train_step.end")
    i = next(i for i, row in enumerate(rows) if row["event"] == "model.float16_to_fp32.begin")
    assert rows[i]["fp32_bytes"] == 4195614720
    assert report.interrupted_span(rows[:i + 1]) == rows[i]
    if fail:
        assert report.interrupted_span(rows)["event"] == "set_sub_optimizer_grads.begin"
    else:
        assert report.interrupted_span(rows) is None
    assert report.report(tmp_path) == (not fail)
    with next(dest.glob("rank6-*.jsonl")).open("a") as file:
        file.write('{"partial":')
    assert not report.report(tmp_path)
