"""Training-only cache cleanup between variable-length dynamic microbatches."""

import ast
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

NUM_GPUS = 0


GIB = 1024**3


def _load_wrapper():
    path = Path(__file__).resolve().parents[1] / "vime/backends/megatron_utils/model.py"
    definition = next(
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == "_wrap_forward_step_with_memory_cleanup"
    )
    return path, definition


def _run_wrapper(definition, path, original, args):
    state = {"free": 2 * GIB, "allocated": 2 * GIB, "reserved": 3 * GIB, "clears": 0}
    logs = []

    def clear_memory():
        state["clears"] += 1
        state["free"] += GIB
        state["reserved"] = GIB

    accelerator = SimpleNamespace(
        current_device=lambda: 0,
        mem_get_info=lambda device: (state["free"], 64 * GIB),
        memory_allocated=lambda device: state["allocated"],
        memory_reserved=lambda device: state["reserved"],
    )
    logger = SimpleNamespace(info=lambda fmt, *values: logs.append(fmt % values))
    namespace = {
        "Namespace": Namespace,
        "accelerator": accelerator,
        "clear_memory": clear_memory,
        "logger": logger,
    }
    isolated = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            definition,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(isolated), str(path), "exec"), namespace)
    wrapped = namespace["_wrap_forward_step_with_memory_cleanup"](original, args)
    return wrapped, state, logs


@pytest.mark.parametrize("enabled", [False, True])
def test_clear_memory_per_microbatch_wrapper(enabled):
    path, definition = _load_wrapper()
    calls = []
    result = object()

    def forward_step(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    wrapped, state, logs = _run_wrapper(definition, path, forward_step, Namespace(clear_memory_per_microbatch=enabled))
    if enabled:
        assert wrapped is not forward_step
    else:
        assert wrapped is forward_step
    assert wrapped(1, key=2) is result
    assert calls == [((1,), {"key": 2})]
    assert state["clears"] == int(enabled)
    assert len(logs) == int(enabled)
    if enabled:
        assert "free 2.00 -> 3.00 GiB" in logs[0]
        assert "allocated 2.00 GiB" in logs[0]
        assert "reserved 3.00 -> 1.00 GiB" in logs[0]


def test_clear_memory_per_microbatch_defaults_off_when_attribute_missing():
    path, definition = _load_wrapper()

    def forward_step():
        return None

    wrapped, state, logs = _run_wrapper(definition, path, forward_step, Namespace())
    assert wrapped is forward_step
    wrapped()
    assert state["clears"] == 0
    assert logs == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
