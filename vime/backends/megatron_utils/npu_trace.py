"""Opt-in, per-actor NPU diagnostics for the PP=1 Megatron schedule."""

import json
import os
import time
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from unittest.mock import patch

_file = None
_npu = None
_context = {}


def start(rank, npu):
    global _file, _npu
    directory = os.getenv("VIME_NPU_TRACE_DIR")
    if not directory:
        return
    pid = os.getpid()
    device = npu.current_device()
    _context.update(rank=rank, device=device, pid=pid, rollout=None, step=None, micro=None)
    _npu = npu
    # A native allocation failure can terminate the worker without Python unwinding.
    _file = (Path(directory) / f"rank{rank}-pid{pid}.jsonl").open("a", buffering=1)
    mark("init")


def mark(event, **extra):
    if _file is None:
        return
    row = dict(_context, event=event, ns=time.time_ns(), **extra)
    try:
        d = _context["device"]
        free, total = _npu.mem_get_info(d)
        row.update(
            free=free,
            total=total,
            used=total - free,
            allocated=_npu.memory_allocated(d),
            reserved=_npu.memory_reserved(d),
            peak_allocated=_npu.max_memory_allocated(d),
            peak_reserved=_npu.max_memory_reserved(d),
        )
    except Exception as exc:
        row["probe_error"] = str(exc)[:400]
    _file.write(json.dumps(row) + "\n")


def rollout(index):
    if _file is not None:
        _context.update(rollout=index, step=None, micro=None)
        mark("train.begin")


@contextmanager
def span(name):
    if _file is None:
        yield
        return
    mark(name + ".begin")
    try:
        yield
    except BaseException as exc:
        mark(name + ".error", exception=type(exc).__name__, detail=str(exc)[:500])
        raise
    else:
        mark(name + ".end")


def wrap(fn, label):
    if _file is None:
        return fn

    @wraps(fn)
    def wrapped(*args, **kwargs):
        if label == "forward":
            _context["micro"] += 1
        with span(label):
            return fn(*args, **kwargs)

    return wrapped


@contextmanager
def _hooks(optimizer):
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer
    from megatron.core.pipeline_parallel import schedules

    # Only while this Ray actor runs its local step. No hooks on inference workers.
    with ExitStack() as stack:
        for owner, name, label in (
            (schedules, "forward_step", "forward"),
            (schedules, "backward_step", "backward"),
            (optimizer, "step", "optimizer"),
            (HybridDeviceOptimizer, "step", "hybrid_step"),
            (HybridDeviceOptimizer, "_set_sub_optimizer_grads", "set_sub_optimizer_grads"),
        ):
            stack.enter_context(patch.object(owner, name, wrap(getattr(owner, name), label)))
        yield


def trace_step(fn):
    if _file is None:
        return fn

    @wraps(fn)
    def traced(args, rollout_id, step_id, data_iterator, model, optimizer, *rest, **kwargs):
        _context.update(rollout=rollout_id, step=step_id, micro=0)
        try:
            with _hooks(optimizer), span("train_step"):
                return fn(args, rollout_id, step_id, data_iterator, model, optimizer, *rest, **kwargs)
        finally:
            _context.update(step=None, micro=None)

    return traced
