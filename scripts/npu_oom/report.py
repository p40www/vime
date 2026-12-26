"""Read a live or finished run with Python 3.8+, including abrupt worker exits."""

import collections
import json
import re
import sys
from pathlib import Path


def describe(row):
    return f"r{row['rollout']}/s{row['step']}/mb{row['micro']} {row['event']}"


def interrupted_span(rows):
    # Native exits leave a begin record. Python exceptions unwind inner spans first.
    active = {}
    for row in rows:
        name, _, suffix = row["event"].rpartition(".")
        if row["event"] == "train.begin":
            active.clear()  # Rollout marker, not a paired span.
        elif suffix == "begin":
            active[name] = row
        elif suffix == "end":
            active.pop(name, None)
        elif suffix == "error" and name in active:
            return active[name]
    return active[next(reversed(active))] if active else None


def report(root):
    ranks = set()
    ok = True
    print("Device MiB at sampled boundaries. Peaks are cumulative PyTorch counters.")
    for path in sorted((root / "ranks").glob("rank*.jsonl")):
        rows = []
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print("Partial record:", path.name)
                ok = False
        if not rows:
            continue
        last = rows[-1]
        rank = last["rank"]
        counts = collections.Counter(r["event"] for r in rows)
        done = {r["rollout"] for r in rows if r["event"] == "train_step.end"}
        complete = rank not in ranks and done == set(range(5)) and counts["forward.end"] == counts["backward.end"] > 0 and counts["optimizer.end"] == 5 and counts["set_sub_optimizer_grads.end"] >= 5 and not any("probe_error" in r or "exception" in r for r in rows)
        ranks.add(rank)
        ok &= complete
        print(f"\n{path.name} complete={complete} done={sorted(done)} last={describe(last)} ns={last['ns']}")
        print("  counts:", {k: counts[k] for k in ("forward.end", "backward.end", "optimizer.end", "set_sub_optimizer_grads.end")})
        for rollout in sorted({r["rollout"] for r in rows if r["rollout"] is not None}):
            valid = [r for r in rows if r["rollout"] == rollout and "free" in r]
            if not valid:
                continue
            low = min(valid, key=lambda r: r["free"])
            print(f"  {describe(low)} min_free={low['free'] / 2**20:.1f} allocated={low['allocated'] / 2**20:.1f} reserved={low['reserved'] / 2**20:.1f} peak_allocated={low['peak_allocated'] / 2**20:.1f} peak_reserved={low['peak_reserved'] / 2**20:.1f}")
        if not complete:
            op = interrupted_span(rows)
            if op:
                print("  interrupted or active:", describe(op), "ns", op["ns"], "free_bytes", op.get("free"))
                if "fp32_bytes" in op:
                    print(f"  shape={op['shape']} dtype={op['dtype']} contiguous={op['contiguous']} "
                          f"one_fp32_tensor_MiB={op['fp32_bytes'] / 2**20:.2f}")
            for r in rows[-6:]:
                print(" ", describe(r), "free_bytes", r.get("free"), r.get("probe_error", r.get("detail", ""))[:180])

    pattern = re.compile(r"aclrtMallocPhysical failed|halMemCreate failed|out of memory|OutOfMemoryError|EI0006", re.I)
    sources = [root / "train.log", *(root / "ascend").rglob("plog*.log")]
    for path in sources:
        if not path.is_file():
            continue
        with path.open(errors="replace") as src:
            for n, line in enumerate(src, 1):
                if pattern.search(line):
                    print(f"{path.name}:{n} {line.strip()[:420]}")
                    break
    print("Missing ranks:", sorted(set(range(8)) - ranks))
    return ok and ranks == set(range(8))


if __name__ == "__main__":
    sys.exit(0 if report(Path(sys.argv[1])) else 1)
