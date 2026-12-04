"""Verify two complete diagnostic prefixes against identical recorded planner inputs."""
import argparse
import json
from pathlib import Path

import numpy as np


def strip_times(value):
    if isinstance(value, dict):
        return {k: strip_times(v) for k, v in value.items() if k != "search_s"}
    if isinstance(value, list):
        return [strip_times(v) for v in value]
    return value


def read(folder, name):
    return [json.loads(line) for line in (folder / (name + ".jsonl")).read_text().splitlines()]


def check(reference, optimized):
    tokens = sorted(p.name for p in reference.iterdir() if p.is_dir())
    assert len(tokens) == 3 and set(tokens) == {p.name for p in optimized.iterdir() if p.is_dir()}
    checked = 0
    for token in tokens:
        a, b = reference / token, optimized / token
        steps = json.loads((a / "complete.json").read_text())["prefix_steps"]
        assert steps == json.loads((b / "complete.json").read_text())["prefix_steps"]
        left, right = read(a, "steps"), read(b, "steps")
        assert len(left) == len(right) == steps
        for x, y in zip(left, right):
            for key in x.keys() | y.keys():
                if key in {"timing", "total_s", "gpu_memory_mib"}:
                    continue
                assert strip_times(x[key]) == strip_times(y[key]), (token, x["iteration"], key)
        left, right = read(a, "end_to_end"), read(b, "end_to_end")
        assert len(left) == len(right) == steps
        for x, y in zip(left, right):
            for key in ("step", "trajectory", "full_digest"):
                assert x[key] == y[key], (token, x["step"], key)
        names = sorted(p.name for p in a.glob("replay_step_*.npz"))
        assert len(names) == steps and set(names) == {p.name for p in b.glob("replay_step_*.npz")}
        for name in names:
            with np.load(a / name) as l, np.load(b / name) as r:
                assert set(l.files) == set(r.files)
                for key in l.files:
                    v, w = l[key], r[key]
                    assert v.dtype == w.dtype and v.shape == w.shape and v.tobytes() == w.tobytes(), (token, name, key)
        checked += steps
    print(f"Passed all decision, trajectory and capture checks on {checked} steps.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("optimized", type=Path)
    args = parser.parse_args()
    check(args.reference, args.optimized)

