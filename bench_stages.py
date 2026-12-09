#!/usr/bin/env python3
"""Compare matmul stages on the supplied 100-image input, without changing Main.c."""

import argparse
import csv
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent
LINE = re.compile(r"\[(\d+)] label: (\d+) / prob: (\S+)")


def predictions(path):
    result = []
    for line in path.read_text().splitlines():
        index, label, prob = LINE.fullmatch(line).groups()
        result.append((int(index), int(label), float(prob)))
    return result


def run(exe, gpu, stage, timing, expected):
    timing.unlink(missing_ok=True)
    output = ROOT / "Data/opencl_result.txt"
    env = dict(os.environ, VIT_GPU=str(gpu), VIT_STAGE=str(stage), VIT_TIMING_FILE=str(timing))
    env.pop("VIT_PROFILE_FILE", None)  # Measure the normal, unprofiled queue.
    start = time.perf_counter()
    process = subprocess.run([str(exe)], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE)
    total = time.perf_counter() - start
    if process.returncode != 0 or not timing.is_file():
        raise RuntimeError(f"GPU {gpu}, stage {stage} failed: {process.stderr!r}")
    with timing.open(newline="") as file:
        row, = csv.DictReader(file)
    if int(row["stage"]) != stage or int(row["images"]) != len(expected):
        raise RuntimeError(f"Unexpected timing metadata: {row}")
    actual = predictions(output)
    if len(actual) != len(expected) or any(
        a[:2] != b[:2] or not math.isfinite(a[2]) or abs(a[2] - b[2]) > 0.01
        for a, b in zip(actual, expected)
    ):
        raise RuntimeError(f"GPU {gpu}, stage {stage} failed the prediction check")
    return dict(gpu=gpu, **row, total_s=total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, nargs="+", default=[0])
    parser.add_argument("--stages", type=int, nargs="+", default=list(range(6)), choices=range(6))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--exe", type=Path, default=ROOT / "build/vit")
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or len(set(args.stages)) != len(args.stages):
        parser.error("Use at least one repeat and list each stage only once")
    expected = predictions(ROOT / "Data/answer_result.txt")
    if len(expected) != 100:
        raise RuntimeError("Expected the course's 100-image answer file")
    rows = []
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vit-stages-") as directory:
        timing = Path(directory) / "timing.csv"
        for gpu in args.gpu:
            # Warm each stage once, then rotate case order on each measured repeat.
            for stage in args.stages:
                run(args.exe.resolve(), gpu, stage, timing, expected)
            for repeat in range(args.repeats):
                i = repeat % len(args.stages)
                for stage in args.stages[i:] + args.stages[:i]:
                    row = run(args.exe.resolve(), gpu, stage, timing, expected)
                    row["repeat"] = repeat + 1
                    row["run_order"] = len(rows) + 1
                    rows.append(row)
                    print(f"GPU {gpu} stage {stage} repeat {repeat + 1}: "
                          f"forward {float(row['forward_s']):.3f}s, total {row['total_s']:.3f}s", flush=True)
    rows.sort(key=lambda row: (row["gpu"], row["repeat"], int(row["stage"])))
    with args.csv.open("w", newline="") as file:
        fields = ["gpu", "stage", "repeat", "run_order", "images", "setup_s", "forward_s", "cleanup_s", "total_s"]
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("\nMedians (setup / forward loop / total process, seconds):")
    for gpu in args.gpu:
        for stage in args.stages:
            cases = [r for r in rows if r["gpu"] == gpu and int(r["stage"]) == stage]
            times = [statistics.median(float(r[k]) for r in cases)
                     for k in ("setup_s", "forward_s", "total_s")]
            print(f"GPU {gpu} stage {stage}: " + " / ".join(f"{x:.3f}" for x in times))


if __name__ == "__main__":
    main()
