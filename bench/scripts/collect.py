"""Normalize three runs of each benchmark driver into one table, keeping every sample."""
import argparse
import csv
from pathlib import Path

STAGES = ["pyramid_us", "key_us", "phase_us", "solve_us", "smooth_us", "warp_us"]


def read_samples(folder):
    for driver in ("avx512", "avx2", "grace", "streams", "wasm", "gpu"):
        for run in range(1, 4):
            with (folder / f"{driver}-{run}.csv").open() as src:
                for row in csv.DictReader(src):
                    if row["format"] not in ("NV12", "BGR"):
                        continue
                    fmt = "NV12" if row["format"] == "NV12" else "BGR24"
                    name = row.get("path", driver)
                    workers = int(row.get("workers", 1))
                    n = int(row["n"])
                    if driver == "streams":
                        us = float(row["elapsed_us"]) / (workers * n)
                    else:
                        if int(row["valid"]) != (1 if driver == "gpu" else n):
                            raise ValueError(f"Invalid measurement in {name} run {run}")
                        us = float(row.get("total_us") or row.get("us_per_frame") or row["us"])
                    yield [name, run, row["width"], row["height"], fmt, workers, n,
                           row.get("elapsed_us", ""), f"{us:.5f}", f"{1e6 / us:.3f}",
                           *(row.get(k, "") for k in STAGES)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    samples = list(read_samples(args.folder))
    if len(samples) != 120 or len({tuple(r[:5]) for r in samples}) != 120:
        parser.error("Expected three complete runs of 40 configurations")
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["backend", "run", "width", "height", "format", "streams", "frames_per_stream",
                         "elapsed_us", "us_per_frame", "fps", *STAGES])
        writer.writerows(samples)
