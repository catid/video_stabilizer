"""Score the 720p30 drone fixture using independent tracks on both rendered views."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile

import cv2 as cv
import numpy as np

N = 198
FPS = 30


def motion(prev, curr):
    p = cv.goodFeaturesToTrack(prev, 200, 0.01, 12)
    if p is None or len(p) < 12:
        return None
    q, ok, _ = cv.calcOpticalFlowPyrLK(prev, curr, p, None, winSize=(21, 21), maxLevel=3)
    keep = ok.ravel().astype(bool)
    if keep.sum() < 12:
        return None
    # Half-size pixel centers back to full resolution, relative to the cropped center.
    src, dst = (a[keep, 0] * 2 + 0.5 - [608, 328] for a in (p, q))
    fit, inliers = cv.estimateAffinePartial2D(src, dst, ransacReprojThreshold=3)
    if fit is None or inliers.sum() < max(12, 0.4 * len(src)):
        return None
    return fit[0, 0], fit[1, 0], fit[0, 2], fit[1, 2]


def track(path, crop):
    steps = np.full((N, 4), np.nan)
    w, h = 1216 + 2 * crop, 656 + 2 * crop
    with path.open("rb") as f:
        for i in range(N):
            frame = np.fromfile(f, np.uint8, w * h * 3 // 2).reshape(-1, w)
            y = frame[crop:crop+656, crop:crop+1216]
            curr = cv.resize(y, (608, 328), interpolation=cv.INTER_AREA)
            if i:
                step = motion(prev, curr)
                if step is not None:
                    steps[i] = step
            prev = curr
    return steps


def score(steps):
    def residual(x):
        return x[5:-5] - np.convolve(x, np.ones(11) / 11, "valid")

    scale = steps[:, 0] + 1j * steps[:, 1]
    shift = steps[:, 2] + 1j * steps[:, 3]
    # RMS across the four quarter-frame points. Shift already measures a frame step.
    error = np.hypot(abs(residual(shift)), np.hypot(304, 164) * abs(residual(scale)))
    jerk = np.diff(shift, n=2)
    return [f"{np.sqrt(np.nanmean(abs(x)**2)):.6f}" for x in (error, jerk)]


def measure(args, folder):
    info = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                    "-show_entries", "stream=width,height,avg_frame_rate",
                                    "-of", "json", args.clip])
    stream, = json.loads(info)["streams"]
    if (stream["width"], stream["height"], stream["avg_frame_rate"]) != (1280, 720, f"{FPS}/1"):
        raise ValueError("Expected a 1280×720 video at 30 FPS")
    raw, stable = folder / "input.nv12", folder / "output.nv12"
    subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-filter_threads", "1",
                    "-i", args.clip, "-an", "-pix_fmt", "nv12", "-f", "rawvideo", raw], check=True)
    if raw.stat().st_size != N * 1280 * 720 * 3 // 2:
        raise ValueError("Expected 198 packed 1280×720 NV12 frames")
    with raw.open("rb") as src, stable.open("wb") as dst:
        subprocess.run([args.pipe.resolve()], stdin=src, stdout=dst, check=True)
    if stable.stat().st_size != N * 1216 * 656 * 3 // 2:
        raise ValueError("Unexpected output length")

    times = []
    previous = None
    for _ in range(3):
        with raw.open("rb") as src:
            run = subprocess.run([args.replay.resolve(), "1", str(N), "drone"], stdin=src,
                                 env=dict(os.environ, VSTAB_FORMAT="nv12"), capture_output=True,
                                 text=True, check=True)
        if previous is not None and previous != run.stdout:
            raise ValueError("Replay motion changed across timings")
        previous = run.stdout
        times.append(float(run.stderr.strip().split(",")[-2]))
    trace = np.genfromtxt(io.StringIO(previous), names=True, delimiter=",")
    if not np.array_equal(trace["i"], np.arange(N)) or not np.isfinite(trace["excursion"]).all():
        raise ValueError("Missing replay frames or invalid crop check")

    a, b = track(raw, 32), track(stable, 0)
    valid = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    a[~valid] = b[~valid] = np.nan
    windows, triples = [np.count_nonzero(np.convolve(valid.astype(int), np.ones(k), "valid") == k)
                        for k in (11, 3)]
    if not windows or not triples:
        raise ValueError("Insufficient paired tracks")
    borders = np.count_nonzero(trace["excursion"] > 1e-9)
    misses = np.count_nonzero(trace["valid"][1:] == 0)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "stability_clips.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["clip", "frames", "source_fps", "klt_pairs", "windows", "triples",
                         "input_klt", "input_jerk", "stabilized_klt", "stabilized_jerk",
                         "misses", "border_frames", "us_1", "us_2", "us_3", "fps", "sha256"])
        writer.writerow(["drone", N, FPS, valid.sum(), windows, triples, *score(a), *score(b),
                         misses, borders, *times, f"{1e6 / np.median(times):.3f}",
                         hashlib.sha256(args.clip.read_bytes()).hexdigest()])
    with (args.output / "drone_motion.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        fields = [v+"_"+k for v in ("input", "stabilized") for k in ("a", "b", "dx", "dy")]
        writer.writerow(["frame", "seconds", *fields, "correction_x", "correction_y", "matched", "excursion"])
        for i, r in enumerate(trace):
            pair = [f"{x:.10g}" for x in (*a[i], *b[i])] if valid[i] else [""] * 8
            writer.writerow([i, f"{i/FPS:.6f}", *pair, r["cx"], r["cy"], int(r["valid"]), r["excursion"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("clip", "replay", "pipe", "output"):
        parser.add_argument(arg, type=Path)
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    with tempfile.TemporaryDirectory() as tmp:
        measure(parser.parse_args(), Path(tmp))
