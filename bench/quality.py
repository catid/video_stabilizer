"""Score replay CSV traces against external KLT motion traces (with optional baseline comparison)."""
import sys
from pathlib import Path
import numpy as np

if len(sys.argv) < 3:
    sys.exit("Usage: python3 bench/quality.py <klt_dir> <trace_dir> [baseline_trace_dir]")

klt_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
base_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else None


def load(p: Path):
    a = np.genfromtxt(p, delimiter=",", names=True)
    assert np.array_equal(a["i"], np.arange(len(a)))
    return a


def score(a, k):
    scale = k[:, 4] + 1j * k[:, 5]
    shift = k[:, 2] + 1j * k[:, 3]
    m = a[1:]
    estimate = (m["tx"] + 1j * m["ty"]) - shift
    ds = 1 + m["a"] + 1j * m["b"] - scale
    e = np.sqrt(abs(estimate) ** 2 + (320 ** 2 + 180 ** 2) * abs(ds) ** 2)
    c = 1 + a["ca"] + 1j * a["cb"]
    d = a["cx"] + 1j * a["cy"]
    view = c[1:] * scale / c[:-1]
    pan = c[1:] * shift + d[1:] - view * d[:-1]
    valid = k[:, 1] == 1
    triple = valid[1:] & valid[:-1]
    jerk = [
        np.sqrt(np.mean(abs(np.diff(x)[triple]) ** 2))
        for x in (pan, np.angle(view, deg=True), 100 * np.log(abs(view)))
    ]
    return e, m["matched"] == 1, jerk


if base_dir is not None:
    print("clip,n,miss,border,fast_hits,fast_n,hits1,joint_rms,ref_joint_rms,dT,dR,dZ,ref_dT,ref_dR,ref_dZ")
else:
    print("clip,n,miss,border,fast_hits,fast_n,hits1,joint_rms,dT,dR,dZ")

for file in sorted(out_dir.glob("*.csv")):
    if file.name == "stages.csv":
        continue
    name = file.stem
    klt_path = klt_dir / (name + ".input.motion.tsv")
    if not klt_path.exists():
        continue
    trace = load(file)
    klt = np.genfromtxt(klt_path, delimiter="\t", skip_header=1, usecols=(3, 11, 27, 28, 31, 34))
    assert len(trace) == len(klt) + 1 and np.array_equal(klt[:, 0], trace["i"][1:])
    e, m, j = score(trace, klt)
    v = klt[:, 1] == 1
    fast = v & (np.hypot(klt[:, 2], klt[:, 3]) >= 16)
    if base_dir is not None:
        base_path = base_dir / file.name
        if not base_path.exists():
            continue
        eb, mb, jb = score(load(base_path), klt)
        both = v & m & mb
        metrics = (np.sqrt(np.mean(e[both] ** 2)), np.sqrt(np.mean(eb[both] ** 2)), *j, *jb)
    else:
        valid_matched = v & m
        metrics = (np.sqrt(np.mean(e[valid_matched] ** 2)), *j)
    print(
        name,
        len(trace),
        int(np.sum(~m)),
        int(np.sum(trace["excursion"] > 1e-9)),
        int(np.sum(fast & m & (e <= 2))),
        int(np.sum(fast)),
        int(np.sum(v & m & (e <= 1))),
        *(round(float(x), 6) for x in metrics),
        sep=",",
    )
