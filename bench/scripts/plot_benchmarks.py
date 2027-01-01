"""Render the publication figures from the checked-in measurements."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/charts"
BG, GRID, INK, DIM = "#0c1522", "#273749", "#f2f6fc", "#afc2d7"
MINT, BLUE, ORANGE, GOLD = "#55e1c4", "#90aeff", "#ffab78", "#ffd379"
FORMATS = {"NV12": MINT, "BGR24": BLUE}
SIZES = {720: "720p", 1080: "1080p", 2160: "4K"}
BACKENDS = {
    "avx512": ("Zen 5", "AVX-512  ·  1 thread"),
    "avx2": ("Zen 5", "AVX2  ·  1 thread"),
    "grace": ("Grace", "NEON  ·  1 thread"),
    "streams": ("Grace", "NEON  ·  4 streams"),
    "wasm": ("WebAssembly", "Freestanding  ·  V8"),
    "resident": ("CUDA (opt-in)", "Device resident"),
    "PCIe": ("CUDA (opt-in)", "With PCIe transfers"),
}


def read(name):
    with (ROOT / "results" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def medians():
    groups = defaultdict(list)
    for r in read("throughput"):
        groups[r["backend"], int(r["height"]), r["format"]].append(r)
    expected = {(b, h, f) for b in BACKENDS for h in SIZES for f in FORMATS
                if b != "wasm" or h != 2160}
    if groups.keys() != expected or any(sorted(r["run"] for r in g) != ["1", "2", "3"]
                                        for g in groups.values()):
        raise ValueError("Incomplete throughput matrix")
    # Use stages from the same run as the median wall time.
    return {k: sorted(v, key=lambda r: float(r["us_per_frame"]))[1] for k, v in groups.items()}


def label(fig, x, y, text, size=13, color=INK, bold=False, **kwargs):
    fig.text(x, y, text, color=color, fontsize=size, weight="bold" if bold else "normal",
             va="center", **kwargs)


def figure(title, subtitle, height=9):
    fig = plt.figure(figsize=(15, height), facecolor=BG)
    label(fig, .035, .936, title, 25, bold=True)
    label(fig, .035, .881, subtitle, 14, DIM)
    return fig


def key(fig, x, y, text, color, dashed=False):
    fig.add_artist(Line2D([x, x+.024], [y, y], transform=fig.transFigure, color=color,
                          lw=2 if dashed else 7, ls="--" if dashed else "-", solid_capstyle="butt"))
    label(fig, x+.032, y, text, 13, bold=True)


def axes(fig, rect):
    ax = fig.add_axes(rect, facecolor=BG)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=DIM, labelsize=12, length=0, pad=8)
    ax.set_yticks([])
    ax.set_axisbelow(True)
    return ax


def panels(fig, count, top, bottom):
    for j, (h, title) in enumerate(SIZES.items()):
        left = .218 + .257 * j
        label(fig, left, top+.04, title, 17, bold=True)
        ax = axes(fig, [left, bottom, .235, top-bottom])
        ax.set_ylim(count-.5, -.5)
        for i in range(count+1):
            ax.axhline(i-.5, lw=1, color=GRID)
        ax.grid(axis="x", lw=.7, color=GRID)
        yield ax, h


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"vstab_{name}.png", dpi=144, pil_kwargs={"optimize": True})
    plt.close(fig)


def throughput(data):
    fig = figure("Throughput by platform", "Synthetic video   /   Median frames per second over three runs")
    key(fig, .615, .925, "NV12", MINT)
    key(fig, .72, .925, "BGR24", BLUE)
    key(fig, .835, .925, "60 FPS", GOLD, True)
    top, bottom = .78, .135
    for i, (name, detail) in enumerate(BACKENDS.values()):
        y = top - (top-bottom) * (i+.5) / len(BACKENDS)
        label(fig, .035, y+.017, name, 15, bold=True)
        label(fig, .035, y-.017, detail, 12, DIM)
    for ax, h in panels(fig, len(BACKENDS), top, bottom):
        ax.set_xscale("log")
        ax.set_xlim(32, 27500)
        ax.set_xticks([60, 300, 1500, 7500], ["60", "300", "1,500", "7,500"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.get_xticklabels()[0].set_color(GOLD)
        ax.axvline(60, color=GOLD, lw=1.4, ls=(0, (4, 3)), zorder=2)
        for i, backend in enumerate(BACKENDS):
            if backend == "wasm" and h == 2160:
                ax.text(104, i, "Unmeasured", color=DIM, fontsize=12, va="center")
                continue
            for dy, (fmt, color) in zip((-.19, .19), FORMATS.items()):
                fps = float(data[backend, h, fmt]["fps"])
                ax.barh(i+dy, fps-32, left=32, height=.19, color=color)
                ax.text(fps*1.13, i+dy, f"{fps:,.0f}", color=color, fontsize=12,
                        weight="bold", va="center")
    label(fig, .035, .035, "Log scale   /   Four Grace streams share three cores. CUDA uses one stream on a Blackwell GPU.", 12, DIM)
    save(fig, "throughput_by_arch")


def stages(data):
    colors = [MINT, BLUE, "#c494ef", ORANGE, "#637992"]
    fig = figure("Where frame time goes", "Single thread   /   Microseconds per frame   /   Each resolution has its own scale", 8)
    for x, text, color in zip((.035, .267, .489, .704, .838),
                              ("Pyramid + features", "FFT correlation", "Sparse KLT solve", "Warp", "Other"), colors):
        key(fig, x, .795, text, color)
    top, bottom = .68, .135
    rows = [(b, fmt) for b in ("avx512", "avx2", "grace") for fmt in FORMATS]
    for i, (backend, fmt) in enumerate(rows):
        _, detail = BACKENDS[backend]
        y = top - (top-bottom) * (i+.5) / len(rows)
        label(fig, .035, y, detail.split()[0], 14, bold=True)
        label(fig, .139, y, fmt, 12, DIM)
    ticks = {720: [0, 500, 1000, 1500, 2000], 1080: [0, 1000, 2000, 3000, 4000],
             2160: [0, 4000, 8000, 12000, 16000]}
    for ax, h in panels(fig, len(rows), top, bottom):
        ax.set_xticks(ticks[h])
        ax.set_xlim(0, ticks[h][-1]*1.42)
        for i, (backend, fmt) in enumerate(rows):
            row = data[backend, h, fmt]
            total = float(row["us_per_frame"])
            pyr, keys, corr, solve, warp = (float(row[k+"_us"]) for k in ("pyramid", "key", "phase", "solve", "warp"))
            values = [pyr+keys, corr, solve, warp]
            left = 0
            for value, color in zip(values+[total-sum(values)], colors):
                ax.barh(i, value, left=left, height=.5, color=color)
                left += value
            ax.annotate(f"{total:,.0f}", (total, i), xytext=(6, 0), textcoords="offset points",
                        fontsize=12, weight="bold", color=INK, va="center")
    label(fig, .035, .035, "Zen 5 runs AVX-512 and AVX2. Grace runs NEON. Other includes input copies, smoothing and untimed work.", 12, DIM)
    save(fig, "stage_breakdown")


def quality():
    row, = read("stability_clips")
    trace = read("drone_motion")
    if len(trace) != int(row["frames"]) or row["clip"] != "drone":
        raise ValueError("Expected the full drone clip")
    fig = figure("Stabilizing a drone shot", "Simulated camera shake   /   720p at 30 FPS   /   "
                 f"{row['frames']} frames   /   {row['border_frames']} frames with exposed borders")
    key(fig, .702, .929, "Original", ORANGE)
    key(fig, .838, .929, "Stabilized", MINT)
    for left, metric, title in [(.035, "klt", "KLT residual RMS  ·  px"), (.525, "jerk", "Translation jerk RMS  ·  px/frame³")]:
        label(fig, left, .785, title, 15, bold=True)
        a, b = (float(row[v+"_"+metric]) for v in ("input", "stabilized"))
        label(fig, left+.437, .785, f"{100*(b/a-1):+.1f}%".replace("-", "−"), 18, MINT, True, ha="right")
        ax = axes(fig, [left, .642, .437, .102])
        limit = max(a, b)
        ax.set_xlim(0, limit*1.2)
        ax.set_ylim(-.5, 1.5)
        ax.set_xticks([])
        for y, val, color in ((1, a, ORANGE), (0, b, MINT)):
            ax.barh(y, val, color=color, height=.51)
            ax.text(val+.025*limit, y, f"{val:.2f}", va="center", color=color, fontsize=14, weight="bold")

    label(fig, .035, .57, "Horizontal motion between frames", 16, bold=True)
    label(fig, .962, .57, f"{row['klt_pairs']} paired KLT measurements", 13, DIM, ha="right")
    label(fig, .035, .297, "Correction applied to each frame", 16, bold=True)
    key(fig, .655, .297, "Horizontal", BLUE)
    key(fig, .835, .297, "Vertical", "#d4a4fc")
    t = [float(r["seconds"]) for r in trace]
    last = max(i for i, r in enumerate(trace) if r["input_dx"])
    for bottom, fields, unit in [
        (.356, [("input_dx", ORANGE), ("stabilized_dx", MINT)], "px/frame"),
        (.094, [("correction_x", BLUE), ("correction_y", "#d4a4fc")], "px"),
    ]:
        ax = axes(fig, [.14, bottom, .822, .165])
        if last + 1 < len(t):
            ax.axvspan(t[last+1], t[-1], color="#202e41")
        ax.axhline(0, color="#486078", lw=1)
        for field, color in fields:
            ax.plot(t, [float(r[field] or "nan") for r in trace], color=color, lw=1.75)
        ax.set_xlim(0, t[-1])
        ax.set_xticks(range(7), [f"{i} s" for i in range(7)])
        ax.set_yticks([-20, 0, 20])
        ax.set_ylim(-30, 30)
        ax.tick_params(labelbottom=unit == "px")
        ax.grid(lw=.8, color=GRID)
        label(fig, .035, bottom+.082, unit, 12, DIM)
    if last + 1 < len(t):
        label(fig, .035, .026, "The shaded interval marks the source fade where KLT tracks were lost. Crop checks include every frame.", 12, DIM)
    save(fig, "stability_quality")


if __name__ == "__main__":
    data = medians()
    throughput(data)
    stages(data)
    quality()
