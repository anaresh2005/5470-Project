"""Generate the 5 final CS 5470 poster figures (PNG + PDF) from committed Perlmutter results.

Bars are the median of the timed iterations; every case has a straggler.
Run: uv run --with matplotlib python harness/final_plots.py
"""
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "final-plots"
MIB168 = 176160768

# Blue/orange/aqua are validated colorblind-safe.
C_NCCL, C_GEN, C_K2, C_REF = "#2a78d6", "#eb6834", "#1baf7a", "#a3a19a"
C_LIGHT = "#f5b59a"
C_PAPER = "#6250d6"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#6f6d67"
GRID, AXIS = "#e6e5df", "#c3c2b7"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10.5, "pdf.fonttype": 42, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.labelcolor": INK2, "ytick.labelcolor": MUTED,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.major.pad": 7, "ytick.major.pad": 6, "legend.frameon": False,
})


def load(path):
    """Post-delay ms per algorithm, in iteration order."""
    runs = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("RESULT,"):
            c = line.split(",")
            runs.setdefault(c[1], {})[int(c[3])] = float(c[7]) - float(c[4])
    return {alg: [v[i] for i in sorted(v)] for alg, v in runs.items()}


def style(ax, title, subtitle, value_axis=None):
    """Left-aligned title and subtitle. Labeled bars need no grid or value axis."""
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=30)
    ax.annotate(subtitle, (0, 1), xycoords="axes fraction", xytext=(0, 13),
                textcoords="offset points", fontsize=10.5, color=INK2, va="bottom")
    if value_axis == "y":
        ax.set_yticks([])
    elif value_axis == "x":
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)


def grouped(ax, labels, series, fmt="{:.1f}"):
    """series: [(name, values, color)]; one labeled bar per value."""
    w = 0.7 / len(series)
    for i, (name, vals, color) in enumerate(series):
        xs = [x + (i - (len(series) - 1) / 2) * w for x in range(len(labels))]
        bars = ax.bar(xs, vals, w, color=color, label=name, edgecolor="white", linewidth=2)
        ax.bar_label(bars, fmt=fmt.format, padding=2, fontsize=10.5, color=INK)
    ax.set_xticks(range(len(labels)), labels, fontsize=11)
    ax.margins(y=0.1)


def legend(fig, ax):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=len(l), fontsize=11, labelcolor=INK2)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.get_layout_engine().set(w_pad=0.1, h_pad=0.08, wspace=0.08)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def fig1_single_straggler():
    fig, ax = plt.subplots(figsize=(6.2, 4.3), layout="constrained")
    runs = {n: load(RES / f"slingshot{n}" / f"b{MIB168}-d20-g{n - 1}.log") for n in (4, 8)}
    nccl, gen = ([median(r[a]) for r in runs.values()] for a in ("nccl", "generated"))
    labels = [f"{n} GPUs\n{a / b:.2f}× speedup" for n, a, b in zip(runs, nccl, gen)]
    grouped(ax, labels, [("ncclAllReduce", nccl, C_NCCL), ("StragglAR", gen, C_GEN)])
    style(ax, "One late GPU, 1-port Slingshot (emulated)", "ms after a 20 ms straggler, 168 MiB · ties at 5 ms", "y")
    legend(fig, ax)
    save(fig, "fig1_single_straggler")


def fig2_compiler_ablation():
    ab = RES / "ablation"
    g = lambda f, alg="generated": median(load(ab / f"{f}.log")[alg])
    p1_4 = median(load(RES / f"mp4-20261130T012740Z/b{MIB168}-d5-g3.log")["generated"])
    panels = (
        ("4 GPUs, default network", [
            ("Paper's handwritten code", g("p2p4-p1", "handwritten"), C_PAPER), ("Generated", p1_4, C_LIGHT),
            ("Fused P2P (P=4)", g("p2p4-p4"), C_LIGHT), ("Wave (P=4)", g("mp4-p4"), C_GEN)]),
        ("8 GPUs, default network", [
            ("Generated", g("mp8-p1-topo0"), C_LIGHT), ("Topology-aware", g("mp8-p1-topo1"), C_LIGHT),
            ("Topology-aware wave (P=8)", g("mp8-p8-topo1"), C_GEN)]),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), layout="constrained")
    for ax, (title, rows) in zip(axes, panels):
        names, vals, colors = zip(*rows)
        base = dict(zip(names, vals))["Generated"]
        bars = ax.barh(range(len(rows)), vals, 0.62, color=colors)
        ax.bar_label(bars, [f"{v:.2f}" + (f"  ({base / v:.2f}×)" if c == C_GEN else "")
                            for v, c in zip(vals, colors)], padding=4, fontsize=10.5)
        ax.set_yticks(range(len(rows)), names, fontsize=11)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals) * 1.15)
        style(ax, title, "ms after a 5 ms straggler, 168 MiB · × vs. generated", "x")
    save(fig, "fig2_compiler_ablation")


def fig3_two_stragglers():
    cases = (("20_20", "Together"), ("15_20", "5 ms apart"), ("10_20", "10 ms apart"))
    fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
    grouped(ax, [l for _, l in cases], [
        (name, [median(load(RES / f"k2-slingshot/k{k}-d{tag}.log")[alg]) for tag, _ in cases], color)
        for k, alg, color, name in ((1, "nccl", C_NCCL, "ncclAllReduce"),
                                    (1, "generated", C_GEN, "One-straggler schedule"),
                                    (2, "generated", C_K2, "Two-straggler schedule"))])
    style(ax, "Two late GPUs, 1-port Slingshot (emulated)", "ms after the last GPU arrives · 8 GPUs, 168 MiB", "y")
    legend(fig, ax)
    save(fig, "fig3_two_stragglers")


def vit_steps():
    out = {}
    for line in (RES / "train-vit_b_16-slingshot/d30.log").read_text().splitlines():
        if line.startswith("STEP,"):
            c = line.split(",")
            out.setdefault(c[1], []).append(float(c[5]))
    return out["nccl"], out["stragglar"]


def fig4_training():
    fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
    for vals, color, name in zip(vit_steps(), (C_NCCL, C_GEN), ("Stock NCCL", "StragglAR")):
        ax.plot(range(1, len(vals) + 1), vals, color=color, lw=2.5, marker="o", ms=6, mec="white", mew=1)
        ax.annotate(f"{name}\nmedian {median(vals):.1f} ms", (len(vals), median(vals)), xytext=(12, 0),
                    textcoords="offset points", va="center", fontsize=10.5)
    ax.set_xlim(0.5, 19.2)
    ax.set_ylim(270, 295)
    ax.set_xticks([1, 5, 10, 15])
    ax.set_yticks([270, 280, 290])
    ax.grid(axis="y")
    ax.set_xlabel("Training step")
    style(ax, "ViT-B/16 step time with a 30 ms straggler",
          "ms per step, axis starts at 270 · 8 GPUs, 1-port Slingshot (emulated)")
    save(fig, "fig4_training")


# Devraj et al., "Efficient AllReduce with Stragglers", arXiv:2505.23523.
# Sec. 4.1: 8.3% faster (4xA100 Perlmutter node) and >25% (8-GPU DGX), over baselines
# reimplemented on NCCL P2P. Table 1: complexity. Table 2: training speedups over Ring.
PAPER_SPEEDUP = {4: 1.083, 8: 1.25}
PAPER_TRAINING = (("Llama-3.2", 4.75), ("Phi-3", 4.43), ("Qwen-2.5", 2.39))


def fig5_paper_comparison():
    ns = (4, 8)
    runs = [load(RES / f"slingshot{n}" / f"b{MIB168}-d20-g{n - 1}.log") for n in ns]
    ours = [median(r["nccl"]) / median(r["generated"]) for r in runs]
    theory = [(2 * (n - 1) / n) * (n - 1) / (n + lg - 2) for n, lg in ((4, 2), (8, 3))]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), layout="constrained", gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    grouped(ax, ["4 GPUs", "8 GPUs"], [("Theory (vs. Ring)", theory, C_REF),
                                       ("Paper (vs. P2P baselines)", [PAPER_SPEEDUP[n] for n in ns], C_PAPER),
                                       ("Ours (vs. ncclAllReduce)", ours, C_GEN)], "{:.2f}×")
    for t in ax.texts:  # the paper reports the 8-GPU result as a lower bound
        if t.get_text() == "1.25×":
            t.set_text(">1.25×")
    ax.axhline(1, color=INK2, lw=1, ls=(0, (4, 3)))
    style(ax, "AllReduce speedup", "Ours: 1-port Slingshot (emulated), 168 MiB, 20 ms late", "y")

    nccl, strag = map(median, vit_steps())
    names = [m for m, _ in PAPER_TRAINING] + ["ViT-B/16"]
    vals = [v for _, v in PAPER_TRAINING] + [(nccl / strag - 1) * 100]
    ax = axes[1]
    bars = ax.bar(names, vals, 0.6, color=[C_PAPER] * 3 + [C_GEN])
    ax.bar_label(bars, [f"{v:.2f}%" for v in vals], padding=3, fontsize=10.5)
    ax.margins(y=0.1)
    style(ax, "Training speedup", "Paper: natural stragglers · ours: 30 ms injected", "y")
    legend(fig, axes[0])
    save(fig, "fig5_paper_comparison")


def fig6_pipelining_returns():
    """Diminishing returns of wave pipelining, drawn to match the poster's own bar charts.

    Laid out in poster points (1 unit = 1 pt, y grows down) with the poster's measured
    geometry and type, so the PDF drops onto the poster at 100% with no rescaling.
    """
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Rectangle

    fonts = Path(__file__).resolve().parent / "fonts"
    reg = lambda size: FontProperties(fname=fonts / "IBMPlexSans-Regular.ttf", size=size)
    bold = lambda size: FontProperties(fname=fonts / "IBMPlexSans-Bold.ttf", size=size)
    ink, caption_ink, base_ink = "#141414", "#4d4d4d", "#9aa3ad"
    # Poster palette (blue #3358c4 = NCCL is left out: every bar here is our code).
    series = (("No pipelining", 1, "#9e9e99"), ("4 slices", 4, "#b9821a"), ("8 slices", 8, "#0a9a92"))

    ab = RES / "ablation"
    gen = lambda f: median(load(f)["generated"])
    groups = {  # P -> ms after a 5 ms straggler, 168 MiB, default (NVLink) network
        "4 GPUs": {1: gen(RES / f"mp4-20261130T012740Z/b{MIB168}-d5-g3.log"),
                   4: gen(ab / "mp4-p4.log"), 8: gen(ab / "mp4-p8.log")},
        "8 GPUs": {1: gen(ab / "mp8-p1-topo1.log"), 4: gen(ab / "mp8-p4-topo1.log"),
                   8: gen(ab / "mp8-p8-topo1.log")},
    }

    W, H = 911.0, 410.0  # same footprint as the poster's "Time to finish" chart
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    # Poster geometry: 115.2 pt bars, 14.4 pt gaps, tallest bar 183.6 pt, baseline at y=320.4.
    bar_w, gap, tallest, base_y = 115.2, 14.4, 183.6, 320.4
    scale = tallest / max(v for g in groups.values() for v in g.values())
    for gx, (name, vals) in zip((227.7, 683.1), groups.items()):
        ax.plot([gx - 213.3, gx + 213.3], [base_y, base_y], color=base_ink, lw=2.1, solid_capstyle="butt")
        x = gx - (len(series) * bar_w + (len(series) - 1) * gap) / 2
        for _, p, color in series:
            h = vals[p] * scale
            ax.add_patch(Rectangle((x, base_y - h), bar_w, h, color=color, lw=0))
            ax.text(x + bar_w / 2, base_y - h - 11, f"{vals[p]:.1f}", fontproperties=reg(26.5),
                    color=ink, ha="center", va="baseline")
            x += bar_w + gap
        ax.text(gx, 362.6, name, fontproperties=bold(29.5), color=ink, ha="center", va="baseline")

    # Legend: 24.5 pt swatches, 12.5 pt to the label, 47 pt between entries, centered.
    renderer = fig.canvas.get_renderer()
    widths = [ax.text(0, 0, lbl, fontproperties=reg(23)).get_window_extent(renderer).width * 72 / fig.dpi
              for lbl, _, _ in series]
    for t in ax.texts[-len(series):]:
        t.remove()
    x = (W - sum(24.5 + 12.5 + w for w in widths) - 47 * (len(series) - 1)) / 2
    for (lbl, _, color), w in zip(series, widths):
        ax.add_patch(Rectangle((x, 5), 24.5, 24.5, color=color, lw=0))
        ax.text(x + 37, 28.8, lbl, fontproperties=reg(23), color=ink, va="baseline")
        x += 24.5 + 12.5 + w + 47

    ax.text(W / 2, 78.7, "Pipelining: time after the late GPU arrives (ms, lower is better)",
            fontproperties=bold(28.5), color=ink, ha="center", va="baseline")
    ax.text(W / 2, 401.3, "One GPU 5 ms late · 168 MiB · median of 10 runs · NVLink",
            fontproperties=reg(21), color=caption_ink, ha="center", va="baseline")

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig6_pipelining_returns.{ext}", dpi=220,
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


if __name__ == "__main__":
    fig1_single_straggler()
    fig2_compiler_ablation()
    fig3_two_stragglers()
    fig4_training()
    fig5_paper_comparison()
    fig6_pipelining_returns()
    print(f"Wrote 6 PNG+PDF poster figures to {OUT}")
