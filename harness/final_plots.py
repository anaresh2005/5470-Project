"""Generate the 5 final CS 5470 poster figures (PNG + PDF) from committed Perlmutter results.

Every bar is the median of the timed iterations; every case has a straggler.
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


def style(ax, title, subtitle, grid="y"):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=28)
    ax.annotate(subtitle, (0, 1), xycoords="axes fraction", xytext=(0, 13),
                textcoords="offset points", fontsize=10, color=INK2, va="bottom")
    ax.grid(axis=grid)


def grouped(ax, labels, series, fmt="{:.1f}"):
    """series: [(name, values, color)]; one labeled bar per value."""
    w = 0.78 / len(series)
    for i, (name, vals, color) in enumerate(series):
        xs = [x + (i - (len(series) - 1) / 2) * w for x in range(len(labels))]
        bars = ax.bar(xs, vals, w, color=color, label=name, edgecolor="white", linewidth=1.5)
        ax.bar_label(bars, fmt=fmt.format, padding=2, fontsize=9, color=INK)
    ax.set_xticks(range(len(labels)), labels)
    ax.margins(y=0.12)


def legend(fig, ax):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=len(l), fontsize=10.5, labelcolor=INK2)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.get_layout_engine().set(w_pad=0.1, h_pad=0.08, wspace=0.06)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig1_single_straggler():
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), layout="constrained")
    cases = [(4, 5), (4, 20), (8, 5), (8, 20)]
    for ax, title, folders in (
        (axes[0], "1-port Slingshot (emulated)", {4: "slingshot4", 8: "slingshot8"}),
        (axes[1], "Default network", {4: "mp4-20261130T012740Z", 8: "mp8-20261130T012955Z"}),
    ):
        runs = [load(RES / folders[n] / f"b{MIB168}-d{d}-g{n - 1}.log") for n, d in cases]
        nccl, gen = ([median(r[a]) for r in runs] for a in ("nccl", "generated"))
        labels = [f"{n} GPUs\n{d} ms late\n{a / b:.2f}× speedup" for (n, d), a, b in zip(cases, nccl, gen)]
        grouped(ax, labels, [("ncclAllReduce", nccl, C_NCCL), ("StragglAR", gen, C_GEN)])
        style(ax, title, "168 MiB · finish time after the straggler arrives")
    axes[0].set_ylabel("ms (lower is better)")
    legend(fig, axes[0])
    save(fig, "fig1_single_straggler")


def fig2_compiler_ablation():
    ab = RES / "ablation"
    g = lambda f, alg="generated": median(load(ab / f"{f}.log")[alg])
    pooled = lambda *fs: median([v for f in fs for v in load(ab / f"{f}.log")["nccl"]])
    p1_4 = median(load(RES / f"mp4-20261130T012740Z/b{MIB168}-d5-g3.log")["generated"])
    panels = (
        ("4 GPUs, default network", "168 MiB, 5 ms late", p1_4, [
            ("Paper's handwritten code", g("p2p4-p1", "handwritten"), C_PAPER), ("Generated, P=1", p1_4, C_LIGHT),
            ("Fused P2P, P=1", g("p2p4-p1"), C_LIGHT), ("Fused P2P, P=4", g("p2p4-p4"), C_LIGHT),
            ("Wave, P=8", g("mp4-p8"), C_LIGHT), ("Wave, P=4", g("mp4-p4"), C_GEN),
            ("ncclAllReduce", pooled("mp4-p4", "mp4-p8", "p2p4-p1", "p2p4-p4"), C_NCCL)]),
        ("8 GPUs, default network", "168 MiB, 5 ms late", g("mp8-p1-topo0"), [
            ("Generated, P=1", g("mp8-p1-topo0"), C_LIGHT), ("P=1, topology-aware", g("mp8-p1-topo1"), C_LIGHT),
            ("Wave, P=4, topo-aware", g("mp8-p4-topo1"), C_LIGHT), ("Wave, P=8, topo-aware", g("mp8-p8-topo1"), C_GEN),
            ("ncclAllReduce", pooled("mp8-p1-topo0", "mp8-p1-topo1", "mp8-p4-topo1", "mp8-p8-topo1"), C_NCCL)]),
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    for ax, (title, note, base, rows) in zip(axes, panels):
        names, vals, colors = zip(*rows)
        bars = ax.barh(range(len(rows)), vals, 0.65, color=colors)
        ax.bar_label(bars, [f"{v:.2f}" + ("" if v == base or c not in (C_LIGHT, C_GEN) else f"  ({base / v:.2f}×)")
                            for v, c in zip(vals, colors)], padding=4, fontsize=9.5)
        ax.set_yticks(range(len(rows)), names)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals) * 1.25)
        ax.set_xlabel("Finish time after straggler arrives (ms, lower is better)")
        style(ax, title, note + " · × = speedup over generated P=1", grid="x")
    save(fig, "fig2_compiler_ablation")


def fig3_two_stragglers():
    cases = (("20_20", "Together"), ("15_20", "5 ms apart"), ("10_20", "10 ms apart"), ("0_20", "One late"))
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), layout="constrained")
    for ax, folder, title in ((axes[0], "k2-slingshot", "1-port Slingshot (emulated)"),
                              (axes[1], "k2-default", "Default network")):
        series = [(name, [median(load(RES / folder / f"k{k}-d{tag}.log")[alg]) for tag, _ in cases], color)
                  for k, alg, color, name in ((1, "nccl", C_NCCL, "ncclAllReduce"),
                                              (1, "generated", C_GEN, "StragglAR, one-straggler"),
                                              (2, "generated", C_K2, "StragglAR, two-straggler"))]
        grouped(ax, [l for _, l in cases], series)
        style(ax, title, "8 GPUs, 168 MiB · finish time after the last GPU arrives")
    axes[0].set_ylabel("ms (lower is better)")
    legend(fig, axes[0])
    save(fig, "fig3_two_stragglers")


def vit_steps():
    out = {}
    for line in (RES / "train-vit_b_16-slingshot/d30.log").read_text().splitlines():
        if line.startswith("STEP,"):
            c = line.split(",")
            out.setdefault(c[1], []).append(float(c[5]))
    return [median(out["nccl"]), median(out["stragglar"])]


def fig4_training():
    vals = vit_steps()
    fig, ax = plt.subplots(figsize=(5.6, 4.4), layout="constrained")
    bars = ax.bar(["Stock NCCL", "StragglAR"], vals, 0.5, color=[C_NCCL, C_GEN])
    ax.bar_label(bars, [f"{vals[0]:.1f} ms", f"{vals[1]:.1f} ms\n{vals[0] / vals[1] - 1:+.1%} throughput"],
                 padding=3, fontsize=10.5)
    ax.set_xlim(-0.6, 1.6)
    ax.margins(y=0.2)
    ax.set_ylabel("Median step time (ms, lower is better)")
    style(ax, "ViT-B/16 training with a 30 ms straggler", "8 GPUs · 330 MiB gradients · 1-port Slingshot (emulated)")
    save(fig, "fig4_training")


# Devraj et al., "Efficient AllReduce with Stragglers", arXiv:2505.23523.
# Sec. 4.1: 8.3% faster (4xA100 Perlmutter node) and >25% (8-GPU DGX), over baselines
# reimplemented on NCCL P2P. Table 1: complexity. Table 2: training speedups over Ring.
PAPER_SPEEDUP = {4: 1.083, 8: 1.25}
PAPER_TRAINING = (("Llama-3.2-3B", 4.75), ("Phi-3-mini-3.8B", 4.43), ("Qwen-2.5-3B", 2.39))


def fig5_paper_comparison():
    ours = lambda folder, n: (lambda r: median(r["nccl"]) / median(r["generated"]))(
        load(RES / folder / f"b{MIB168}-d20-g{n - 1}.log"))
    ring_over_stragglar = {n: (2 * (n - 1) / n) * (n - 1) / (n + lg - 2) for n, lg in ((4, 2), (8, 3))}
    ns = (4, 8)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5), layout="constrained", gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    grouped(ax, ["4 GPUs", "8 GPUs"], [
        ("Theory vs. Ring", [ring_over_stragglar[n] for n in ns], C_REF),
        ("Paper vs. P2P baselines", [PAPER_SPEEDUP[n] for n in ns], C_PAPER),
        ("Ours vs. ncclAllReduce, 1-port Slingshot (emulated)", [ours(f"slingshot{n}", n) for n in ns], C_GEN),
        ("Ours vs. ncclAllReduce, default network",
         [ours({4: "mp4-20261130T012740Z", 8: "mp8-20261130T012955Z"}[n], n) for n in ns], C_LIGHT)], "{:.2f}×")
    for t in ax.texts:  # the paper reports the 8-GPU result as a lower bound
        if t.get_text() == "1.25×":
            t.set_text(">1.25×")
    ax.axhline(1, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax.set_ylabel("Speedup over baseline (higher is better)")
    style(ax, "AllReduce speedup", "Straggler late enough to hide the ReduceScatter · ours: 168 MiB, 20 ms late")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=2, fontsize=9.5, labelcolor=INK2)

    nccl, strag = vit_steps()
    names = [f"{m}\n(paper)" for m, _ in PAPER_TRAINING] + ["ViT-B/16\n(ours)"]
    vals = [v for _, v in PAPER_TRAINING] + [(nccl / strag - 1) * 100]
    ax = axes[1]
    bars = ax.bar(names, vals, 0.6, color=[C_PAPER] * 3 + [C_GEN])
    ax.bar_label(bars, [f"{v:.2f}%" for v in vals], padding=3, fontsize=9.5)
    ax.margins(y=0.12)
    ax.tick_params(axis="x", labelsize=9)
    ax.set_ylabel("Training speedup (%)")
    style(ax, "End-to-end training speedup", "8 GPUs · paper: natural stragglers; ours: 30 ms injected")
    save(fig, "fig5_paper_comparison")


if __name__ == "__main__":
    fig1_single_straggler()
    fig2_compiler_ablation()
    fig3_two_stragglers()
    fig4_training()
    fig5_paper_comparison()
    print(f"Wrote 5 PNG+PDF poster figures to {OUT}")
