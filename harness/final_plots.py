"""Generate the 4 final CS 5470 poster figures (PNG + PDF) from committed Perlmutter results.

Points are medians; whiskers are the min-max over the timed iterations.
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
MIB42, MIB168 = 44040192, 176160768

# Blue/orange/aqua are validated colorblind-safe.
C_NCCL, C_GEN, C_K2, C_REF = "#2a78d6", "#eb6834", "#1baf7a", "#a3a19a"
C_N4, C_N8 = "#6250d6", C_GEN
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


def spread(vals, center):
    return [[max(0, center - min(vals))], [max(0, max(vals) - center)]]


def style(ax, title, subtitle, grid="y"):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=28)
    ax.annotate(subtitle, (0, 1), xycoords="axes fraction", xytext=(0, 13),
                textcoords="offset points", fontsize=10, color=INK2, va="bottom")
    ax.grid(axis=grid)


def point_line(ax, xs, samples, color, label, centers=None, dashed=False):
    centers = centers or [median(v) for v in samples]
    lo, hi = zip(*[(e[0][0], e[1][0]) for e in map(spread, samples, centers)])
    ax.errorbar(xs, centers, yerr=[lo, hi], color=color, lw=2, marker="o", ms=7, mec="white" if not dashed else color,
                mfc="white" if dashed else color, mew=1.2, ls=(0, (4, 2)) if dashed else "-",
                elinewidth=1.1, capsize=2.5, label=label)
    return centers


def legend(fig, ax, ncols, note="Median of 10 runs; whiskers show min–max"):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=ncols, fontsize=10, labelcolor=INK2,
               title=note, title_fontproperties={"size": 9})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.get_layout_engine().set(w_pad=0.1, h_pad=0.08, wspace=0.06)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig1_speedup_vs_delay():
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), sharey=True, layout="constrained")
    panels = ((axes[0], "1-port Slingshot (emulated)", "P2P and shared memory off", "slingshot4", "slingshot8", (0, 5, 20)),
              (axes[1], "Default network", "4 GPUs: NVLink; 8 GPUs: NVLink + Slingshot", "mp4-20261130T012740Z",
               "mp8-20261130T012955Z", (0, 1, 5, 20)))
    for ax, title, note, d4, d8, delays in panels:
        for n, folder, color in ((4, d4, C_N4), (8, d8, C_N8)):
            for size, mib in ((MIB168, 168), (MIB42, 42)):
                paired, ratio = [], []
                for d in delays:
                    r = load(RES / folder / f"b{size}-d{d}-g{n - 1}.log")
                    paired.append([a / b for a, b in zip(r["nccl"], r["generated"])])
                    ratio.append(median(r["nccl"]) / median(r["generated"]))
                dx = (0.25 if n == 8 else -0.25) + (0.12 if size == MIB42 else 0)
                point_line(ax, [d + dx for d in delays], paired, color, f"{n} GPUs, {mib} MiB", ratio, size == MIB42)
            if d4 == "slingshot4":
                # Ring 2(n-1)/n buffer-times over StragglAR's scheduled rounds/(n-1).
                theory = (2 * (n - 1) / n) / ((n + {4: 0, 8: 1}[n]) / (n - 1))
                ax.plot([21.2, 22.4], [theory] * 2, color=color, lw=2.5, solid_capstyle="butt")
                ax.text(22.7, theory, f"theory\n{theory:.3f}×", va="center", fontsize=9, color=INK2)
        ax.axhline(1, color=INK2, lw=1.1, zorder=1)
        ax.annotate("NCCL parity", (19, 1), xytext=(0, -4), textcoords="offset points", ha="right", va="top",
                    fontsize=9, color=INK2)
        ax.set_xlim(-1.2, 25.5 if d4 == "slingshot4" else 22)
        ax.set_xticks(delays)
        ax.set_xlabel("Straggler delay (ms)")
        style(ax, title, note)
    axes[0].set_ylim(0, None)
    axes[0].set_ylabel("Post-delay speedup over ncclAllReduce\n(higher is better)")
    legend(fig, axes[0], 4, "Ratio of medians over 10 runs; whiskers show min–max of paired runs")
    save(fig, "fig1_speedup_vs_delay")


def fig2_compiler_ablation():
    ab = RES / "ablation"
    g = lambda f, alg="generated": load(ab / f"{f}.log")[alg]
    pooled = lambda *fs: [v for f in fs for v in g(f, "nccl")]
    p1_4 = load(RES / f"mp4-20261130T012740Z/b{MIB168}-d5-g3.log")["generated"]
    panels = (
        ("4 GPUs, default network", "168 MiB, 5 ms delay", pooled("mp4-p4", "mp4-p8", "p2p4-p1", "p2p4-p4"), p1_4, [
            ("Handwritten (authors)", g("p2p4-p1", "handwritten"), C_REF), ("Generated, P=1", p1_4, C_GEN),
            ("Fused P2P, P=1", g("p2p4-p1"), C_GEN), ("Fused P2P, P=4", g("p2p4-p4"), C_GEN),
            ("Wave, P=4", g("mp4-p4"), C_GEN), ("Wave, P=8", g("mp4-p8"), C_GEN)]),
        ("8 GPUs, default network", "168 MiB, 5 ms delay",
         pooled("mp8-p1-topo0", "mp8-p1-topo1", "mp8-p4-topo1", "mp8-p8-topo1"), g("mp8-p1-topo0"), [
             ("Generated, P=1", g("mp8-p1-topo0"), C_GEN), ("P=1, topology-aware", g("mp8-p1-topo1"), C_GEN),
             ("Wave, P=4,\ntopology-aware", g("mp8-p4-topo1"), C_GEN),
             ("Wave, P=8,\ntopology-aware", g("mp8-p8-topo1"), C_GEN)]),
        ("8 GPUs, 1-port Slingshot", "168 MiB, 20 ms delay", pooled("slingshot8-p1", "slingshot8-p8"), g("slingshot8-p1"), [
            ("Generated, P=1", g("slingshot8-p1"), C_GEN), ("Wave, P=8", g("slingshot8-p8"), C_GEN)]),
    )
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 8.8), layout="constrained",
                             gridspec_kw={"height_ratios": [6, 4.2, 2.4]})
    for ax, (title, note, nccl, base, rows) in zip(axes, panels):
        for y, (_, vals, color) in enumerate(rows):
            m = median(vals)
            ax.errorbar(m, y, xerr=spread(vals, m), color=color, marker="o", ms=9, mec="white", mew=1.2,
                        elinewidth=1.6, capsize=3)
            ax.text(1.02, y, f"{m:.2f} ms" + ("" if vals == base else f"  ({median(base) / m:.2f}×)"),
                    transform=ax.get_yaxis_transform(), va="center", fontsize=10)
        ref = median(nccl)
        ax.axvline(ref, color=C_NCCL, lw=2)
        ax.annotate(f"NCCL {ref:.2f} ms", (ref, 0), xycoords=("data", "axes fraction"), xytext=(-5 if ref > 10 else 5, 4),
                    textcoords="offset points", fontsize=9, color=INK2, ha="right" if ref > 10 else "left")
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.tick_params(axis="y", labelcolor=INK)
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.set_xlim(0, None)
        style(ax, title, note + " · × = speedup over generated P=1", grid="x")
    axes[-1].set_xlabel("Post-delay finish time (ms), lower is better\nMedian of 10 runs; whiskers show min–max")
    save(fig, "fig2_compiler_ablation")


def fig3_two_stragglers():
    gaps = ((0, "20_20"), (5, "15_20"), (10, "10_20"), (20, "0_20"))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), layout="constrained")
    for ax, folder, title in ((axes[0], "k2-slingshot", "1-port Slingshot (emulated)"),
                              (axes[1], "k2-default", "Default network (NVLink + Slingshot)")):
        for k, alg, color, label in ((1, "nccl", C_NCCL, "ncclAllReduce"),
                                     (1, "generated", C_GEN, "One-straggler schedule (k=1)"),
                                     (2, "generated", C_K2, "Two-straggler interleaved (k=2)")):
            runs = [load(RES / folder / f"k{k}-d{tag}.log")[alg] for _, tag in gaps]
            point_line(ax, [x for x, _ in gaps], runs, color, label)
            swap = load(RES / folder / f"k{k}-d20_15.log")[alg]
            m = median(swap)
            ax.errorbar(26, m, yerr=spread(swap, m), color=color, marker="D", ms=7, mec="white", mew=1.2,
                        elinewidth=1.1, capsize=2.5)
        ax.axvline(23, color=AXIS, lw=1)
        ax.set_xlim(-1.5, 28.5)
        ax.set_ylim(0, None)
        ax.set_xticks([0, 5, 10, 20, 26], ["0", "5", "10", "20", "5, wrong\nlabel"])
        ax.set_xlabel("Gap between the two late arrivals (ms)")
        style(ax, title, "8 GPUs, 168 MiB, last arrival at 20 ms")
    axes[0].set_ylabel("Finish time after last arrival (ms)\n(lower is better)")
    legend(fig, axes[0], 3)
    save(fig, "fig3_two_stragglers")


def fig4_training():
    def steps(path):
        out = {}
        for line in path.read_text().splitlines():
            if line.startswith("STEP,"):
                c = line.split(",")
                out.setdefault(c[1], []).append(float(c[5]))
        return out

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.7), layout="constrained")
    # The ResNet run predates the benchmark's dedicated-CUDA-stream change (d18c1f8).
    for ax, folder, delay, title, note in (
        (axes[0], "train-vit_b_16-slingshot", 30, "ViT-B/16", "330 MiB gradients"),
        (axes[1], "resnet50-slingshot", 20, "ResNet-50", "97 MiB gradients · earlier benchmark version"),
    ):
        d0, d1 = steps(RES / folder / "d0.log"), steps(RES / folder / f"d{delay}.log")
        meds = {}
        for alg, color, label in (("nccl", C_NCCL, "Stock NCCL"), ("stragglar", C_GEN, "Compiled StragglAR")):
            meds[alg] = point_line(ax, [0, 1], [d0[alg], d1[alg]], color, label)
        for x, ha, off in ((0, "right", -10), (1, "left", 10)):
            for alg in meds:
                ax.annotate(f"{meds[alg][x]:.1f}", (x, meds[alg][x]), xytext=(off, 0),
                            textcoords="offset points", ha=ha, va="center", fontsize=10)
        gain = meds["nccl"][1] / meds["stragglar"][1] - 1
        ax.annotate(f"StragglAR throughput with straggler: {gain:+.1%}".replace("-", "−"), (0.03, 0.95),
                    xycoords="axes fraction", va="top", fontsize=10.5, fontweight="bold")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + (hi - lo) * 0.2)
        ax.set_xlim(-0.3, 1.3)
        ax.set_xticks([0, 1], ["No straggler", f"Rank 7 late by {delay} ms"])
        style(ax, title, "8 GPUs · " + note)
    axes[0].set_ylabel("Median step time (ms, lower is better)\naxis does not start at zero")
    legend(fig, axes[0], 2, "1-port Slingshot (emulated) · Median of 15 steps; whiskers show min–max")
    save(fig, "fig4_training")


if __name__ == "__main__":
    fig1_speedup_vs_delay()
    fig2_compiler_ablation()
    fig3_two_stragglers()
    fig4_training()
    print(f"Wrote 4 PNG+PDF poster figures to {OUT}")
