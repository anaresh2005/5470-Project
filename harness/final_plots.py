"""Generate the 5 final CS 5470 poster plots (PNG + PDF) from committed Perlmutter results."""
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/final-plots"

C_NCCL = "#2B5B84"
C_GEN = "#087F8C"
C_OPT = "#1B998B"
C_HAND = "#D97706"
C_K2 = "#7C3AED"
C_THEORY = "#6B7280"

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


def load_csv(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def parse_log(path):
    by_alg = {}
    delay = 0.0
    for line in Path(path).read_text().splitlines():
        if line.startswith("RESULT,"):
            c = line.split(",")
            by_alg.setdefault(c[1], []).append(float(c[7]))
            delay = float(c[4])
    return {k: median(v) - delay for k, v in by_alg.items()}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot1_default_scaling():
    rows = load_csv(ROOT / "results/mp4-20261130T012740Z/summary/summary.csv") + \
           load_csv(ROOT / "results/mp8-20261130T012955Z/summary/summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    sizes = [86016, 11010048, 44040192, 176160768]
    labels = ["84 KiB", "10.5 MiB", "42 MiB", "168 MiB"]
    x = np.arange(len(sizes))
    w = 0.36
    for ax, ranks, slow, title in (
        (axes[0], 4, 3, "4 GPUs (1 Node, NVLink) — 5 ms delay"),
        (axes[1], 8, 7, "8 GPUs (2 Nodes, NVLink + Slingshot) — 5 ms delay"),
    ):
        lookup = {(int(r["bytes"]), r["algorithm"]): float(r["post_delay_ms"])
                  for r in rows if int(r["ranks"]) == ranks and float(r["delay_ms"]) == 5.0
                  and int(r["physical_straggler"]) == slow}
        y_nccl = [lookup[(b, "nccl")] for b in sizes]
        y_gen = [lookup[(b, "generated")] for b in sizes]
        b1 = ax.bar(x - w / 2, y_nccl, w, color=C_NCCL, label="ncclAllReduce")
        b2 = ax.bar(x + w / 2, y_gen, w, color=C_GEN, label="Generated StragglAR (P=1)")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x, labels)
        ax.set_ylabel("Post-delay finish time (ms, lower is better)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    save(fig, "plot1_default_scaling")


def plot2_compiler_ablation():
    mp4 = load_csv(ROOT / "results/mp4-20261130T012740Z/summary/summary.csv")
    mp4_base = next(float(r["post_delay_ms"]) for r in mp4
                    if int(r["bytes"]) == 176160768 and float(r["delay_ms"]) == 5.0
                    and int(r["physical_straggler"]) == 3 and r["algorithm"] == "generated")
    p2p1 = parse_log(ROOT / "results/ablation/p2p4-p1.log")
    p2p4 = parse_log(ROOT / "results/ablation/p2p4-p4.log")
    mp4_p4 = parse_log(ROOT / "results/ablation/mp4-p4.log")
    mp4_p8 = parse_log(ROOT / "results/ablation/mp4-p8.log")

    m8_t0 = parse_log(ROOT / "results/ablation/mp8-p1-topo0.log")
    m8_t1 = parse_log(ROOT / "results/ablation/mp8-p1-topo1.log")
    m8_p4 = parse_log(ROOT / "results/ablation/mp8-p4-topo1.log")
    m8_p8 = parse_log(ROOT / "results/ablation/mp8-p8-topo1.log")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)

    items4 = [
        ("Handwritten\n(authors)", p2p1["handwritten"], C_HAND),
        ("Gen NCCL\n(P=1)", mp4_base, C_GEN),
        ("Fused P2P\n(P=1)", p2p1["generated"], "#5C80BC"),
        ("Fused P2P\n(P=4)", p2p4["generated"], "#5C80BC"),
        ("Wave NCCL\n(P=8)", mp4_p8["generated"], C_OPT),
        ("Wave NCCL\n(P=4)", mp4_p4["generated"], "#0D9488"),
        ("ncclAllReduce\n(ref)", mp4_p4["nccl"], C_NCCL),
    ]
    items8 = [
        ("Gen NCCL\n(P=1, topo=0)", m8_t0["generated"], C_GEN),
        ("Gen NCCL\n(P=1, topo=1)", m8_t1["generated"], "#38A3A5"),
        ("Wave NCCL\n(P=4, topo=1)", m8_p4["generated"], C_OPT),
        ("Wave NCCL\n(P=8, topo=1)", m8_p8["generated"], "#0D9488"),
        ("ncclAllReduce\n(ref)", m8_p8["nccl"], C_NCCL),
    ]

    for ax, items, base_val, title in (
        (axes[0], items4, p2p1["handwritten"], "4 GPUs (1 Node) — 168 MiB, 5 ms delay"),
        (axes[1], items8, m8_t0["generated"], "8 GPUs (2 Nodes) — 168 MiB, 5 ms delay"),
    ):
        ys = np.arange(len(items))
        vals = [v for _, v, _ in items]
        bars = ax.barh(ys, vals, color=[c for _, _, c in items], height=0.62)
        ax.set_yticks(ys, [lbl for lbl, _, _ in items])
        ax.invert_yaxis()
        ax.set_xlabel("Post-delay finish time (ms, lower is better)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
        ax.set_xlim(0, max(vals) * 1.28)
        for bar, (lbl, v, _) in zip(bars, items):
            extra = "" if "ncclAllReduce" in lbl or v == base_val else f" ({base_val / v:.2f}×)"
            ax.text(v + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2,
                    f"{v:.2f} ms{extra}", va="center", fontsize=8.8)
    save(fig, "plot2_compiler_ablation")


def plot3_slingshot_scaling():
    s4 = load_csv(ROOT / "results/slingshot4/summary/summary.csv")
    s8 = load_csv(ROOT / "results/slingshot8/summary/summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), constrained_layout=True)

    # Left: post-delay ms at 42 MiB and 168 MiB (20 ms delay) for 4 & 8 GPUs
    cases = [("4 GPUs\n42 MiB", s4, 44040192), ("4 GPUs\n168 MiB", s4, 176160768),
             ("8 GPUs\n42 MiB", s8, 44040192), ("8 GPUs\n168 MiB", s8, 176160768)]
    x = np.arange(len(cases))
    w = 0.36
    y_nccl, y_gen = [], []
    for _, rows, b in cases:
        y_nccl.append(next(float(r["post_delay_ms"]) for r in rows if int(r["bytes"]) == b and float(r["delay_ms"]) == 20.0 and r["algorithm"] == "nccl"))
        y_gen.append(next(float(r["post_delay_ms"]) for r in rows if int(r["bytes"]) == b and float(r["delay_ms"]) == 20.0 and r["algorithm"] == "generated"))
    b1 = axes[0].bar(x - w / 2, y_nccl, w, color=C_NCCL, label="ncclAllReduce")
    b2 = axes[0].bar(x + w / 2, y_gen, w, color=C_OPT, label="Generated StragglAR (P=1)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_xticks(x, [c[0] for c in cases])
    axes[0].set_ylabel("Post-delay finish time (ms, lower is better)")
    axes[0].set_title("1-Port Slingshot (P2P+SHM off) — 20 ms delay")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()

    # Right: Measured vs theoretical post-delay speedup at 168 MiB
    n_labels = ["4 GPUs\n(emulated 4 nodes)", "8 GPUs\n(emulated 8 nodes)"]
    measured = [y_nccl[1] / y_gen[1], y_nccl[3] / y_gen[3]]
    theory = [(2 * 3 / 4) / (4 / 3), (2 * 7 / 8) / (9 / 7)]  # 1.125x, 1.361x
    x2 = np.arange(2)
    m_bars = axes[1].bar(x2 - w / 2, measured, w, color=C_OPT, label="Measured (168 MiB)")
    t_bars = axes[1].bar(x2 + w / 2, theory, w, color=C_THEORY, alpha=0.75, label="StragglAR Theory")
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1, label="NCCL parity (1.0×)")
    for bars in (m_bars, t_bars):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}×", ha="center", va="bottom", fontsize=9)
    axes[1].set_xticks(x2, n_labels)
    axes[1].set_ylim(0, 1.58)
    axes[1].set_ylabel("Post-delay speedup vs. ncclAllReduce")
    axes[1].set_title("Measured vs. Theoretical Speedup (1-Port Slingshot)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(loc="upper left")
    save(fig, "plot3_slingshot_scaling")


def plot4_two_stragglers():
    pairs = [("20_20", "(20,20)\ntogether"), ("15_20", "(15,20)\n5 ms gap"),
             ("10_20", "(10,20)\n10 ms gap"), ("0_20", "(0,20)\n1 late"), ("20_15", "(20,15)\nwrong label")]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), constrained_layout=True)
    x = np.arange(len(pairs))
    w = 0.26
    for ax, folder, title in (
        (axes[0], ROOT / "results/k2-default", "8 GPUs Default (NVLink + Slingshot) — 168 MiB"),
        (axes[1], ROOT / "results/k2-slingshot", "8 GPUs 1-Port Slingshot (P2P+SHM off) — 168 MiB"),
    ):
        y_nccl, y_k1, y_k2 = [], [], []
        for tag, _ in pairs:
            r1 = parse_log(folder / f"k1-d{tag}.log")
            r2 = parse_log(folder / f"k2-d{tag}.log")
            y_nccl.append(r1["nccl"])
            y_k1.append(r1["generated"])
            y_k2.append(r2["generated"])
        b1 = ax.bar(x - w, y_nccl, w, color=C_NCCL, label="ncclAllReduce")
        b2 = ax.bar(x, y_k1, w, color=C_HAND, label="1-Straggler (k=1)")
        b3 = ax.bar(x + w, y_k2, w, color=C_K2, label="2-Straggler interleaved (k=2)")
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8)
        ax.set_xticks(x, [lbl for _, lbl in pairs])
        ax.set_ylabel("Post-delay finish time (ms, lower is better)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.8)
    save(fig, "plot4_two_stragglers")


def plot5_straggler_remap():
    rows = load_csv(ROOT / "results/mp8-20261130T012955Z/summary/summary.csv")
    sizes = [86016, 11010048, 44040192, 176160768]
    labels = ["84 KiB", "10.5 MiB", "42 MiB", "168 MiB"]
    lookup = {(int(r["bytes"]), int(r["physical_straggler"])): float(r["post_delay_ms"])
              for r in rows if float(r["delay_ms"]) == 20.0 and r["algorithm"] == "generated"}
    x = np.arange(len(sizes))
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.4, 3.8), constrained_layout=True)
    y_g0 = [lookup[(b, 0)] for b in sizes]
    y_g7 = [lookup[(b, 7)] for b in sizes]
    b1 = ax.bar(x - w / 2, y_g0, w, color=C_GEN, label="Slow rank 0 (Node 0, remapped)")
    b2 = ax.bar(x + w / 2, y_g7, w, color=C_HAND, label="Slow rank 7 (Node 1, default)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Post-delay finish time (ms)")
    ax.set_title("8-GPU Straggler Remap Overhead (Node 0 vs. Node 1, 20 ms delay)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    save(fig, "plot5_straggler_remap")


def plot6_vit_training():
    def load_train(path):
        steps, times, losses = {"nccl": [], "stragglar": []}, {"nccl": [], "stragglar": []}, {"nccl": [], "stragglar": []}
        for line in Path(path).read_text().splitlines():
            if line.startswith("STEP,"):
                c = line.split(",")
                alg = c[1]
                steps[alg].append(int(c[2]) + 1)
                times[alg].append(float(c[5]))
                losses[alg].append(float(c[6]))
        return steps, times, losses

    _, t0, _ = load_train(ROOT / "results/train-vit_b_16-slingshot/d0.log")
    s30, t30, l30 = load_train(ROOT / "results/train-vit_b_16-slingshot/d30.log")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), constrained_layout=True)

    # Left: median step time at 0 ms vs 30 ms delay
    x = np.arange(2)
    w = 0.34
    y_nccl = [median(t0["nccl"]), median(t30["nccl"])]
    y_strag = [median(t0["stragglar"]), median(t30["stragglar"])]
    b1 = axes[0].bar(x - w / 2, y_nccl, w, color=C_NCCL, label="Stock NCCL")
    b2 = axes[0].bar(x + w / 2, y_strag, w, color=C_OPT, label="Compiled StragglAR")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f} ms", ha="center", va="bottom", fontsize=9)
    axes[0].set_xticks(x, ["0 ms delay\n(no straggler)", "30 ms delay\n(rank 7 late)"])
    axes[0].set_ylim(0, 325)
    axes[0].set_ylabel("Median step time (ms, lower is better)")
    axes[0].set_title("8-GPU ViT-B/16 Step Time (330 MiB grads, 1-Port Slingshot)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(loc="upper left")
    axes[0].annotate("−9.4 ms/step (+3.4% img/s)\n−60% straggler penalty",
                     xy=(1 + w / 2, y_strag[1]), xytext=(0.45, 295),
                     fontsize=8.5, fontweight="bold", color="#0F766E",
                     arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.2))

    # Right: training loss curve at 30 ms delay
    max_diff = max(abs(a - b) for a, b in zip(l30["nccl"], l30["stragglar"]))
    axes[1].plot(s30["nccl"], l30["nccl"], color=C_NCCL, lw=2.4, label="Stock NCCL")
    axes[1].plot(s30["stragglar"], l30["stragglar"], color=C_OPT, lw=1.8, linestyle="--",
                 marker="o", markersize=4.5, label="Compiled StragglAR")
    axes[1].set_xlabel("Training step")
    axes[1].set_ylabel("Cross-entropy loss")
    axes[1].set_title(f"ViT-B/16 Loss Convergence (max diff = {max_diff:.2e})")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    save(fig, "plot6_vit_training")


if __name__ == "__main__":
    plot1_default_scaling()
    plot2_compiler_ablation()
    plot3_slingshot_scaling()
    plot4_two_stragglers()
    plot5_straggler_remap()
    plot6_vit_training()
    print(f"Wrote 6 PNG+PDF poster plots to {OUT}")
