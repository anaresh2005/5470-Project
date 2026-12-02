"""Timing model for two late GPUs. CPU only: these are predictions, not measurements.

For two GPUs arriving at d1 <= d2 (everyone else at 0) it predicts when the
AllReduce finishes under each strategy:

  allreduce    wait for everyone, then one AllReduce over all n GPUs
               (a ring by default, ncclAllReduce as measured with --calibrate)
  one-late     today's single-straggler path (ir/n<n>.json), later GPU is the straggler
  one-early    same, but the earlier GPU was picked as the straggler
  sequential   ir/k2/n<n>_sequential.json: fold in the first straggler, then the second
  interleaved  ir/k2/n<n>_interleaved.json: fold in both at the same time

Cost model (the alpha-beta model of stragglar/stragglar/simulation.py, alpha = 0):
  - one transfer of b bytes takes beta * b
  - ring ReduceScatter among p GPUs: p-1 steps of S/p bytes each
  - ring AllReduce among p GPUs: 2(p-1) steps of S/p bytes each
  - a collective cannot start before its last member has arrived
  - a generated schedule runs the way the harness runs it: every GPU has all of
    its rounds queued on its stream and works through them in order. A transfer
    starts once both ends have reached that round, and a GPU is done with a
    round when all of its transfers in that round are done.

Usage:
  python3 compiler/timing_k2.py --n 8
      Sweep the gap d2 - d1. Times are in "buffer-times": the time to push one
      whole buffer over one link, counted from the last arrival.
  python3 compiler/timing_k2.py --n 8 --calibrate results/mp8-*/summary/summary.csv \\
      --bytes 176160768 --delays 5,5 2,5
      Take the costs from one of our Perlmutter sweeps and predict milliseconds.
  Add --csv FILE or --plot FILE to save the sweep.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = ["allreduce", "one-late", "one-early", "sequential", "interleaved"]


def run_timed(ir, arrival, transfer_time):
    """When each GPU finishes, if GPU g can start its first round at arrival[g]."""
    ready = list(arrival)
    for ops in ir["rounds"]:
        done = {}
        for op in ops:
            end = max(ready[op["src"]], ready[op["dst"]]) + transfer_time
            done[op["src"]] = max(done.get(op["src"], 0.0), end)
            done[op["dst"]] = max(done.get(op["dst"], 0.0), end)
        for gpu, end in done.items():
            ready[gpu] = end
    return ready


class Model:
    """Costs in one time unit: buffer-times by default, ms when calibrated."""

    def __init__(self, unit, transfer, allreduce=None, reducescatter=None):
        self.unit = unit
        self.transfer = transfer  # time for one send/recv pair of this many bytes
        self._allreduce, self._reducescatter = allreduce, reducescatter

    def reducescatter(self, p, size):
        if self._reducescatter:
            return self._reducescatter(p, size)
        return (p - 1) * self.transfer(size / p)

    def allreduce(self, p, size):
        if self._allreduce:
            return self._allreduce(p, size)
        return 2 * (p - 1) * self.transfer(size / p)


def load_irs(n):
    paths = {
        "one": ROOT / f"ir/n{n}.json",
        "sequential": ROOT / f"ir/k2/n{n}_sequential.json",
        "interleaved": ROOT / f"ir/k2/n{n}_interleaved.json",
    }
    missing = [str(p.relative_to(ROOT)) for p in paths.values() if not p.exists()]
    if missing:
        sys.exit(f"missing IR files: {', '.join(missing)} (make them with compiler/synth_k2.py)")
    return {name: json.loads(p.read_text()) for name, p in paths.items()}


def finish_times(n, size, d1, d2, model, irs):
    """Finish time of every strategy for late GPUs arriving at d1 <= d2."""
    out = {"allreduce": d2 + model.allreduce(n, size)}

    # Single-straggler path. The ReduceScatter runs among the n-1 GPUs that are
    # not the designated straggler, so it has to wait for the other late GPU.
    for name, straggler_at, other_late_at in (("one-late", d2, d1), ("one-early", d1, d2)):
        scatter_done = other_late_at + model.reducescatter(n - 1, size)
        arrival = [scatter_done] * (n - 1) + [straggler_at]
        out[name] = max(run_timed(irs["one"], arrival, model.transfer(size / (n - 1))))

    # Two-straggler path. The ReduceScatter only needs the n-2 on-time GPUs.
    scatter_done = model.reducescatter(n - 2, size)
    for name in ("sequential", "interleaved"):
        arrival = [scatter_done] * (n - 2) + [d1, d2]
        out[name] = max(run_timed(irs[name], arrival, model.transfer(size / (n - 2))))
    return out


def interpolate(points):
    """Straight lines through the measured points; the end lines continue past the ends."""
    points = sorted(points)

    def at(x):
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            if x <= x1 or (x1, y1) == points[-1]:
                return max(0.0, y0 + (y1 - y0) * (x - x0) / (x1 - x0))

    return at


def calibrate(summary_csv, n, one_ir):
    """Take the costs from one sweep (the summary.csv written by harness/report.py).

    At the largest delay the ReduceScatter is hidden, so the time after the
    delay is the schedule alone (generated) or the AllReduce alone (nccl). At
    delay 0 nothing is hidden, so generated = ReduceScatter + schedule.
    """
    with open(summary_csv, newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if int(r["ranks"]) == n]
    if not rows:
        sys.exit(f"{summary_csv} has no rows for {n} ranks")
    top = max(float(r["delay_ms"]) for r in rows)

    def by_size(algorithm, delay, column):
        sizes = {}
        for r in rows:
            if r["algorithm"] == algorithm and float(r["delay_ms"]) == delay:
                sizes.setdefault(int(r["bytes"]), []).append(float(r[column]))
        return {size: sum(v) / len(v) for size, v in sizes.items()}

    schedule = by_size("generated", top, "post_delay_ms")
    back_to_back = by_size("generated", 0.0, "median_ms")
    nccl = by_size("nccl", top, "post_delay_ms")
    if top == 0.0 or len(schedule) < 2 or set(schedule) != set(back_to_back) or set(schedule) != set(nccl):
        sys.exit(f"{summary_csv} needs nccl and generated rows at delay 0 and at one larger delay, for 2+ sizes")

    rounds = len(one_ir["rounds"])
    scatter = {size: back_to_back[size] - schedule[size] for size in schedule}
    transfer = interpolate((size / (n - 1), ms / rounds) for size, ms in schedule.items())
    nccl_at = interpolate(nccl.items())
    scatter_at = interpolate(scatter.items())

    def ring_share(p):
        return (p - 1) / p  # fraction of the buffer each GPU sends in a ring ReduceScatter

    model = Model(
        "ms", transfer,
        allreduce=lambda p, size: nccl_at(size) * ring_share(p) / ring_share(n),
        reducescatter=lambda p, size: scatter_at(size) * ring_share(p) / ring_share(n - 1),
    )
    print(f"Costs taken from {summary_csv} ({n} GPUs, delays {top:g} ms and 0 ms):")
    print(f"  bytes/GPU    one round of the {rounds}-round schedule   ncclAllReduce   ReduceScatter among {n - 1}")
    for size in sorted(schedule):
        print(f"  {size:<11d}  {schedule[size] / rounds:>10.3f} ms"
              f"{'':>20s}{nccl[size]:>10.3f} ms   {scatter[size]:>10.3f} ms")
    return model


def print_schedules(n, irs):
    print(f"Schedules for {n} GPUs:")
    print("  name            chunks  rounds  transfers  rounds x chunk")
    for name, key, chunks in (("one straggler", "one", n - 1), ("sequential", "sequential", n - 2),
                              ("interleaved", "interleaved", n - 2)):
        rounds = len(irs[key]["rounds"])
        transfers = sum(len(ops) for ops in irs[key]["rounds"])
        print(f"  {name:<14s}  {chunks:>6d}  {rounds:>6d}  {transfers:>9d}  {rounds / chunks:>7.3f} buffers")
    print(f"  {'ring AllReduce':<14s}  {n:>6d}  {2 * (n - 1):>6d}  {'':>9s}  {2 * (n - 1) / n:>7.3f} buffers")


def print_table(header, rows):
    print("  " + "".join(f"{h:>13s}" for h in header))
    for row in rows:
        print("  " + "".join(f"{v:>13.3f}" for v in row))


def plot(path, n, sweep, model, calibrated, size):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    looks = {
        "allreduce": ("ncclAllReduce (measured cost)" if calibrated else "ring AllReduce", "0.45", "--"),
        "one-late": ("1-straggler schedule, later GPU as straggler", "tab:blue", "-"),
        "one-early": ("1-straggler schedule, earlier GPU as straggler", "tab:blue", ":"),
        "sequential": ("2-straggler: fold in one, then the other", "tab:orange", "-"),
        "interleaved": ("2-straggler: fold in both at once (ours)", "tab:red", "-"),
    }
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for col, name in enumerate(STRATEGIES, start=1):
        label, color, dash = looks[name]
        ax.plot([r[0] for r in sweep], [r[col] for r in sweep], color=color, linestyle=dash,
                linewidth=2.8 if name == "interleaved" else 1.8, label=label)
    ax.set_xlabel(f"gap between the two late GPUs ({model.unit})")
    ax.set_ylabel(f"finish after the last arrival ({model.unit})")
    what = f"{size / 2**20:g} MiB per GPU, costs from our sweep" if calibrated else "alpha-beta model"
    ax.set_title(f"{n} GPUs, two late: predicted finish ({what})", fontsize=10)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"Wrote {path}")


def main():
    ap = argparse.ArgumentParser(description="Predict AllReduce finish times with two late GPUs.")
    ap.add_argument("--n", type=int, default=8, help="number of GPUs (needs ir/n<n>.json and ir/k2/n<n>_*.json)")
    ap.add_argument("--calibrate", metavar="SUMMARY_CSV", help="take costs from a results/mp*/summary/summary.csv sweep")
    ap.add_argument("--bytes", type=int, default=176160768, help="buffer bytes per GPU (with --calibrate)")
    ap.add_argument("--delays", nargs="+", metavar="D1,D2", help="arrival times to predict, e.g. 5,5 2,5")
    ap.add_argument("--d1", type=float, help="arrival of the first late GPU in the gap sweep")
    ap.add_argument("--csv", help="write the gap sweep to this file")
    ap.add_argument("--plot", help="draw the gap sweep to this file (needs matplotlib)")
    args = ap.parse_args()

    n = args.n
    irs = load_irs(n)
    print_schedules(n, irs)
    print()
    if args.calibrate:
        model, size = calibrate(args.calibrate, n, irs["one"]), float(args.bytes)
        where = f", {args.bytes} bytes per GPU"
        print()
    else:
        model, size, where = Model("buffer-times", lambda nbytes: nbytes), 1.0, ""

    if args.delays:
        print(f"Predicted finish in {model.unit}{where}:")
        rows = []
        for pair in args.delays:
            d1, d2 = sorted(float(x) for x in pair.split(","))
            times = finish_times(n, size, d1, d2, model, irs)
            rows.append([d1, d2] + [times[s] for s in STRATEGIES])
        print_table(["d1", "d2"] + STRATEGIES, rows)
        print()

    # Gap sweep: the first late GPU arrives after the on-time ReduceScatter is
    # done (the usual StragglAR assumption), the second one `gap` later.
    scatter = model.reducescatter(n - 1, size)
    d1 = args.d1 if args.d1 is not None else 2 * (scatter + model.allreduce(n, size))
    steps = 24
    sweep = []
    for i in range(steps + 1):
        gap = 1.2 * scatter * i / steps
        times = finish_times(n, size, d1, d1 + gap, model, irs)
        sweep.append([gap] + [times[s] - (d1 + gap) for s in STRATEGIES])
    print(f"Time from the last arrival to the finish, in {model.unit}{where}")
    print(f"(first late GPU at {d1:.3f}, second one `gap` later):")
    print_table(["gap"] + STRATEGIES, sweep)

    if args.csv:
        with open(args.csv, "w", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["n", "unit", "bytes", "d1", "gap"] + STRATEGIES)
            for row in sweep:
                writer.writerow([n, model.unit, args.bytes if args.calibrate else "", f"{d1:.6f}"]
                                + [f"{v:.6f}" for v in row])
        print(f"\nWrote {args.csv}")
    if args.plot:
        plot(args.plot, n, sweep, model, bool(args.calibrate), size)


if __name__ == "__main__":
    main()
