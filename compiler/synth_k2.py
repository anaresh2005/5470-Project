"""Schedule synthesizer for two stragglers. Writes IR version 2 (ir/k2/README.md).

Usage: python3 compiler/synth_k2.py <strategy> <n> [<output_file>] [--tries N]

Ranks 0..n-3 are on time, n-2 is the first straggler (s1), n-1 the second (s2).
The buffer has n-2 chunks, and after the ReduceScatter among the on-time GPUs
rank c holds chunk c summed over all of them. Each chunk then needs both
stragglers' data added once, and the finished chunk copied to everyone else.

Strategies (what the stragglers do; chunk c is always folded in on rank c):
  sequential   Rounds 0..n-3: s1 sends chunk c to rank c, which adds it.
               Rounds n-2..2n-5: s2 and rank c exchange chunk c and both add,
               so both now hold the finished chunk.
               This is the "fold in the first, then the second" plan.
  interleaved  Chunks are taken two at a time. For chunks a and b:
               even round: s1 sends a to rank a, s2 sends b to rank b;
               odd round:  s1 exchanges b with rank b, s2 exchanges a with rank a.
               Both stragglers are busy in every round, so two chunks finish
               every two rounds.

In every round, the GPUs that still have a free send or receive copy finished
chunks to GPUs that lack them ("write" ops). Which copies to make is chosen by
a maximum matching with random tie-breaks; we try --tries seeds and keep the
schedule with the fewest rounds (ties: best predicted finish time, see
compiler/timing_k2.py). The result is checked with compiler/simulate_k2.py.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

from simulate_k2 import simulate
from timing_k2 import run_timed

STRATEGIES = ("sequential", "interleaved")


def straggler_ops(n, strategy):
    """The ops that involve a straggler, as {round: [op, ...]}."""
    m, s1, s2 = n - 2, n - 2, n - 1
    rounds = {}

    # Chunk c lives on GPU c, so GPU c is where both stragglers' data is added.
    def send(r, straggler, c):
        rounds.setdefault(r, []).append({"src": straggler, "dst": c, "chunk": c, "op": "add"})

    def exchange(r, straggler, c):
        send(r, straggler, c)
        rounds[r].append({"src": c, "dst": straggler, "chunk": c, "op": "add"})

    if strategy == "sequential":
        for c in range(m):
            send(c, s1, c)
            exchange(m + c, s2, c)
    elif strategy == "interleaved":
        if n % 2:
            sys.exit("interleaved needs an even number of GPUs")
        for a in range(0, m, 2):
            b = a + 1
            send(a, s1, a)
            send(a, s2, b)
            exchange(a + 1, s1, b)
            exchange(a + 1, s2, a)
    else:
        sys.exit(f"unknown strategy {strategy!r} (choose from {', '.join(STRATEGIES)})")
    return rounds


def pick_copies(full, busy_src, busy_dst, rng):
    """Largest set of copies of finished chunks that fits in one round.

    full[g][c] says whether GPU g holds finished chunk c at the start of the
    round. Returns [(src, dst, chunk), ...] with every GPU sending at most once
    and receiving at most once.
    """
    n, m = len(full), len(full[0])

    def shuffled(items):
        return [x for _, x in sorted((rng.random(), x) for x in items)]

    senders = shuffled(g for g in range(n) if g not in busy_src and any(full[g]))
    receivers = shuffled(g for g in range(n) if g not in busy_dst and not all(full[g]))
    useful = {u: shuffled(v for v in receivers
                          if v != u and any(full[u][c] and not full[v][c] for c in range(m)))
              for u in senders}

    sender_of = {}

    def augment(u, seen):
        for v in useful[u]:
            if v in seen:
                continue
            seen.add(v)
            if v not in sender_of or augment(sender_of[v], seen):
                sender_of[v] = u
                return True
        return False

    for u in senders:
        augment(u, set())

    holders = [sum(full[g][c] for g in range(n)) for c in range(m)]
    copies = []
    for v, u in sorted(sender_of.items()):
        choices = [c for c in range(m) if full[u][c] and not full[v][c]]
        if rng.random() < 0.5:
            # the chunk the fewest GPUs have so far
            chunk = min(choices, key=lambda c: (holders[c], rng.random()))
        else:
            chunk = choices[int(rng.random() * len(choices))]
        copies.append((u, v, chunk))
    return copies


def build(n, strategy, seed):
    """One candidate schedule: the straggler ops plus copies chosen with this seed."""
    rng = random.Random(seed)
    m = n - 2
    everyone = frozenset(range(n))
    bufs = [[frozenset([g]) for _ in range(m)] for g in range(n)]
    for r in range(m):
        bufs[r][r] = frozenset(range(m))
    fixed = straggler_ops(n, strategy)

    rounds = []
    while any(chunk != everyone for buf in bufs for chunk in buf):
        if len(rounds) > 8 * n:
            return None
        ops = list(fixed.get(len(rounds), []))
        full = [[chunk == everyone for chunk in buf] for buf in bufs]
        copies = pick_copies(full, {op["src"] for op in ops}, {op["dst"] for op in ops}, rng)
        ops += [{"src": u, "dst": v, "chunk": c, "op": "write"} for u, v, c in sorted(copies)]
        before = [list(buf) for buf in bufs]
        for op in ops:
            sent = before[op["src"]][op["chunk"]]
            if op["op"] == "add":
                bufs[op["dst"]][op["chunk"]] = before[op["dst"]][op["chunk"]] | sent
            else:
                bufs[op["dst"]][op["chunk"]] = sent
        rounds.append(ops)
    return rounds


def synthesize(n, strategy, tries=2000):
    if n < 4:
        sys.exit("need at least 4 GPUs (2 on time, 2 late)")
    m = n - 2
    late = 1000.0 * n  # far longer than any schedule, in rounds
    best = None
    for seed in range(tries):
        rounds = build(n, strategy, seed)
        if rounds is None:
            continue
        ir = {"rounds": rounds}
        # predicted finish, in rounds after the last arrival
        together = max(run_timed(ir, [0.0] * m + [late, late], 1.0)) - late
        apart = max(run_timed(ir, [0.0] * m + [late, 2 * late], 1.0)) - 2 * late
        key = (len(rounds), together, apart, sum(len(ops) for ops in rounds), seed)
        if best is None or key < best[0]:
            best = (key, rounds)
    if best is None:
        sys.exit(f"no schedule found for n={n} in {tries} tries")

    (_, _, _, _, seed), rounds = best
    ir = {
        "version": 2,
        "n": n,
        "stragglers": [n - 2, n - 1],
        "chunks": m,
        "strategy": strategy,
        "source": f"compiler/synth_k2.py {strategy} {n} --tries {tries} (seed {seed})",
        "rounds": rounds,
    }
    error = simulate(ir)
    if error:
        sys.exit(f"internal error: synthesized schedule fails the simulator: {error}")
    return ir


def to_text(ir):
    text = json.dumps(ir, indent=2)
    # put each op on one line, like compiler/parser.py, and the stragglers too
    text = re.sub(r'\{\s+([^{}]*?)\s+\}', lambda m: '{' + ' '.join(m.group(1).split()) + '}', text)
    return re.sub(r'\[\s+(\d+),\s+(\d+)\s+\]', r'[\1, \2]', text) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Synthesize a two-straggler schedule as IR JSON.")
    ap.add_argument("strategy", choices=STRATEGIES)
    ap.add_argument("n", type=int, help="number of GPUs; the last two ranks are the stragglers")
    ap.add_argument("output_file", nargs="?", help="where to write the IR (default: print it)")
    ap.add_argument("--tries", type=int, default=2000, help="random seeds to try (default 2000)")
    args = ap.parse_args()

    ir = synthesize(args.n, args.strategy, args.tries)
    if args.output_file:
        Path(args.output_file).write_text(to_text(ir))
        transfers = sum(len(ops) for ops in ir["rounds"])
        print(f"Wrote {args.output_file}: n={args.n}, {args.strategy}, {len(ir['rounds'])} rounds, {transfers} transfers")
    else:
        print(to_text(ir), end="")


if __name__ == "__main__":
    main()
