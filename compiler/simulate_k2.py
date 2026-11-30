"""Two-straggler path for the IR simulator.

Runs an IR file on pretend GPUs, the same way simulate.py does: each chunk is
tracked as the set of GPUs whose data has been summed into it, so a correct
AllReduce ends with every chunk on every GPU equal to {0, ..., n-1}.

What is different from simulate.py:
  - It reads "stragglers": [first, second] (IR version 2, see ir/k2/README.md)
    as well as the single "straggler": n-1 of version 1, so the existing
    ir/n*.json files can be checked here too.
  - The ReduceScatter before round 0 only runs among the on-time GPUs. With two
    stragglers that leaves n-2 chunks, and rank r starts with chunk r summed
    over ranks 0..n-3.
  - One extra check: a GPU may not send a chunk in the same round that a
    "write" overwrites it. The sets would still come out right, but the real
    ncclSend would read the buffer while ncclRecv is writing into it.
  - --trace prints what every GPU holds after each round.

Usage: python3 compiler/simulate_k2.py [--trace] <ir_file> [<ir_file> ...]
"""
import json
import sys
from pathlib import Path


def stragglers_of(ir):
    """The late GPUs, in the order they are expected to arrive."""
    if "stragglers" in ir:
        return list(ir["stragglers"])
    return [ir["straggler"]]


def check_header(ir):
    n = ir["n"]
    stragglers = stragglers_of(ir)
    k = len(stragglers)
    if k not in (1, 2):
        return f"header: expected 1 or 2 stragglers, got {k}"
    if n - k < 2:
        return f"header: n={n} leaves fewer than 2 on-time GPUs"
    if sorted(stragglers) != list(range(n - k, n)):
        return f"header: stragglers {stragglers} must be the last {k} ranks of {n}"
    if ir.get("chunks", n - k) != n - k:
        return f"header: chunks must be n - {k} = {n - k}, got {ir['chunks']}"
    return None


def start_state(ir):
    """Buffers after the ReduceScatter among the on-time GPUs.

    Rank r (on time) holds chunk r summed over every on-time GPU. Every other
    chunk, and every chunk on a straggler, holds only that GPU's own data.
    """
    n = ir["n"]
    num_chunks = n - len(stragglers_of(ir))
    on_time = set(range(num_chunks))
    bufs = [[{gpu} for _ in range(num_chunks)] for gpu in range(n)]
    for r in range(num_chunks):
        bufs[r][r] = set(on_time)
    return bufs


def simulate(ir, on_round=None):
    """Return None if the IR is a correct AllReduce, else a message saying why not.

    on_round(i, ops, bufs) is called with the start state (i = -1, ops = [])
    and then after every round.
    """
    error = check_header(ir)
    if error:
        return error

    n = ir["n"]
    num_chunks = n - len(stragglers_of(ir))
    everyone = set(range(n))
    bufs = start_state(ir)
    if on_round:
        on_round(-1, [], bufs)

    for i, ops in enumerate(ir["rounds"]):
        srcs = [op["src"] for op in ops]
        dsts = [op["dst"] for op in ops]
        for rank in set(srcs):
            if srcs.count(rank) > 1:
                return f"round {i}: GPU {rank} sends more than once"
        for rank in set(dsts):
            if dsts.count(rank) > 1:
                return f"round {i}: GPU {rank} receives more than once"

        # every op in a round reads the values from the start of the round
        before = [[set(chunk) for chunk in buf] for buf in bufs]
        sent_chunk = {}
        written_chunk = {}
        for op in ops:
            src, dst, chunk = op["src"], op["dst"], op["chunk"]
            if not (0 <= src < n and 0 <= dst < n and 0 <= chunk < num_chunks) or src == dst:
                return f"round {i}: invalid op {op}"
            sent = before[src][chunk]
            sent_chunk[src] = chunk
            if op["op"] == "add":
                overlap = sent & before[dst][chunk]
                if overlap:
                    return f"round {i}: GPU {src} -> GPU {dst} chunk {chunk} adds GPUs {sorted(overlap)} twice"
                bufs[dst][chunk] = before[dst][chunk] | sent
            elif op["op"] == "write":
                if sent != everyone:
                    return f"round {i}: GPU {src} -> GPU {dst} writes chunk {chunk} before it is fully summed"
                bufs[dst][chunk] = set(sent)
                written_chunk[dst] = chunk
            else:
                return f"round {i}: unknown op type {op['op']!r}"

        for rank, chunk in written_chunk.items():
            if sent_chunk.get(rank) == chunk:
                return f"round {i}: GPU {rank} sends chunk {chunk} while a write overwrites it"

        if on_round:
            on_round(i, ops, bufs)

    for rank, buf in enumerate(bufs):
        for chunk, summed in enumerate(buf):
            if summed != everyone:
                return f"end: GPU {rank} chunk {chunk} is missing GPUs {sorted(everyone - summed)}"
    return None


def describe(summed, gpu, ir):
    """Short label for one chunk: ALL, '.', O (on-time sum), O+6, 6+7, ..."""
    n = ir["n"]
    stragglers = stragglers_of(ir)
    on_time = set(range(n)) - set(stragglers)
    if summed == set(range(n)):
        return "ALL"
    if summed == {gpu}:
        return "."
    late = [str(s) for s in sorted(summed - on_time)]
    rest = summed & on_time
    if rest == on_time:
        return "+".join(["O"] + late)
    if not rest:
        return "+".join(late)
    return "{" + ",".join(str(g) for g in sorted(summed)) + "}"


def print_round(ir, i, ops, bufs):
    if i < 0:
        print("  start: after ReduceScatter among the on-time GPUs")
        print("         (. = own data only, O = sum of the on-time GPUs, ALL = full sum)")
    else:
        parts = []
        skip = set()
        for a, op in enumerate(ops):
            if a in skip:
                continue
            # show an add in both directions on one chunk as a single exchange
            partner = None
            for b in range(a + 1, len(ops)):
                other = ops[b]
                if (b not in skip and op["op"] == other["op"] == "add" and op["chunk"] == other["chunk"]
                        and (op["src"], op["dst"]) == (other["dst"], other["src"])):
                    partner = b
                    break
            if partner is None:
                parts.append(f"{op['src']} -> {op['dst']} c{op['chunk']} {op['op']}")
            else:
                skip.add(partner)
                parts.append(f"{op['src']} <-> {op['dst']} c{op['chunk']} add")
        print(f"  round {i}: " + "; ".join(parts))
    width = max(len(describe(c, g, ir)) for g, buf in enumerate(bufs) for c in buf)
    for gpu, buf in enumerate(bufs):
        cells = "  ".join(describe(c, gpu, ir).ljust(width) for c in buf)
        late = "  (straggler)" if gpu in stragglers_of(ir) else ""
        print(f"    GPU {gpu}: {cells}{late}".rstrip())


def main(argv):
    trace = "--trace" in argv
    files = [a for a in argv if a != "--trace"]
    if not files:
        print("Usage: python simulate_k2.py [--trace] <ir_file> [<ir_file> ...]")
        return 1

    failed = False
    for source_file in files:
        file_path = Path.cwd() / source_file
        if not file_path.exists():
            print(f"Error: File '{source_file}' does not exist.")
            return 1

        ir = json.loads(file_path.read_text())
        if trace:
            print(f"{source_file}:")
        error = simulate(ir, (lambda i, ops, bufs: print_round(ir, i, ops, bufs)) if trace else None)
        if error:
            failed = True
            print(f"FAIL {source_file}: {error}")
        else:
            transfers = sum(len(ops) for ops in ir["rounds"])
            print(f"PASS {source_file}: n={ir['n']}, stragglers={stragglers_of(ir)}, "
                  f"{len(ir['rounds'])} rounds, {transfers} transfers, all GPUs hold the full sum")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
