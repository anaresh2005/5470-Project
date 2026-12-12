"""Host checks for generated multi-process CUDA code (n=4 and n=8), straggler remap, and wave-pipelining."""
from collections import defaultdict
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_contract import pattern

ROOT = Path(__file__).resolve().parents[1]
OP_RE = re.compile(
    r"// (?:round|super-step) (\d+)|case (\d+):"
    r"|ncclSend\(d_buffer \+ (\d+) \* chunkSize(?: \+ off\[(\d+)\])?,.*, logicalToPhys\[(\d+)\]"
    r"|ncclRecv\((d_tempbuf(?: \+ off\[(\d+)\])?|d_buffer \+ (\d+) \* chunkSize(?: \+ off\[(\d+)\])?),.*, logicalToPhys\[(\d+)\]"
    r"|reduce_add_mp<<<.*>>>\(d_buffer \+ (\d+) \* chunkSize(?: \+ off\[(\d+)\])?"
)


def parse_mp_cu(path):
    rounds, cur_r, cur_rank = [], None, None
    for m in OP_RE.finditer(Path(path).read_text()):
        if m.group(1):
            cur_r, cur_rank = {}, None
            rounds.append(cur_r)
        elif m.group(2):
            cur_rank = int(m.group(2))
            cur_r[cur_rank] = ([], [], [])
        elif m.group(3):
            s = int(m.group(4)) if m.group(4) is not None else 0
            cur_r[cur_rank][0].append((int(m.group(3)), s, int(m.group(5))))
        elif m.group(6):
            if m.group(6).startswith("d_tempbuf"):
                s = int(m.group(7)) if m.group(7) is not None else 0
                cur_r[cur_rank][1].append((None, s, int(m.group(10))))
            else:
                s = int(m.group(9)) if m.group(9) is not None else 0
                cur_r[cur_rank][1].append((int(m.group(8)), s, int(m.group(10))))
        elif m.group(11):
            s = int(m.group(12)) if m.group(12) is not None else 0
            cur_r[cur_rank][2].append((int(m.group(11)), s))
    return rounds


def slice_bounds(chunk, p):
    base, rem = divmod(chunk, p)
    offs, lens = [], []
    for s in range(p):
        offs.append(s * base + (s if s < rem else rem))
        lens.append(base + (1 if s < rem else 0))
    return offs, lens


def execute_mp(cu_path, n, chunk, slow_phys, p=1, seed=5470):
    l2p = list(range(n))
    l2p[slow_phys], l2p[n - 1] = l2p[n - 1], l2p[slow_phys]
    offs, lens = slice_bounds(chunk, p)
    bufs = [[pattern(rank, i, seed) for i in range((n - 1) * chunk)] for rank in range(n)]
    expected = [sum(bufs[rank][i] for rank in range(n)) for i in range((n - 1) * chunk)]
    fast = [bufs[l2p[l]][:] for l in range(n - 1)]
    for l in range(n - 1):
        bufs[l2p[l]][l * chunk : (l + 1) * chunk] = [
            sum(fast[j][i] for j in range(n - 1)) for i in range(l * chunk, (l + 1) * chunk)
        ]
    for ops in parse_mp_cu(cu_path):
        # FIFO queues per (phys_src, phys_dst) match NCCL's in-group ordering.
        queues = defaultdict(list)
        for l, (sends, _, _) in ops.items():
            for c, s, dst in sends:
                if lens[s]:
                    start = c * chunk + offs[s]
                    queues[(l2p[l], l2p[dst])].append(bufs[l2p[l]][start : start + lens[s]])
        temp, writes = {}, {}
        for l, (_, recvs, _) in ops.items():
            for c, s, src in recvs:
                if not lens[s]:
                    continue
                key = (l2p[src], l2p[l])
                assert queues[key], f"unmatched recv {key}"
                data = queues[key].pop(0)
                assert len(data) == lens[s]
                if c is None:
                    assert (l2p[l], s) not in temp
                    temp[(l2p[l], s)] = data
                else:
                    writes[(l2p[l], c, s)] = data
        assert all(not q for q in queues.values()), "unmatched sends"
        for (rank, c, s), data in writes.items():
            start = c * chunk + offs[s]
            bufs[rank][start : start + lens[s]] = data
        for l, (_, _, adds) in ops.items():
            for c, s in adds:
                if not lens[s]:
                    continue
                start = c * chunk + offs[s]
                bufs[l2p[l]][start : start + lens[s]] = [
                    a + b for a, b in zip(bufs[l2p[l]][start : start + lens[s]], temp[(l2p[l], s)])
                ]
    return bufs, expected


class MultiProcessCodegenTests(unittest.TestCase):
    def test_n4_and_n8_all_stragglers(self):
        for n, cu in ((4, ROOT / "gen/gen_n4_mp.cu"), (8, ROOT / "gen/gen_n8_mp.cu")):
            for slow in range(n):
                with self.subTest(n=n, slow=slow):
                    bufs, expected = execute_mp(cu, n, 5, slow)
                    self.assertTrue(all(b == expected for b in bufs))

    def test_wave_pipelining_n4_and_n8(self):
        with tempfile.TemporaryDirectory() as tmp:
            for n in (4, 8):
                for p in (4, 8):
                    cu = Path(tmp) / f"gen_n{n}_mp_p{p}.cu"
                    subprocess.run(
                        [sys.executable, str(ROOT / "compiler/codegen.py"), "--mp", "--pipeline", str(p),
                         str(ROOT / f"ir/n{n}.json"), str(cu)],
                        check=True, stdout=subprocess.DEVNULL,
                    )
                    for slow in (0, n - 1):
                        for chunk in (5, 13, 16):
                            with self.subTest(n=n, p=p, slow=slow, chunk=chunk):
                                bufs, expected = execute_mp(cu, n, chunk, slow, p=p)
                                self.assertTrue(all(b == expected for b in bufs))

    def test_fused_p2p_n4(self):
        p2p_re = re.compile(
            r"(p2p_exchange_add|reduce_add_mp|p2p_copy)<<<.*>>>\(d_buffers\[(\d+)\] \+ (\d+) \* chunkSize \+ off\[(\d+)\], "
            r"d_buffers\[(\d+)\] \+ (\d+) \* chunkSize \+ off\[(\d+)\]"
        )
        with tempfile.TemporaryDirectory() as tmp:
            for p in (1, 4):
                cu = Path(tmp) / f"gen_n4_p2p_p{p}.cu"
                subprocess.run(
                    [sys.executable, str(ROOT / "compiler/codegen.py"), "--p2p", "--pipeline", str(p),
                     str(ROOT / "ir/n4.json"), str(cu)],
                    check=True, stdout=subprocess.DEVNULL,
                )
                chunk = 13
                offs, lens = slice_bounds(chunk, p)
                bufs = [[pattern(r, i, 5470) for i in range(3 * chunk)] for r in range(4)]
                expected = [sum(bufs[r][i] for r in range(4)) for i in range(3 * chunk)]
                fast = [b[:] for b in bufs[:3]]
                for r in range(3):
                    bufs[r][r * chunk : (r + 1) * chunk] = [
                        sum(fast[j][i] for j in range(3)) for i in range(r * chunk, (r + 1) * chunk)
                    ]
                for m in p2p_re.finditer(cu.read_text()):
                    kind, a, ca, sa, b, cb, sb = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6)), int(m.group(7))
                    self.assertEqual((ca, sa), (cb, sb))
                    st, ln = ca * chunk + offs[sa], lens[sa]
                    if kind == "p2p_exchange_add":
                        s_vals = [x + y for x, y in zip(bufs[a][st : st + ln], bufs[b][st : st + ln])]
                        bufs[a][st : st + ln], bufs[b][st : st + ln] = s_vals[:], s_vals[:]
                    elif kind == "reduce_add_mp":
                        bufs[a][st : st + ln] = [x + y for x, y in zip(bufs[a][st : st + ln], bufs[b][st : st + ln])]
                    else:
                        bufs[a][st : st + ln] = bufs[b][st : st + ln][:]
                self.assertTrue(all(b == expected for b in bufs))


if __name__ == "__main__":
    unittest.main()
