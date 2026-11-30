"""Host checks for generated multi-process CUDA code (n=4 and n=8) and straggler remap."""
import re
import unittest
from pathlib import Path

from test_contract import pattern

ROOT = Path(__file__).resolve().parents[1]
OP_RE = re.compile(
    r"// round (\d+)|case (\d+):"
    r"|ncclSend\(d_buffer \+ (\d+) \* chunkSize,.*, logicalToPhys\[(\d+)\]"
    r"|ncclRecv\((d_tempbuf|d_buffer \+ (\d+) \* chunkSize),.*, logicalToPhys\[(\d+)\]"
    r"|reduce_add_mp<<<.*>>>\(d_buffer \+ (\d+) \* chunkSize"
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
            cur_r[cur_rank][0].append((int(m.group(3)), int(m.group(4))))
        elif m.group(5):
            chunk = None if m.group(5) == "d_tempbuf" else int(m.group(6))
            cur_r[cur_rank][1].append((chunk, int(m.group(7))))
        elif m.group(8):
            cur_r[cur_rank][2].append(int(m.group(8)))
    return rounds


def execute_mp(cu_path, n, chunk, slow_phys, seed=5470):
    l2p = list(range(n))
    l2p[slow_phys], l2p[n - 1] = l2p[n - 1], l2p[slow_phys]
    bufs = [[pattern(p, i, seed) for i in range((n - 1) * chunk)] for p in range(n)]
    expected = [sum(bufs[p][i] for p in range(n)) for i in range((n - 1) * chunk)]
    fast = [bufs[l2p[l]][:] for l in range(n - 1)]
    for l in range(n - 1):
        bufs[l2p[l]][l * chunk : (l + 1) * chunk] = [
            sum(fast[j][i] for j in range(n - 1)) for i in range(l * chunk, (l + 1) * chunk)
        ]
    for ops in parse_mp_cu(cu_path):
        sent = {(l2p[l], l2p[dst]): bufs[l2p[l]][c * chunk : (c + 1) * chunk]
                for l, (sends, _, _) in ops.items() for c, dst in sends}
        temp, writes, matched = {}, {}, set()
        for l, (_, recvs, _) in ops.items():
            for c, src in recvs:
                key = (l2p[src], l2p[l])
                assert key in sent
                matched.add(key)
                if c is None: temp[l2p[l]] = sent[key]
                else: writes[(l2p[l], c)] = sent[key]
        assert matched == set(sent)
        for (p, c), data in writes.items():
            bufs[p][c * chunk : (c + 1) * chunk] = data
        for l, (_, _, adds) in ops.items():
            for c in adds:
                bufs[l2p[l]][c * chunk : (c + 1) * chunk] = [
                    a + b for a, b in zip(bufs[l2p[l]][c * chunk : (c + 1) * chunk], temp[l2p[l]])
                ]
    return bufs, expected


class MultiProcessCodegenTests(unittest.TestCase):
    def test_n4_and_n8_all_stragglers(self):
        for n, cu in ((4, ROOT / "gen/gen_n4_mp.cu"), (8, ROOT / "gen/gen_n8_mp.cu")):
            for slow in range(n):
                with self.subTest(n=n, slow=slow):
                    bufs, expected = execute_mp(cu, n, 5, slow)
                    self.assertTrue(all(b == expected for b in bufs))


if __name__ == "__main__":
    unittest.main()
