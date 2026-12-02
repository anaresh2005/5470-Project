"""Host checks for the two-straggler path (compiler/*_k2.py and ir/k2/). No CUDA or NCCL.

Run with the other host tests:
    python3 -m unittest discover -s harness -p 'test_*.py' -v
"""
import copy
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "compiler"))

from simulate_k2 import simulate, stragglers_of  # noqa: E402
from synth_k2 import synthesize  # noqa: E402
from timing_k2 import Model, finish_times, load_irs, run_timed  # noqa: E402
from test_contract import pattern  # noqa: E402
from test_mp_codegen import parse_mp_cu  # noqa: E402

ONE = [ROOT / f"ir/n{n}.json" for n in (4, 8, 16)]
TWO = sorted((ROOT / "ir/k2").glob("n*_*.json"))
ROUNDS = {  # (n, strategy) -> rounds in the committed schedule
    (4, "sequential"): 5, (4, "interleaved"): 3,
    (8, "sequential"): 14, (8, "interleaved"): 9,
    (16, "sequential"): 32, (16, "interleaved"): 19,
}


def load(path):
    return json.loads(Path(path).read_text())


def run_script(*args):
    """Run one of the compiler scripts from the repo root."""
    return subprocess.run([sys.executable] + list(args), cwd=str(ROOT), stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, universal_newlines=True)


def run_numbers(ir, rng):
    """Run the IR on real numbers instead of sets. True if every GPU ends with the sum."""
    n = ir["n"]
    m = n - len(stragglers_of(ir))
    data = [[rng.getrandbits(60) for _ in range(m)] for _ in range(n)]
    bufs = [row[:] for row in data]
    for r in range(m):  # ReduceScatter among the on-time GPUs
        bufs[r][r] = sum(data[g][r] for g in range(m))
    for ops in ir["rounds"]:
        before = [b[:] for b in bufs]
        for op in ops:
            value = before[op["src"]][op["chunk"]]
            if op["op"] == "add":
                value += before[op["dst"]][op["chunk"]]
            bufs[op["dst"]][op["chunk"]] = value
    expected = [sum(data[g][c] for g in range(n)) for c in range(m)]
    return all(b == expected for b in bufs)


def mutate(ir, rng):
    """One random edit: drop, copy, retarget or retype an op, or swap two rounds."""
    ir = copy.deepcopy(ir)
    rounds = ir["rounds"]
    n, m = ir["n"], ir["n"] - len(stragglers_of(ir))
    r = rng.choice([i for i, ops in enumerate(rounds) if ops])
    op = rng.choice(rounds[r])
    kind = rng.randrange(6)
    if kind == 0:
        rounds[r].remove(op)
    elif kind == 1:
        rounds[rng.randrange(len(rounds))].append(dict(op))
    elif kind == 2:
        op["op"] = "write" if op["op"] == "add" else "add"
    elif kind == 3:
        op["chunk"] = rng.randrange(m)
    elif kind == 4:
        op[rng.choice(["src", "dst"])] = rng.randrange(n)
    else:
        other = rng.randrange(len(rounds))
        rounds[r], rounds[other] = rounds[other], rounds[r]
    return ir


class SimulatorTests(unittest.TestCase):
    def test_single_straggler_irs_agree_with_simulate_py(self):
        for path in ONE:
            with self.subTest(ir=path.name):
                self.assertIsNone(simulate(load(path)))
                old = run_script("compiler/simulate.py", str(path.relative_to(ROOT)))
                self.assertEqual(old.returncode, 0, old.stdout)

    def test_two_straggler_irs_pass(self):
        self.assertEqual(len(TWO), len(ROUNDS))
        for path in TWO:
            ir = load(path)
            n = ir["n"]
            with self.subTest(ir=path.name):
                self.assertIsNone(simulate(ir))
                self.assertEqual(ir["stragglers"], [n - 2, n - 1])
                self.assertEqual(len(ir["rounds"]), ROUNDS[(n, ir["strategy"])])
                # (n-2)(n+1) is the fewest transfers any two-straggler schedule can use
                self.assertEqual(sum(len(ops) for ops in ir["rounds"]), (n - 2) * (n + 1))

    def test_numbers_match_the_sum(self):
        rng = random.Random(5470)
        for path in ONE + TWO:
            with self.subTest(ir=path.name):
                self.assertTrue(run_numbers(load(path), rng))

    def test_rejections(self):
        good = load(ROOT / "ir/k2/n4_interleaved.json")
        # rounds: [2->0 c0 add, 3->1 c1 add], [2<->1 c1, 3<->0 c0], [four writes]

        def edited(edit):
            ir = copy.deepcopy(good)
            edit(ir)
            return simulate(ir)

        def overwrite_while_sending(ir):
            # last round becomes: 1 -> 2 c1 write, 2 -> 3 c1 write, 3 -> 1 c0 write
            ir["rounds"][2][:2] = [{"src": 1, "dst": 2, "chunk": 1, "op": "write"}]

        cases = {
            "adds GPUs [2] twice": lambda ir: ir["rounds"].insert(1, [dict(ir["rounds"][0][0])]),
            "GPU 2 sends more than once":
                lambda ir: ir["rounds"][0].append({"src": 2, "dst": 3, "chunk": 1, "op": "add"}),
            "GPU 0 receives more than once":
                lambda ir: ir["rounds"][0].append({"src": 1, "dst": 0, "chunk": 1, "op": "add"}),
            "end: GPU 0 chunk 1 is missing GPUs [1, 2, 3]": lambda ir: ir["rounds"][2].pop(1),
            "writes chunk 0 before it is fully summed": lambda ir: ir["rounds"][0][0].update(src=0, dst=2, op="write"),
            "GPU 2 sends chunk 1 while a write overwrites it": overwrite_while_sending,
            "unknown op type 'copy'": lambda ir: ir["rounds"][0][0].update(op="copy"),
            "invalid op": lambda ir: ir["rounds"][0][0].update(chunk=2),
            "must be the last 2 ranks": lambda ir: ir.update(stragglers=[0, 3]),
            "expected 1 or 2 stragglers": lambda ir: ir.update(stragglers=[1, 2, 3]),
            "chunks must be n - 2 = 2": lambda ir: ir.update(chunks=3),
        }
        self.assertIsNone(simulate(good))
        for message, edit in cases.items():
            with self.subTest(message=message):
                error = edited(edit)
                self.assertIsNotNone(error)
                self.assertIn(message, error)

    def test_whatever_the_simulator_accepts_is_numerically_right(self):
        rng = random.Random(1)
        accepted = rejected = 0
        for path in ONE[:2] + [p for p in TWO if "n16" not in p.name]:
            good = load(path)
            for _ in range(400):
                ir = good
                for _ in range(rng.choice([1, 1, 2])):
                    ir = mutate(ir, rng)
                if simulate(ir) is None:
                    accepted += 1
                    self.assertTrue(run_numbers(ir, rng), f"{path.name}: accepted a wrong schedule")
                else:
                    rejected += 1
        self.assertGreater(rejected, 1000)
        self.assertGreater(accepted, 0)


class SynthesizerTests(unittest.TestCase):
    def test_regenerates_the_committed_schedules(self):
        for path in TWO:
            ir = load(path)
            if ir["n"] > 8:
                continue  # n=16 takes ~8 s per schedule; it is checked by the tests above
            with self.subTest(ir=path.name):
                self.assertEqual(synthesize(ir["n"], ir["strategy"]), ir)


class TimingModelTests(unittest.TestCase):
    """The numbers quoted in TWO_STRAGGLERS.md, in buffer-times after the last arrival."""

    def predict(self, n, gap):
        model = Model("buffer-times", lambda nbytes: nbytes)
        times = finish_times(n, 1.0, 10.0, 10.0 + gap, model, load_irs(n))
        return {name: t - (10.0 + gap) for name, t in times.items()}

    def test_everyone_on_time(self):
        for path in ONE + TWO:
            ir = load(path)
            finish = max(run_timed(ir, [0.0] * ir["n"], 1.0))
            with self.subTest(ir=path.name):
                if ir.get("strategy") == "sequential":
                    # GPUs do not wait for a global round: the second fold-in starts
                    # on a GPU as soon as the first one is done with it
                    self.assertLess(finish, len(ir["rounds"]))
                else:
                    self.assertEqual(finish, len(ir["rounds"]))

    def test_both_late_together(self):
        t = self.predict(8, 0.0)
        self.assertAlmostEqual(t["allreduce"], 14 / 8)
        self.assertAlmostEqual(t["one-late"], 6 / 7 + 9 / 7)   # ReduceScatter no longer hidden
        self.assertAlmostEqual(t["one-early"], 6 / 7 + 9 / 7)
        self.assertAlmostEqual(t["sequential"], 12 / 6)
        self.assertAlmostEqual(t["interleaved"], 9 / 6)
        t = self.predict(4, 0.0)
        self.assertAlmostEqual(t["one-late"], 2 / 3 + 4 / 3)
        self.assertAlmostEqual(t["interleaved"], 3 / 2)
        self.assertAlmostEqual(t["allreduce"], 6 / 4)

    def test_far_apart(self):
        t = self.predict(8, 3.0)
        self.assertAlmostEqual(t["one-late"], 9 / 7)            # back to the one-straggler case
        self.assertAlmostEqual(t["one-early"], 6 / 7 + 9 / 7)   # wrong GPU picked: nothing hidden
        self.assertAlmostEqual(t["sequential"], 8 / 6)
        self.assertAlmostEqual(t["interleaved"], 9 / 6)

    def test_interleaved_does_not_care_about_gap_or_order(self):
        for n in (4, 8, 16):
            ir = load_irs(n)["interleaved"]
            for first, second in ((50.0, 50.0), (50.0, 51.0), (51.0, 50.0), (50.0, 53.0), (53.0, 50.0),
                                  (50.0, 99.0), (99.0, 50.0)):
                with self.subTest(n=n, first=first, second=second):
                    finish = max(run_timed(ir, [0.0] * (n - 2) + [first, second], 1.0))
                    self.assertEqual(finish - max(first, second), len(ir["rounds"]))

    def test_sequential_needs_the_right_order(self):
        ir = load_irs(8)["sequential"]
        right = max(run_timed(ir, [0.0] * 6 + [50.0, 99.0], 1.0)) - 99.0
        wrong = max(run_timed(ir, [0.0] * 6 + [99.0, 50.0], 1.0)) - 99.0
        self.assertEqual((right, wrong), (8.0, 12.0))

    def test_crossover(self):
        # interleaved wins until the gap hides enough of the ReduceScatter among n-1
        before, after = self.predict(8, 0.60), self.predict(8, 0.70)
        self.assertLess(before["interleaved"], before["one-late"])
        self.assertGreater(after["interleaved"], after["one-late"])


class CodegenTests(unittest.TestCase):
    """The existing code generator already accepts the two-straggler IR."""

    def execute(self, cu_path, n, chunk, slow1, slow2, seed=5470):
        m = n - 2
        l2p = [p for p in range(n) if p not in (slow1, slow2)] + [slow1, slow2]
        bufs = [[pattern(p, i, seed) for i in range(m * chunk)] for p in range(n)]
        expected = [sum(bufs[p][i] for p in range(n)) for i in range(m * chunk)]
        fast = [bufs[l2p[l]][:] for l in range(m)]
        for l in range(m):  # ReduceScatter among the on-time ranks, chunk l to logical rank l
            bufs[l2p[l]][l * chunk:(l + 1) * chunk] = [
                sum(fast[j][i] for j in range(m)) for i in range(l * chunk, (l + 1) * chunk)]
        # same replay of the generated ncclSend/ncclRecv/reduce_add as test_mp_codegen.execute_mp
        for ops in parse_mp_cu(cu_path):
            sent = {(l2p[l], l2p[dst]): bufs[l2p[l]][c * chunk:(c + 1) * chunk]
                    for l, (sends, _, _) in ops.items() for c, _, dst in sends}
            temp, writes, matched = {}, {}, set()
            for l, (_, recvs, _) in ops.items():
                for c, _, src in recvs:
                    key = (l2p[src], l2p[l])
                    self.assertIn(key, sent)
                    matched.add(key)
                    if c is None:
                        temp[l2p[l]] = sent[key]
                    else:
                        writes[(l2p[l], c)] = sent[key]
            self.assertEqual(matched, set(sent))
            for (p, c), data in writes.items():
                bufs[p][c * chunk:(c + 1) * chunk] = data
            for l, (_, _, adds) in ops.items():
                for c, _ in adds:
                    bufs[l2p[l]][c * chunk:(c + 1) * chunk] = [
                        a + b for a, b in zip(bufs[l2p[l]][c * chunk:(c + 1) * chunk], temp[l2p[l]])]
        return bufs, expected

    def test_generated_code_for_every_pair_of_late_gpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            for path in TWO:
                n = load(path)["n"]
                if n > 8:
                    continue
                cu = Path(tmp) / (path.stem + "_mp.cu")
                made = run_script("compiler/codegen.py", "--mp", str(path.relative_to(ROOT)), str(cu))
                self.assertEqual(made.returncode, 0, made.stderr)
                for slow1 in range(n):
                    for slow2 in range(n):
                        if slow1 == slow2:
                            continue
                        with self.subTest(ir=path.name, slow1=slow1, slow2=slow2):
                            bufs, expected = self.execute(cu, n, 3, slow1, slow2)
                            self.assertTrue(all(b == expected for b in bufs))


if __name__ == "__main__":
    unittest.main()
