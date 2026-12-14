# Two late GPUs

By Tyler Forstrom. The sections through "Limits" are CPU model predictions made before the GPU runs;
measured results are in [Measured on Perlmutter](#measured-on-perlmutter).

## Summary

1. **The single-straggler schedule loses its advantage when two GPUs are late together.** The
   ReduceScatter that should overlap the delay includes the second late GPU, so it can't start until
   that GPU arrives. For 8 GPUs the model gives 2.14 buffer-times after arrival, vs 1.29 with one
   straggler and 1.75 for ring AllReduce.
2. **If the two arrive far enough apart, it acts like one straggler again**, but only if the *later*
   GPU is labelled the straggler. Labelling the earlier one hides nothing.
3. **An "interleaved" schedule that adds both late GPUs at once fixes the together case.** 8 GPUs:
   9 rounds, 1.50 buffer-times, 30% less than the existing schedule and 14% less than ring. Its finish
   time doesn't depend on the gap or arrival order.
4. **Adding one late GPU, then the other ("sequential"), is correct but slow when both are present:**
   2.00 buffer-times for 8 GPUs. It only helps with a large gap, where the existing schedule is already
   as good.

Use interleaved when the late GPUs arrive close together and the existing schedule (later GPU as the
straggler) when they're far apart. For 8 GPUs the crossover is a gap of about 0.64 buffer-times.

A **buffer-time** is the time to send one GPU's whole buffer over one link, so model numbers don't
depend on buffer size. Times are measured from the last GPU's arrival, like `post_delay_ms` in our sweeps.

![model, 8 GPUs](../results/k2-model/n8_model.png)

## Background

- AllReduce: each GPU has a buffer and must end with the element-wise sum of all of them.
- With one late GPU, StragglAR has the on-time GPUs run a ReduceScatter during the delay, leaving GPU
  `r` with chunk `r` of their partial sum.
- When the straggler arrives it swaps one chunk per round with that chunk's holder (both add), and
  finished chunks are copied to everyone else. That's `ir/n8.json`: 9 rounds of 1/7 buffer.
- Ring AllReduce, the baseline, takes 14 steps of 1/8 buffer after the straggler arrives.

## Question 1: the existing schedule with two late GPUs

The harness labels one GPU as the straggler (rank `n-1`). The other late GPU is in the on-time group
that runs the ReduceScatter, which needs all its members. Let the arrival times be `d1 <= d2`.

| Labelled straggler | ReduceScatter among the other n-1 starts at | Hidden in the delay? |
|---|---|---|
| the later one | `d1` | only if the gap `d2 - d1` is at least one ReduceScatter |
| the earlier one | `d2` | never |

The result is still correct; only the finish time changes.

## Question 2: two-straggler schedules

Both schedules run the ReduceScatter among the `n-2` on-time GPUs only, so it overlaps the delay again.
That leaves `n-2` chunks, with GPU `c` holding chunk `c` summed over the on-time GPUs. Each chunk then
needs both stragglers' data added once, and the finished chunk copied to everyone. Call the stragglers
s1 and s2.

**Sequential.** s1 sends chunk `c` to GPU `c` for each `c`. Then s2 swaps chunk `c` with GPU `c`,
finishing it on both. Free GPUs copy finished chunks around. 14 rounds for 8 GPUs. It's slow when both
stragglers are present: s1 sends all six chunks before receiving the six finished ones, so s1 alone
needs 12 rounds.

**Interleaved.** Handle chunks two at a time so both stragglers work every round. For 4 GPUs (GPUs 2
and 3 late), three rounds:

```
start     GPU 0: [O  . ]    GPU 1: [.  O ]    GPU 2: [.  . ]    GPU 3: [.  . ]     O = GPU 0 + GPU 1
round 0   GPU 2 -> GPU 0 chunk 0            GPU 3 -> GPU 1 chunk 1            one straggler added to each chunk
round 1   GPU 3 <-> GPU 0 chunk 0           GPU 2 <-> GPU 1 chunk 1           swap partners: both chunks finished
round 2   every GPU sends its finished chunk to a GPU that lacks it          everyone holds the full sum
```

For more GPUs the same two rounds repeat for chunks (2,3), (4,5), ... while other GPUs copy finished
chunks. `python3 compiler/simulate.py --trace ir/k2/n8_interleaved.json` prints each round.

| GPUs | Schedule | Chunks | Rounds | Transfers |
|---|---|---|---|---|
| 4 | one straggler (existing) | 3 | 4 | 12 |
| 4 | sequential | 2 | 5 | 10 |
| 4 | interleaved | 2 | 3 | 10 |
| 8 | one straggler (existing) | 7 | 9 | 56 |
| 8 | sequential | 6 | 14 | 54 |
| 8 | interleaved | 6 | 9 | 54 |
| 16 | one straggler (existing) | 15 | 18 | 240 |
| 16 | sequential | 14 | 32 | 238 |
| 16 | interleaved | 14 | 19 | 238 |

- **Transfers are minimal.** Every GPU must receive each chunk at least once, and merging three pieces
  (on-time sum, s1, s2) forces one extra receive: `(n-2)(n+1)` transfers.
- **Rounds are at or near minimal.** A straggler sends one chunk per round, and its last chunk needs
  `log2(n) - 1` more rounds to reach everyone, so the lower bound is `n - 3 + log2(n)`: 3, 8 and 17.
  Interleaved takes 3, 9 and 19. We don't know whether 8 is reachable for 8 GPUs.

### Model results

Time from the last arrival to the finish, in buffer-times (`compiler/timing_k2.py`):

| GPUs | Arrival | Ring AllReduce | Existing, later GPU labelled | Existing, earlier GPU labelled | Sequential | Interleaved |
|---|---|---|---|---|---|---|
| 4 | together | 1.50 | 2.00 | 2.00 | 2.00 | **1.50** |
| 4 | far apart | 1.50 | **1.33** | 2.00 | 1.50 | 1.50 |
| 8 | together | 1.75 | 2.14 | 2.14 | 2.00 | **1.50** |
| 8 | far apart | 1.75 | **1.29** | 2.14 | 1.33 | 1.50 |
| 16 | together | 1.88 | 2.13 | 2.13 | 2.00 | **1.36** |
| 16 | far apart | 1.88 | **1.20** | 2.13 | 1.29 | 1.36 |

- Interleaved beats the existing schedule until the gap reaches 0.50, 0.64 and 0.78 buffer-times
  (4, 8, 16 GPUs), about three quarters of one ReduceScatter among `n-1`.
- Interleaved's finish is the same for every gap and arrival order. Sequential has to know who arrives
  first; guessing wrong costs 12 rounds instead of 8 for 8 GPUs.
- With 4 GPUs half the GPUs are late, and interleaved only ties ring. The gain grows with `n`.

Model: a transfer of `b` bytes takes `beta * b`; ring ReduceScatter among `p` is `p-1` steps of `S/p`;
ring AllReduce is `2(p-1)` steps; a collective waits for its last member. As in the harness, each GPU
has all its rounds queued on its stream, so a transfer starts once both ends reach that round. Rounds
set an order, not a clock, which is why sequential takes 12 rounds of time, not 14, when both
stragglers are present.

### Predictions for Perlmutter

Same model with costs taken from our sweeps (`--calibrate`): round cost from the generated schedule at
a 20 ms delay, `ncclAllReduce` from the same runs, and ReduceScatter from the difference between delays
0 and 20. 168 MiB per GPU, ms after the last arrival:

| Setup | ncclAllReduce | Existing, together | Existing, far apart | Interleaved | Crossover gap |
|---|---|---|---|---|---|
| 8 GPUs, 2 nodes (`mp8-20261130T012955Z`) | 4.1 | 16.2 | 11.9 | 13.8 | 2.4 ms |
| 4 GPUs, 1 node (`mp4-20261130T012740Z`) | 1.3 | 4.7 | 3.7 | 4.1 | 0.7 ms |

For 8 GPUs, delays of 5 and 5 ms give 21.2 ms (existing) vs 18.8 ms (interleaved); delays of 2 and
5 ms give 18.2 vs 18.8 ms, since a 3 ms gap is past the crossover.

`ncclAllReduce` is still much faster here, as in the one-straggler results (11.9 vs 4.1 ms on 8 GPUs).
The two-straggler schedule cuts our generated code's time by about 15% but doesn't beat NCCL. The
prediction assumes a two-straggler round costs the same per byte as a one-straggler round.

## Checks

`compiler/simulate.py` tracks each chunk as the set of GPUs summed into it. It fails if a GPU is added
twice, if a rank sends or receives twice in one round, or if any GPU ends without all `n` GPUs in every
chunk. It reads both IR versions. It also rejects a send of a chunk in the same round a `write`
overwrites it, since `ncclSend` would read the buffer while `ncclRecv` writes it.

`harness/test_k2.py` (13 tests, no GPU):

- all six `ir/k2` files pass, with the round and transfer counts above;
- the schedules run on real numbers give the exact sum;
- each simulator check rejects a schedule broken in that way;
- of 2,400 randomly damaged schedules, the simulator rejects 2,185, and the 215 it accepts all give
  correct sums;
- `compiler/codegen.py --mp` output for 4 and 8 GPUs, replayed for every ordered pair of late GPUs,
  gives the exact sum (no codegen changes were needed);
- the model numbers above, and that interleaved's finish is independent of gap and order.

## Commands

```bash
python3 compiler/synth_k2.py interleaved 8 ir/k2/n8_interleaved.json   # make a schedule
python3 compiler/simulate.py ir/k2/*.json                           # check them
python3 compiler/simulate.py --trace ir/k2/n4_interleaved.json      # print every round
python3 compiler/timing_k2.py --n 8                                    # model, buffer-times
python3 compiler/timing_k2.py --n 8 --calibrate results/mp8-20261130T012955Z/summary/summary.csv \
    --bytes 176160768 --delays 5,5 2,5                                 # model, ms
python3 -m unittest discover -s harness -p 'test_*.py' -v              # all host tests
```

Files: `compiler/simulate.py`, `compiler/synth_k2.py`, `compiler/timing_k2.py`, `harness/test_k2.py`,
`ir/k2/` ([IR spec](../ir/k2/README.md)), `results/k2-model/` (tables, CSVs, plots).

## Limits

- The model assumes equal links and known late GPUs. Choosing between interleaved and the existing
  schedule also needs an estimate of the gap. Interleaved is the safer default: its worst case for
  8 GPUs is 1.50 buffer-times vs 2.14 for the existing schedule.
- Even `n` only; three or more stragglers aren't handled.
- Copies of finished chunks are found by random search (2,000 seeds, shortest kept), not a closed-form
  rule like the upstream synthesizer's.

## Measured on Perlmutter

8 GPUs on 2 nodes, 168 MiB per GPU, ranks 6 and 7 late, median of 10 runs, ms after the last arrival.
Every run matched `ncclAllReduce` on every GPU. Run with `scripts/run_k2_2node.sbatch`; logs are in
`results/k2-default/` (NVLink + multi-NIC Slingshot) and `results/k2-slingshot/` (emulated 1-port
Slingshot, NCCL P2P/SHM off). "One-straggler" labels rank 7 as the straggler.

| Late GPUs arrive at | Default: NCCL | One-straggler | Two-straggler | Slingshot: NCCL | One-straggler | Two-straggler |
|---|---|---|---|---|---|---|
| 20 and 20 ms (together) | 4.32 | 16.32 | 13.29 | 17.99 | 21.50 | 14.13 |
| 15 and 20 ms | 4.23 | 12.30 | 13.15 | 17.64 | 16.93 | 14.12 |
| 10 and 20 ms | 4.28 | 12.20 | 13.18 | 17.60 | 12.47 | 14.01 |
| 0 and 20 ms | 4.30 | 12.21 | 13.25 | 17.43 | 12.62 | 14.22 |
| 20 and 15 ms (earlier GPU labelled) | 4.24 | 16.55 | 12.97 | 17.32 | 21.11 | 14.27 |

- **The model was close.** Default network, predicted vs measured: NCCL 4.1 vs 4.3, one-straggler
  together 16.2 vs 16.3, far apart 11.9 vs 12.2, interleaved 13.8 vs 13.3 ms.
- **Interleaved is insensitive to gap and order:** 13.0–13.3 ms (default) and 14.0–14.3 ms (Slingshot).
  The one-straggler schedule ranges from 12.2 to 21.5 ms.
- **Arriving together, interleaved beats the one-straggler schedule on both networks.** With a gap, the
  one-straggler schedule (later GPU labelled) wins from 5 ms on the default network (predicted crossover
  2.4 ms) and from 10 ms on Slingshot. Labelling the earlier GPU (last row) is as slow as arriving together.
- **Against `ncclAllReduce`:** slower on the default network; on emulated 1-port Slingshot, 14.1 vs
  18.0 ms when both arrive together (1.27×).

AI assistance: Claude helped implement, test and document this work.
