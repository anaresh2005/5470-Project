# Two late GPUs

Owner: Tyler. Status: **done.** The sections up to "Limits" are CPU model predictions, written before
the GPU runs; the measured results are in [Measured on Perlmutter](#measured-on-perlmutter).

## Short version

1. **The existing single-straggler path loses its main trick when two GPUs are late together.**
   The ReduceScatter that is supposed to hide inside the delay includes the second late GPU, so it
   cannot start until that GPU shows up. For 8 GPUs the model puts the finish at 2.14 buffer-times
   after the arrival, against 1.29 with one straggler and 1.75 for a plain ring AllReduce.
2. **If the two arrive far enough apart, it behaves like one straggler again**, but only if the *later*
   GPU is the one labelled as the straggler. Label the earlier one and nothing is ever hidden.
3. **A two-straggler schedule that folds both in at the same time ("interleaved") fixes the
   together case.** 8 GPUs: 9 rounds, 1.50 buffer-times, which is 30% less than the existing path and
   14% less than ring. Its finish time does not depend on the gap or on who arrives first.
4. **The plan's starting idea (fold in one, then the other) is correct but slow when both are there:**
   2.00 buffer-times for 8 GPUs. It only pays off when the gap is large, and there the existing path
   is already as good.

So: use interleaved when the late GPUs arrive close together, and the existing schedule (later GPU as the
straggler) when they are far apart. The crossover for 8 GPUs is a gap of about 0.64 buffer-times.

A **buffer-time** is the time to push one GPU's whole buffer over one link. All model numbers use it, so
they do not depend on buffer size. Times are counted from when the last GPU arrives, like `post_delay_ms`
in our sweeps.

![model, 8 GPUs](../results/k2-model/n8_model.png)

## Background in five lines

- AllReduce: every GPU has a buffer, every GPU must end with the element-wise sum of all of them.
- StragglAR's trick with one late GPU: the on-time GPUs do not idle. During the delay they run a
  ReduceScatter among themselves, which leaves GPU `r` holding chunk `r` of their partial sum.
- When the straggler arrives it swaps one chunk per round with that chunk's holder (both add), and the
  finished chunks are copied to everyone else. That is the schedule in `ir/n8.json`: 9 rounds of 1/7 buffer.
- A ring AllReduce, the baseline, takes 14 steps of 1/8 buffer after the straggler arrives.
- Our compiler turns such a schedule into `ncclSend`/`ncclRecv` code; `compiler/simulate.py` checks it first.

## Question 1: the existing approach with two late GPUs

The harness labels one GPU as the straggler (rank `n-1`). The other late GPU sits in the "fast" group
that runs the ReduceScatter, and a ReduceScatter needs all of its members. Call the arrival times
`d1 <= d2`.

| Which late GPU is labelled the straggler | ReduceScatter among the other n-1 starts at | Hidden in the delay? |
|---|---|---|
| the later one | `d1` | only if the gap `d2 - d1` is at least one ReduceScatter |
| the earlier one | `d2` | never |

The result is still correct (the sums do not depend on timing). Only the finish time changes.

## Question 2: two-straggler schedules

Both schedules start the same way: the ReduceScatter runs among the `n-2` on-time GPUs only, so it can
hide in the delay again. That gives `n-2` chunks, and GPU `c` holds chunk `c` summed over the on-time
GPUs. Each chunk then needs the data of **both** stragglers added exactly once, and the finished chunk
copied to everyone. Call the stragglers s1 and s2.

**Sequential** (the plan's idea, in its cheapest form). s1 sends chunk `c` to GPU `c` for each `c`.
Then s2 swaps chunk `c` with GPU `c`, which finishes it on both. Finished chunks are copied around
by GPUs that are free. 14 rounds for 8 GPUs. It is slow when both stragglers are present: s1 sends all
six of its chunks before it starts receiving the six finished ones, so s1 alone needs 12 rounds.

**Interleaved** (proposed). Take the chunks two at a time, so both stragglers work in every round.
For 4 GPUs (GPUs 2 and 3 late) it is three rounds:

```
start     GPU 0: [O  . ]    GPU 1: [.  O ]    GPU 2: [.  . ]    GPU 3: [.  . ]     O = GPU 0 + GPU 1
round 0   GPU 2 -> GPU 0 chunk 0            GPU 3 -> GPU 1 chunk 1            one straggler added to each chunk
round 1   GPU 3 <-> GPU 0 chunk 0           GPU 2 <-> GPU 1 chunk 1           swap partners: both chunks finished
round 2   every GPU sends its finished chunk to a GPU that lacks it          everyone holds the full sum
```

For more GPUs the same two rounds repeat for chunks (2,3), (4,5), ... while the other GPUs copy finished
chunks. `python3 compiler/simulate.py --trace ir/k2/n8_interleaved.json` prints every round.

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

Two facts about these counts:

- **Transfers are the minimum possible.** Every GPU must receive each chunk at least once, and merging
  three pieces (on-time sum, s1, s2) forces one GPU to receive twice: `(n-2)(n+1)` transfers.
- **Rounds are at or near the minimum.** A straggler sends one chunk per round, and its last chunk
  then needs `log2(n) - 1` more rounds to reach everyone, so no schedule beats `n - 3 + log2(n)` rounds:
  3, 8 and 17. Interleaved takes 3, 9 and 19. I have not shown whether 8 is reachable for 8 GPUs.

### Model results

Time from the last arrival to the finish, in buffer-times (`compiler/timing_k2.py`):

| GPUs | Arrival | Ring AllReduce | Existing, later GPU is the straggler | Existing, earlier GPU is the straggler | Sequential | Interleaved |
|---|---|---|---|---|---|---|
| 4 | together | 1.50 | 2.00 | 2.00 | 2.00 | **1.50** |
| 4 | far apart | 1.50 | **1.33** | 2.00 | 1.50 | 1.50 |
| 8 | together | 1.75 | 2.14 | 2.14 | 2.00 | **1.50** |
| 8 | far apart | 1.75 | **1.29** | 2.14 | 1.33 | 1.50 |
| 16 | together | 1.88 | 2.13 | 2.13 | 2.00 | **1.36** |
| 16 | far apart | 1.88 | **1.20** | 2.13 | 1.29 | 1.36 |

- Interleaved beats the existing path until the gap reaches 0.50, 0.64 and 0.78 buffer-times
  (4, 8 and 16 GPUs). That is roughly three quarters of one ReduceScatter among `n-1`.
- Interleaved is flat: the same finish for every gap and either arrival order. Sequential must know
  who arrives first, and guessing wrong costs it the whole benefit (12 rounds instead of 8 for 8 GPUs).
- With 4 GPUs half the machine is late, and interleaved only ties ring. The gain grows with `n`.

The model: one transfer of `b` bytes takes `beta * b`; ring ReduceScatter among `p` is `p-1` steps of
`S/p`; ring AllReduce is `2(p-1)` steps; a collective waits for its last member. A generated schedule
runs the way the harness runs it: each GPU has all its rounds queued on its stream and works through
them in order, so a transfer starts when both ends have reached that round. Rounds are an order, not a
clock, which is why sequential takes 12 rounds' worth of time, not 14, when both stragglers are present.

### What to expect on Perlmutter (predicted before the runs)

Same model, but with costs read from our own sweeps (`--calibrate`): the cost of one round from the
generated schedule at delay 20 ms, `ncclAllReduce` from the same runs, and the ReduceScatter from the
difference between delay 0 and delay 20. 168 MiB per GPU, ms after the last arrival:

| Setup | ncclAllReduce | Existing, together | Existing, far apart | Interleaved | Crossover gap |
|---|---|---|---|---|---|
| 8 GPUs, 2 nodes (`mp8-20261130T012955Z`) | 4.1 | 16.2 | 11.9 | 13.8 | 2.4 ms |
| 4 GPUs, 1 node (`mp4-20261130T012740Z`) | 1.3 | 4.7 | 3.7 | 4.1 | 0.7 ms |

For the two planned cases on 8 GPUs: delays 5 and 5 ms give 21.2 ms (existing) against 18.8 ms
(interleaved); delays 2 and 5 ms give 18.2 ms against 18.8 ms, because a 3 ms gap is past the crossover.

Read this with care. `ncclAllReduce` is still far ahead, exactly as in our one-straggler results: on
8 GPUs the generated one-straggler schedule takes 11.9 ms after the delay and `ncclAllReduce` takes 4.1 ms.
The two-straggler schedule cuts the generated code's time with two late GPUs by about 15%; it does not
beat NCCL. The prediction also assumes a two-straggler round costs the same per byte as a one-straggler
round.

## How it is checked

`compiler/simulate.py` tracks each chunk as the set of GPUs summed into it;
adding a GPU twice fails; a rank sending or receiving twice in a round fails; every GPU must end with
all `n` GPUs in every chunk. It reads both IR versions.
It also checks that a GPU may not send a chunk in the round a `write` overwrites it, because the real
`ncclSend` would read the buffer while `ncclRecv` writes it.

`harness/test_k2.py` (13 tests, no GPU):

- all six `ir/k2` files pass, with the round and transfer counts above;
- the same schedules run on real numbers give the exact sum;
- each simulator check rejects a schedule broken in that specific way;
- 2,400 randomly damaged schedules: the simulator rejects 2,185, and the 215 it accepts all give the
  right numbers;
- `compiler/codegen.py --mp` output for the 4- and 8-GPU schedules, replayed for every ordered pair of
  late GPUs, gives the exact sum. The code generator needed no change;
- the model numbers in the tables above, and that interleaved's finish ignores the gap and the order.

## Commands

```bash
python3 compiler/synth_k2.py interleaved 8 ir/k2/n8_interleaved.json   # make a schedule
python3 compiler/simulate.py ir/k2/*.json                           # check them
python3 compiler/simulate.py --trace ir/k2/n4_interleaved.json      # see every round
python3 compiler/timing_k2.py --n 8                                    # model, buffer-times
python3 compiler/timing_k2.py --n 8 --calibrate results/mp8-20261130T012955Z/summary/summary.csv \
    --bytes 176160768 --delays 5,5 2,5                                 # model, ms
python3 -m unittest discover -s harness -p 'test_*.py' -v              # all host tests
```

Files: `compiler/simulate.py`, `compiler/synth_k2.py`, `compiler/timing_k2.py`, `harness/test_k2.py`,
`ir/k2/` ([IR spec](../ir/k2/README.md)), `results/k2-model/` (tables, CSVs, plots).

## Questions to expect at the poster

- **Does it beat `ncclAllReduce`?** In the model, yes from 8 GPUs up (1.50 against 1.75 buffer-times).
  Measured on the default network, no (13.3 ms against 4.3 ms): our generated rounds are slow, the same
  gap as in the one-straggler results. On emulated 1-port Slingshot, yes (14.1 against 18.0 ms).
- **Why not just run StragglAR twice?** That is the sequential schedule: 12 rounds' worth of time
  against 9 when both late GPUs are present.
- **How do you know it is correct?** The simulator, the same schedules run on real numbers, and the
  generated NCCL code replayed on the CPU for every pair of late GPUs.
- **Do you need to know who is late?** Which two GPUs, yes, as StragglAR does for one. Their order and
  the gap, no, for interleaved.
- **Is 9 rounds the best possible for 8 GPUs?** The bound is 8 and I do not know if it is reachable.
  For 4 GPUs, 3 rounds is the best possible.
- **Three or more late GPUs?** Not covered. Each late GPU leaves fewer on-time GPUs and bigger chunks;
  with 2 of 4 late the schedule already only ties ring.

## Limits

- The model assumes equal links and that we know which GPUs are late. Picking between interleaved and
  the existing schedule also needs a guess of the gap. Interleaved is the safer default: its worst case
  is 1.50 buffer-times for 8 GPUs, the existing path's is 2.14.
- Even `n` only. Three or more stragglers are not covered.
- The copies of finished chunks are found by random search (2,000 seeds, shortest schedule kept), not
  by a closed-form rule like the upstream synthesizer's.

## Measured on Perlmutter

8 GPUs on 2 nodes, 168 MiB per GPU, ranks 6 and 7 late, median of 10 runs, ms after the last arrival.
Every run matched `ncclAllReduce` on every GPU. Run with `scripts/run_k2_2node.sbatch`; logs in
`results/k2-default/` (NVLink + multi-NIC Slingshot) and `results/k2-slingshot/` (emulated 1-port
Slingshot: NCCL P2P/SHM off). "One-straggler" labels rank 7 as the straggler.

| Late GPUs arrive at | Default: NCCL | One-straggler | Two-straggler | Slingshot: NCCL | One-straggler | Two-straggler |
|---|---|---|---|---|---|---|
| 20 and 20 ms (together) | 4.32 | 16.32 | 13.29 | 17.99 | 21.50 | 14.13 |
| 15 and 20 ms | 4.23 | 12.30 | 13.15 | 17.64 | 16.93 | 14.12 |
| 10 and 20 ms | 4.28 | 12.20 | 13.18 | 17.60 | 12.47 | 14.01 |
| 0 and 20 ms | 4.30 | 12.21 | 13.25 | 17.43 | 12.62 | 14.22 |
| 20 and 15 ms (earlier GPU labelled) | 4.24 | 16.55 | 12.97 | 17.32 | 21.11 | 14.27 |

- **The model held up.** On the default network it predicted 4.1 (NCCL), 16.2 (one-straggler, together),
  11.9 (one-straggler, far apart) and 13.8 ms (interleaved); measured: 4.3, 16.3, 12.2 and 13.3 ms.
- **Interleaved does not care about the gap or the order**: 13.0–13.3 ms (default) and 14.0–14.3 ms
  (Slingshot) in every case. The one-straggler schedule ranges from 12.2 to 21.5 ms.
- **Together, interleaved beats the one-straggler schedule on both networks.** Past the crossover, the
  one-straggler schedule (later GPU labelled) is faster: from a 5 ms gap on the default network (predicted crossover 2.4 ms), and from
  10 ms on Slingshot. Labelling the earlier GPU (last row) makes it as slow as the together case.
- **Against `ncclAllReduce`**: slower on the default network, like the one-straggler results; on
  emulated 1-port Slingshot, 14.1 against 18.0 ms when both arrive together (1.27×).

AI assistance: Claude helped implement, test and document this work.
