# Test harness

The midpoint harness compares NCCL AllReduce, the handwritten n=4 StragglAR
code, and our generated n=4 code, using one process and four GPUs. The
multi-process harness used for the final results is `harness/mp_allreduce.cu`.

## Run

On Perlmutter, from the repo root:

```bash
source scripts/env.sh
make harness
sbatch scripts/run_harness.sbatch  # full sweep
```

Inside an allocation:

```bash
build/harness4 bytes algorithm iterations delay_ms [warmups=5] [slow_gpu=3] [seed=5470]
```

Algorithms: `nccl`, `handwritten` (alias `stragglar`), `generated`, or `all`.
Bytes must be positive and divisible by 12. Delay `-1` means no delay but still
runs the ReduceScatter.

The sweep uses 12 KiB, 12 MiB and 48 MiB per GPU, delays of 0/1/5 ms, slow
GPUs 3 and 0, five warmups and ten samples per algorithm. Set `SIZES`, `DELAYS`,
`STRAGGLERS`, `ITERS`, `WARMUPS`, `SEED` or `OUT` in the job environment to
change these. Logs and machine details go to `results/gpu-<timestamp>/`.

## Method

- Inputs depend on GPU, element and seed, and are binary fractions that sum
  exactly in float32. Buffers are reset before every run.
- NCCL is checked against a CPU sum. Every warmup and timed output is checked
  on all four GPUs against NCCL. NaN/Inf or an error above
  `1e-5 + 1e-5*abs(reference)` fails the run.
- The slow GPU is remapped to logical rank 3. The ReduceScatter uses ranks
  0..2 only and writes chunk r at `buffers[r] + r*chunkSize`, overlapping the
  slow GPU's delay.
- Every algorithm gets the same clock64 delay on logical rank 3. The delay is
  nominal since GPU clocks vary, and it is not subtracted from timings.
- Host timing covers the delay, ReduceScatter, communication and completion of
  every stream, but not input setup or validation. Algorithm order rotates each
  iteration. The handwritten baseline keeps its original internal syncs.

Small timing differences need repeated trials. Exact sums on these inputs don't
prove accuracy for arbitrary floating-point data.

## Results and checks

```bash
python3 harness/report.py results/gpu-*/b*.log --out results/summary
python3 -m unittest discover -s harness -p 'test_*.py' -v
c++ -std=c++17 harness/test_validation.cpp -o /tmp/test_validation
/tmp/test_validation
python3 compiler/simulate.py ir/n4.json ir/n8.json ir/n16.json
```

Reports list raw samples, min/median/max latency, paired speedups and maximum
error. Speedup is the median of `NCCL_ms / candidate_ms` over matching iterations
in a case. Incomplete logs are rejected. Poster figures come from
`harness/final_plots.py` (needs matplotlib).

Midpoint results: [results/README.md](../results/README.md). Host tests don't
check GPU correctness or performance.

AI assistance: Codex helped implement, test and document this work.
