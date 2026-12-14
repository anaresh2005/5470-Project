# Midpoint results — Nov 7

Both Perlmutter jobs passed: smoke test `60968895` and sweep `60968954`.
The tested CUDA code is commit `9bd1b8e`. Final results are in the other
folders here; see the top-level README.

The sweep ran on four A100-SXM4-40GB GPUs with CUDA 13.2 and NCCL 2.29.2:
12 KiB/12 MiB/48 MiB per GPU, delays 0/1/5 ms, slow GPUs 3/0, seed 5470,
five warmups and ten samples per algorithm/case.

All 540 timed runs matched NCCL on every GPU with zero error, and NCCL matched
the CPU sum. The generated code was slower than NCCL in all 18 cases (speedup
0.315x to 0.994x).

Evidence:
- `job-logs/` and `job-accounting.txt`: complete logs and successful exit codes.
- `build.txt`: CUDA build command.
- `gpu-20261107T173045Z/`: raw case logs and machine metadata.
- `gpu-20261107T173045Z/summary/`: CSVs, plots, and results panel (PDF/PNG/text).
- `validation/`: host tests and n=4/8/16 schedule simulation.

Timing and commands: [harness/README.md](../harness/README.md).
