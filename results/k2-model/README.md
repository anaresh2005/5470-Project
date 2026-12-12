# Two late GPUs: model output

**These are predictions from `compiler/timing_k2.py`, not GPU measurements.** Nothing in this folder
ran on Perlmutter. What the columns mean and how to read them: [docs/two-stragglers.md](../../docs/two-stragglers.md).

| Files | What | Command |
|---|---|---|
| `n4_model.*`, `n8_model.*`, `n16_model.*` | Finish time against the gap between the two late GPUs, in buffer-times | `python3 compiler/timing_k2.py --n 8 --csv ... --plot ...` |
| `n8_168MiB_calibrated.*` | Same in ms, with costs read from `results/mp8-20261130T012955Z` | add `--calibrate results/mp8-20261130T012955Z/summary/summary.csv --bytes 176160768 --delays 5,5 2,5` |
| `n4_168MiB_calibrated.*` | Same for 4 GPUs, with costs read from `results/mp4-20261130T012740Z` | `--n 4 --calibrate results/mp4-20261130T012740Z/summary/summary.csv ...` |

Each run has the printed table (`.txt`), the gap sweep (`.csv`) and a plot (`.png`).
