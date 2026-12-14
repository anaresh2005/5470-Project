# A compiler from StragglAR schedules to NCCL programs

CS 5470 final project, Team 31 (Chesterjesters): Wyatt Sell, David Valarezo, Nathnael Tesfaw, Aneesh Naresh, Tyler Forstrom.
Advisor: Arjun Devraj. Poster: [docs/CS 5470 Final Poster.pdf](<docs/CS 5470 Final Poster.pdf>).

## Background

AllReduce sums a buffer across all GPUs; data-parallel training runs one per step to sync gradients.
Ring and tree AllReduce wait for every GPU, so one late GPU (a straggler) stalls the rest.
[StragglAR](https://arxiv.org/abs/2505.23523) has the on-time GPUs reduce among themselves while the
straggler is late, then adds it in with a short final phase. Its synthesizer outputs schedules as text,
and the NCCL code for them was written by hand.

We compile those schedules into NCCL send/recv programs and run them on Perlmutter (A100 nodes, NVLink
within a node, Slingshot between nodes).

## Pipeline

```
StragglAR schedule ──> parser ──> IR (JSON) ──> simulator (CPU check)
                                     └────────> code generator ──> CUDA/NCCL program ──> test harness
```

- `stragglar/stragglar/synthesizer_pow2.py <n>` writes a schedule (`schedules/n4.txt`, `n8`, `n16`).
- `compiler/parser.py` converts it to the IR (`ir/n*.json`, format in [ir/README.md](ir/README.md)).
- `compiler/simulate.py` runs an IR on the CPU and checks for double sends/receives, double-counted data,
  and that every GPU ends with the full sum.
- `compiler/codegen.py` emits CUDA/NCCL code, one `ncclGroupStart`/`ncclGroupEnd` block per round.
  Backends:
  - default: one process drives all GPUs (`gen/gen_n4.cu`); used for the midpoint.
  - `--mp`: one MPI process per GPU, works across nodes (`gen/gen_n4_mp.cu`, `gen/gen_n8_mp.cu`).
  - `--p2p`: single-node NVLink kernels that read peer memory directly.

  `--pipeline P` splits each chunk into P slices so rounds overlap.
- `harness/` checks each run against `ncclAllReduce` and times both with an injected delay.

Additions beyond the original project:
- Straggler remap: any GPU can be the late one.
- Topology-aware rank placement on 2 nodes (cross-node transfers in the 8-GPU schedule: 37 to 21).
- Two-straggler schedules, by Tyler Forstrom (`compiler/synth_k2.py`, [docs/two-stragglers.md](docs/two-stragglers.md)).
- A PyTorch training benchmark (`train/`).

## Results

Numbers are medians of 10 timed runs in `results/`, with a 168 MiB buffer per GPU. "After the straggler"
is the time from when the late GPU arrives to when the AllReduce finishes.

**Correctness.** All 5,426 timed runs in `results/` matched `ncclAllReduce` on every GPU with zero error
(4 and 8 GPUs, 1 and 2 nodes, all backends).

**One late GPU, emulated 1-port Slingshot** (NCCL P2P/SHM disabled, so all traffic goes over the network):

| GPUs | Straggler | ncclAllReduce | StragglAR (ours) | Speedup |
|---|---|---|---|---|
| 4 | 20 ms | 13.98 ms | 12.44 ms | 1.12× |
| 8 | 20 ms | 17.01 ms | 12.55 ms | 1.36× |
| 4 / 8 | 5 ms | — | — | 1.00× (tie) |

**Default network** (NVLink plus multi-NIC Slingshot), 20 ms straggler: NCCL is faster, 1.32 vs 3.70 ms
on 4 GPUs and 4.21 vs 11.84 ms on 8 GPUs.

**Compiler optimizations** (default network, 5 ms straggler):
- 4 GPUs: pipelining (P=4) brings the generated code from 3.70 to 2.48 ms (1.49×). The paper's
  handwritten code takes 3.76 ms.
- 8 GPUs: topology-aware placement plus pipelining (P=8) brings it from 12.25 to 7.99 ms (1.53×).

**Two late GPUs** (8 GPUs, emulated Slingshot, ms after the last GPU arrives):

| Arrival | ncclAllReduce | One-straggler schedule | Two-straggler schedule |
|---|---|---|---|
| Together | 17.99 | 21.50 | 14.13 |
| 5 ms apart | 17.64 | 16.93 | 14.12 |
| 10 ms apart | 17.60 | 12.47 | 14.01 |

**Training** (8 GPUs, emulated Slingshot):
- ViT-B/16, 30 ms straggler: 277.9 vs 287.3 ms per step (1.03×); losses match stock NCCL.
- With no straggler StragglAR is slower (0.97×), as is ResNet-50 with a 20 ms straggler (0.97×).

Poster figures are in `results/final-plots/`. Midpoint results (4 GPUs, single process, Nov 7) are in
[results/README.md](results/README.md).

We did not run on real 8-node × 1-GPU hardware; all Slingshot speedups above are emulated.

## Repository

| Path | Contents |
|---|---|
| `compiler/` | Parser, simulator, code generator, two-straggler synthesizer and timing model |
| `schedules/`, `ir/` | Synthesizer output and IR for n = 4, 8, 16; two-straggler IR in `ir/k2/` |
| `gen/` | Generated code and the headers it implements |
| `harness/` | Correctness and timing harnesses, log reports, poster figures, host tests |
| `train/` | Shared library and PyTorch training benchmark |
| `scripts/` | Perlmutter environment, Slurm jobs and sweeps |
| `stragglar/` | Copy of the [upstream StragglAR repo](https://github.com/arjundevraj/stragglar) (Nov 2, 2026) with one fix to `synthesizer_pow2.py` for n=4. We use `synthesizer_pow2.py` and `allreduce_4GPU.cu` |
| `results/` | Logs, metadata, summaries and figures behind every number above |
| `docs/` | Final poster and project proposal |

## Running

Host checks (Python 3 and a C++ compiler, no GPU):

```bash
python3 -m unittest discover -s harness -p 'test_*.py' -v
python3 compiler/simulate.py ir/n*.json ir/k2/*.json
c++ -std=c++17 harness/test_validation.cpp -o /tmp/test_validation && /tmp/test_validation
```

On Perlmutter (account `m4999_g`, `debug` queue, 30-minute limit):

```bash
source scripts/env.sh
make harness harness-mp            # 4-GPU single-process and 4/8-GPU multi-process harnesses
sbatch scripts/run_sweep_mp8.sbatch       # 8-GPU, 2-node sweep -> results/mp8-<time>/
sbatch scripts/run_k2_2node.sbatch        # two-straggler comparison
sbatch scripts/run_train_2node.sbatch     # training benchmark (MODEL=vit_b_16 by default)
```

`logs/` is gitignored; copy any log behind a reported number into `results/`.
Harness options and measurement details: [harness/README.md](harness/README.md).
Regenerate the poster figures with `python3 harness/final_plots.py` (needs matplotlib).
