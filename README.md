# A compiler from StragglAR schedules to NCCL programs

CS 5470 final project, Team 31 (Chesterjesters): Wyatt Sell, David Valarezo, Nathnael Tesfaw, Aneesh Naresh, Tyler Forstrom.
Advisor: Arjun Devraj. Finished with the final poster session on Dec 7, 2026.
Poster: [docs/CS 5470 Final Poster.pdf](<docs/CS 5470 Final Poster.pdf>).

## The problem

AllReduce sums a buffer across every GPU, and data-parallel training runs one per step to sync gradients.
Ring and tree AllReduce assume every GPU is ready at once, so one late GPU (a straggler) stalls them all.
[StragglAR](https://arxiv.org/abs/2505.23523) lets the on-time GPUs do most of the work while the
straggler is late, then folds it in with a short final phase. Its synthesizer only writes the schedule
as text, though, and turning that into NCCL code was done by hand.

This project compiles those schedules into NCCL send/receive programs automatically and runs them on
Perlmutter (A100 nodes, NVLink inside a node, Slingshot between nodes).

## How it works

```
StragglAR schedule ──> parser ──> IR (JSON) ──> simulator (CPU check)
                                     └────────> code generator ──> CUDA/NCCL program ──> test harness
```

- `stragglar/stragglar/synthesizer_pow2.py <n>` writes a schedule (`schedules/n4.txt`, `n8`, `n16`).
- `compiler/parser.py` turns it into the IR (`ir/n*.json`, spec in [ir/README.md](ir/README.md)).
- `compiler/simulate.py` checks an IR on pretend GPUs: no double sends or receives, nothing summed twice, and
  every GPU ends with the full sum.
- `compiler/codegen.py` writes the CUDA/NCCL code. Each round becomes one `ncclGroupStart`/`ncclGroupEnd`
  block. There are three backends:
  - default: one process drives all GPUs (`gen/gen_n4.cu`), used for the midpoint.
  - `--mp`: one MPI process per GPU, works across nodes (`gen/gen_n4_mp.cu`, `gen/gen_n8_mp.cu`).
  - `--p2p`: single-node NVLink kernels that read peer memory directly.

  `--pipeline P` splits each chunk into P slices so that the rounds overlap.
- `harness/` checks every run against `ncclAllReduce` and times both with an injected straggler delay.

Beyond the original brief, we also built:
- **Straggler remap.** Any GPU can be the late one.
- **Topology-aware rank placement** for 2 nodes, which cuts cross-node transfers in the 8-GPU schedule from 37 to 21.
- **Two-straggler schedules** by Tyler Forstrom (`compiler/synth_k2.py`, see [docs/two-stragglers.md](docs/two-stragglers.md)).
- **A PyTorch training benchmark** (`train/`).

## Results

All numbers are medians of 10 timed runs from `results/`. "After the straggler" means the time from when
the late GPU arrives until the AllReduce finishes. The buffer is 168 MiB per GPU.

**Correctness.** All 5,426 timed runs in `results/` matched `ncclAllReduce` on every GPU, with zero
maximum error. That covers 4 and 8 GPUs, 1 and 2 nodes, and every backend.

**One late GPU, emulated 1-port Slingshot** (NCCL P2P/SHM off, so every transfer crosses the network):

| GPUs | Straggler | ncclAllReduce | StragglAR (ours) | Speedup |
|---|---|---|---|---|
| 4 | 20 ms | 13.98 ms | 12.44 ms | 1.12× |
| 8 | 20 ms | 17.01 ms | 12.55 ms | 1.36× |
| 4 / 8 | 5 ms | — | — | 1.00× (tie) |

**On the default network** (NVLink plus multi-NIC Slingshot), NCCL wins: 1.32 ms against 3.70 ms on 4 GPUs,
and 4.21 ms against 11.84 ms on 8 GPUs, for a 20 ms straggler. The network decides the winner.

**Compiler optimizations** (default network, 5 ms straggler):
- 4 GPUs: wave pipelining (P=4) takes the generated code from 3.70 to 2.48 ms (1.49×). The paper's
  handwritten version takes 3.76 ms.
- 8 GPUs: topology-aware placement plus pipelining (P=8) takes it from 12.25 to 7.99 ms (1.53×).

**Two late GPUs** (8 GPUs, emulated Slingshot, ms after the last GPU arrives):

| Arrival | ncclAllReduce | One-straggler schedule | Two-straggler schedule |
|---|---|---|---|
| Together | 17.99 | 21.50 | 14.13 |
| 5 ms apart | 17.64 | 16.93 | 14.12 |
| 10 ms apart | 17.60 | 12.47 | 14.01 |

**Training** (8 GPUs, emulated Slingshot):
- ViT-B/16 with a 30 ms straggler: 277.9 against 287.3 ms per step (1.03×), with losses matching stock NCCL.
- Without a straggler, StragglAR is slower (0.97×). So is ResNet-50 with a 20 ms straggler (0.97×).

Poster figures: `results/final-plots/`. Midpoint results (4 GPUs, single process, Nov 7):
[results/README.md](results/README.md).

**Not done:** a run on real 8 nodes × 1 GPU hardware. All of the Slingshot wins above are emulated.

## Repository

| Path | What |
|---|---|
| `compiler/` | Parser, simulator, code generator, two-straggler synthesizer and timing model |
| `schedules/`, `ir/` | Synthesizer output and IR for n = 4, 8, 16; two-straggler IR in `ir/k2/` |
| `gen/` | Generated code and the entry-point headers it implements |
| `harness/` | Correctness and timing harnesses, log reporting, poster figures, host tests |
| `train/` | Shared library and PyTorch training benchmark |
| `scripts/` | Perlmutter environment, Slurm jobs and sweeps |
| `stragglar/` | Copy of the [upstream StragglAR repo](https://github.com/arjundevraj/stragglar) (Nov 2, 2026) with one fix to `synthesizer_pow2.py` for n=4. We use `synthesizer_pow2.py` and `allreduce_4GPU.cu` |
| `results/` | Raw logs, metadata, summaries and figures for every number above |
| `docs/` | Final poster (`CS 5470 Final Poster.pdf`) and project proposal (`proposal.pdf`, `proposal.tex`) |

## Running it

Host checks run anywhere with Python 3 and a C++ compiler:

```bash
python3 -m unittest discover -s harness -p 'test_*.py' -v
python3 compiler/simulate.py ir/n*.json ir/k2/*.json
c++ -std=c++17 harness/test_validation.cpp -o /tmp/test_validation && /tmp/test_validation
```

On Perlmutter, from a clone of this repo. GPU jobs use the `m4999_g` account, and the scripts use the
`debug` queue (jobs up to 30 minutes):

```bash
source scripts/env.sh
make harness harness-mp            # 4-GPU single-process and 4/8-GPU multi-process harnesses
sbatch scripts/run_sweep_mp8.sbatch       # 8-GPU, 2-node sweep -> results/mp8-<time>/
sbatch scripts/run_k2_2node.sbatch        # two-straggler comparison
sbatch scripts/run_train_2node.sbatch     # training benchmark (MODEL=vit_b_16 by default)
```

`logs/` is gitignored, so copy any log behind a reported number into `results/`.
Harness options and the measurement method: [harness/README.md](harness/README.md).
To regenerate the poster figures: `python3 harness/final_plots.py` (needs matplotlib).
