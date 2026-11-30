# Final Sprint Plan (Nov 29 – Dec 7, 2026)

**Deadline:** Final Poster Session — **Monday, Dec 7, 2026** (8 days remaining).  
**Priority rule:** Lock in **Items 1 & 2 (Core)** by **Wed Dec 2** before investing time in **Items 3–5 (Stretch)**.

---

## 1. Run on 8 GPUs Across 2 Machines *(Core)*

**Goal:** Generate per-GPU (multi-process) CUDA/NCCL code from `ir/n8.json` and verify deadlock-free, zero-error execution against `ncclAllReduce` on 2 Perlmutter nodes (8×A100 over Slingshot).

### Tasks
1. **Define multi-process entry point (`gen/gen_stragglar_mp.h`)**
   - Single-rank signature (one MPI process per GPU), e.g.:
     ```cpp
     void gen_stragglar_allreduce_mp(
         float* d_buffer, float* d_tempbuf,
         cudaStream_t stream, ncclComm_t comm,
         int logicalRank, int numRanks,
         const int* logicalToPhys, size_t chunkSize);
     ```
   - `logicalToPhys[r]` maps logical schedule rank `r` (where `n-1` is the straggler) to the physical MPI/NCCL rank.
2. **Add multi-process mode to `compiler/codegen.py`**
   - Add a `--mp` flag so each round emits `if (logicalRank == src) ncclSend(..., logicalToPhys[dst], ...)` and `if (logicalRank == dst) ncclRecv(..., logicalToPhys[src], ...)` inside `ncclGroupStart()`/`ncclGroupEnd()`, followed by `reduce_add` only on `logicalRank == dst` for `"add"` ops.
   - Generate `gen/gen_n4_mp.cu` and `gen/gen_n8_mp.cu` from `ir/n4.json` and `ir/n8.json`.
3. **Build multi-process test harness (`harness/mp_allreduce.cu`)**
   - Reuse the MPI + `ncclCommInitRank` + Perlmutter GPU-binding logic (`device = nDevices - 1 - SLURM_LOCALID`) from `tests/mp_sendrecv.cu`.
   - Create two NCCL communicators:
     - `worldComm` (all $n$ ranks) for `ncclAllReduce` and the generated schedule.
     - `fastComm` (the $n-1$ non-straggler ranks, built via `MPI_Comm_split` + `ncclCommInitRank`) for the pre-schedule `ncclReduceScatter`.
   - Implement straggler remap: given `--slow-rank <p>`, map physical rank `p` to logical rank `n-1` and shift/swap the remaining ranks.
   - Reuse the exact-float32 input pattern, `gpu_sleep_kernel` delay injection, correctness check vs. `ncclAllReduce`, and wall-clock timing (synchronized with `MPI_Barrier` before each timed iteration; max time across ranks reported).
4. **Update `Makefile` and add 2-node Slurm script (`scripts/run_harness_2node.sbatch`)**
   - Add `build/harness_mp4` and `build/harness_mp8` targets linking `-lmpi_gnu -lnccl`.
   - Create `scripts/run_harness_2node.sbatch` (`-N 2 --ntasks-per-node=4 --gpus-per-node=4`, `srun --gpu-bind=none --cpu-bind=cores`).
5. **Verify correctness on Perlmutter**
   - Smoke test on 1 node (4 GPUs) and 2 nodes (8 GPUs) with `slow_rank` on both Node 0 (e.g., rank 0) and Node 1 (e.g., rank 7).
   - **Done when:** 0 max error vs. `ncclAllReduce` on all 8 GPUs with no deadlocks.

---

## 2. Broader Experiments on 4 and 8 GPUs *(Core)*

**Goal:** Characterize generated StragglAR vs. `ncclAllReduce` across buffer sizes, delays, and straggler placements on 4 GPUs (1 node) and 8 GPUs (2 nodes), directly testing the midpoint poster's hypothesis (whether StragglAR's 27% byte reduction at 8 GPUs outweighs lower per-round link utilization across nodes).

### Tasks
1. **Define sweep matrix**
   - **GPU counts:** 4 GPUs (1 node, NVLink) and 8 GPUs (2 nodes, NVLink + Slingshot).
   - **Buffer sizes per GPU:** `12 KiB`, `1 MiB`, `12 MiB`, `48 MiB`, `192 MiB` (larger buffers expose bandwidth differences and amortize kernel/NCCL launch overhead).
   - **Straggler delays:** `0 ms`, `1 ms`, `5 ms`, `20 ms` (and optionally `50 ms` to test whether post-arrival finish time stays flat).
   - **Straggler placement:** Rank `n-1` (default) and Rank `0` (different node for $n=8$).
   - **Trials:** 5 warmups + 10–20 timed iterations per case, rotating algorithm order each iteration.
2. **Automate sweeps & update analysis scripts**
   - Add `scripts/sweep_mp.sh` for 4-GPU and 8-GPU sweeps, logging to `results/gpu-<timestamp>/`.
   - Update `harness/report.py` and `harness/poster.py` to parse multi-process logs and plot:
     - Total time and **post-straggler finish time** ($T_{\text{total}} - \text{delay}$) vs. buffer size for 4 and 8 GPUs.
     - Speedup vs. `ncclAllReduce` heatmap (delay $\times$ buffer size).
     - Scaling comparison: 4 GPUs vs. 8 GPUs (NVLink-only vs. cross-node Slingshot).
3. **Done when:** Clean CSVs, logs, and publication-ready plots exist for both 4 and 8 GPUs.

---

## 3. Speed Up StragglAR Consolidation *(Stretch)*

**Goal:** Close or beat the performance gap vs. `ncclAllReduce` (midpoint was `0.315x–0.994x` on 4 GPUs) by reducing launch/kernel overhead and overlapping communication with computation.

### Tasks (in order of effort vs. payoff)
1. **Profile first (1–2 hours)**
   - Run `nsys profile` on 1 node (4 GPUs) for 48 MiB / 5 ms delay to see where the 1.22 ms post-arrival time goes (NCCL round barriers, `reduce_add` kernel latency, or `ncclReduceScatter` overlap).
2. **Optimize `reduce_add` kernel**
   - Currently 128 threads/block, scalar `float`. Switch to 256/512 threads/block and `float4` vectorized loads/stores (when `chunkSize % 4 == 0`), plus `#pragma unroll`.
3. **Micro-chunk pipelining**
   - Split each chunk into $P$ slices (e.g., $P \in \{2, 4\}$) and issue slice $p$'s rounds across $P$ CUDA streams (or pipeline `ncclSend`/`ncclRecv` of slice $p+1$ with `reduce_add` of slice $p$) to hide kernel latency and improve link utilization.
   - Add a `--pipeline P` option in `compiler/codegen.py` and verify correctness with the harness.
4. **Topology-aware rank placement (2 nodes)**
   - Count cross-node transfers in `ir/n8.json` for different `logicalToPhys` permutations and choose a mapping that maximizes intra-node (NVLink) pairs and minimizes cross-node (Slingshot) bottlenecks.
5. **Re-benchmark** on 4 and 8 GPUs and report ablation (baseline vs. vectorized kernel vs. pipelining vs. topology mapping).

---

## 4. Explore & Benchmark >1 Late GPU *(Stretch)*

**Goal:** Evaluate how StragglAR behaves with 2 stragglers and test a simple extension for handling $k=2$ late GPUs.

### Tasks
1. **Check baseline behavior under 2 stragglers**
   - Extend `harness/mp_allreduce.cu` to accept multiple delayed ranks (`--slow-ranks 6,7 --delays 2,5`).
   - Benchmark `ncclAllReduce` vs. single-straggler StragglAR under:
     - **Simultaneous stragglers:** 2 GPUs both delayed by 5 ms.
     - **Staggered stragglers:** GPU 6 delayed by 2 ms, GPU 7 delayed by 5 ms.
2. **Prototype a 2-straggler consolidation strategy**
   - **Approach:** Run early `ncclReduceScatter` on the $n-2$ on-time GPUs (ranks `0..n-3`). When the first straggler arrives, fold it in; when the second arrives, fold it in (or run a 2-stage StragglAR / ring fold-in).
   - Validate correctness in `compiler/simulate.py` first, then run on 8 GPUs.
3. **Report findings:** Show latency vs. `ncclAllReduce` for 1 vs. 2 stragglers and quantify the benefit of multi-straggler awareness.

---

## 5. Benchmark on Training a Real Model *(Stretch)*

**Goal:** Demonstrate end-to-end integration of compiled StragglAR in a real PyTorch DDP training loop on 4 and 8 GPUs.

### Tasks
1. **Wrap generated code as a PyTorch C++ extension**
   - Create `pytorch_ext/stragglar_hook.cpp` (via `torch.utils.cpp_extension`) exposing a function that takes a flattened gradient `torch.Tensor` (CUDA float32) and calls `gen_stragglar_allreduce_mp` (using PyTorch's NCCL communicator or a dedicated communicator initialized alongside `torch.distributed`).
2. **Register a PyTorch DDP communication hook**
   - Implement a `ddp_comm_hook` that pads the gradient bucket to a multiple of `n - 1` floats, invokes our extension, and divides by `world_size`.
   - Verify exact numerical equivalence of model parameters/loss after 5 steps against stock PyTorch DDP (`nccl`).
3. **Run training benchmark**
   - Model: **ResNet-50** or a **small GPT-2 / Transformer** on synthetic data (avoids dataloader noise).
   - Inject a synthetic straggler delay (e.g., 5 ms or 15 ms sleep in a backward hook on rank `n-1` every step or on 10% of steps).
   - Measure **median step time (ms/step)** and **throughput (samples/sec)** on 4 and 8 GPUs vs. stock PyTorch DDP.

---

## Suggested Day-by-Day Schedule

| Date | Focus | Milestone |
|---|---|---|
| **Sun Nov 29 – Mon Nov 30** | **Item 1:** Multi-process codegen + `harness_mp` + 2-node Slurm | `harness_mp8` passes 0-error check on 2 nodes |
| **Tue Dec 1 – Wed Dec 2** | **Item 2:** Full 4-GPU & 8-GPU sweeps + updated plots | All core experimental data & plots locked in |
| **Thu Dec 3** | **Item 3:** Profile + `reduce_add` vectorization + pipelining / topology map | Tuned 4-GPU & 8-GPU numbers |
| **Fri Dec 4** | **Item 4 &/or Item 5** (pick highest-value stretch based on time) | Stretch results collected |
| **Sat Dec 5** | Assemble final poster panels; full team review & practice | Final poster PDF exported |
| **Sun Dec 6** | Print poster; clean up repo & README for submission | Poster printed, repo tagged |
| **Mon Dec 7** | **Final Poster Session** | Done |
