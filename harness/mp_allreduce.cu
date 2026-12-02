// Multi-process (one MPI rank per GPU) correctness and timing harness for
// generated StragglAR vs. ncclAllReduce on 1 node (4 GPUs) or 2+ nodes (8+ GPUs).
#include "validation.h"
#include "../gen/gen_stragglar_mp.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <mpi.h>
#include <nccl.h>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#define MP_CUDA(cmd) do { cudaError_t e_ = (cmd); if (e_ != cudaSuccess) { \
  std::fprintf(stderr, "[rank %d] CUDA %s:%d (%s): %s\n", phys_rank, __FILE__, __LINE__, #cmd, cudaGetErrorString(e_)); \
  MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)
#define MP_NCCL(cmd) do { ncclResult_t r_ = (cmd); if (r_ != ncclSuccess) { \
  std::fprintf(stderr, "[rank %d] NCCL %s:%d (%s): %s\n", phys_rank, __FILE__, __LINE__, #cmd, ncclGetErrorString(r_)); \
  MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

__global__ void fill_pattern_mp(float* dst, size_t count, int phys_rank, uint32_t seed) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x) dst[i] = input_value(phys_rank, i, seed);
}
__global__ void gpu_sleep_kernel_mp(unsigned long long cycles) {
  const auto start = clock64();
  while (clock64() - start < cycles) {}
}

#ifndef NUM_STRAGGLERS
#define NUM_STRAGGLERS 1
#endif

static unsigned long long parse_uint(const char* s, const char* name) {
  std::string str(s); size_t end = 0;
  if (str.empty() || str.find_first_not_of("0123456789") != std::string::npos)
    throw std::runtime_error(std::string("invalid ") + name);
  auto v = std::stoull(str, &end);
  if (end != str.size()) throw std::runtime_error(std::string("invalid ") + name);
  return v;
}

static double parse_delay(const std::string& s) {
  size_t end = 0; double d = std::stod(s, &end);
  if (end != s.size() || !std::isfinite(d) || d < -1 || d > 1000)
    throw std::runtime_error("delay_ms must be -1 or between 0 and 1000");
  if (d < 0 && d != -1) throw std::runtime_error("only -1 is a valid negative delay");
  return d == -1 ? 0.0 : d;
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int phys_rank = 0, num_ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &phys_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);
  try {
    if (argc < 5 || argc > 9) {
      if (phys_rank == 0)
        std::fprintf(stderr, "Usage: %s bytes all|nccl|generated iters delay_ms[,d2] [warmups=5] [slow_rank[,s2]] [seed=5470] [topo=0]\n", argv[0]);
      MPI_Finalize(); return 2;
    }
    const int fast_n = num_ranks - NUM_STRAGGLERS;
    if (fast_n < 1) throw std::runtime_error("need more MPI ranks than NUM_STRAGGLERS");
    const size_t min_div = sizeof(float) * size_t(fast_n);
    auto raw_bytes = parse_uint(argv[1], "bytes");
    std::string selected = argv[2];
    auto raw_iters = parse_uint(argv[3], "iterations");
    std::string delay_arg = argv[4];
    double delay1 = 0.0, delay2 = 0.0;
    auto dcomma = delay_arg.find(',');
    if (dcomma != std::string::npos) {
      delay1 = parse_delay(delay_arg.substr(0, dcomma));
      delay2 = parse_delay(delay_arg.substr(dcomma + 1));
    } else {
      delay2 = parse_delay(delay_arg);
      delay1 = (NUM_STRAGGLERS == 2) ? delay2 : 0.0;
    }
    auto raw_warmups = argc > 5 ? parse_uint(argv[5], "warmups") : 5;
    int slow1 = -1, slow2 = num_ranks - 1;
    if (argc > 6) {
      std::string s_arg = argv[6];
      auto scomma = s_arg.find(',');
      if (scomma != std::string::npos) {
        slow1 = int(parse_uint(s_arg.substr(0, scomma).c_str(), "slow_rank1"));
        slow2 = int(parse_uint(s_arg.substr(scomma + 1).c_str(), "slow_rank2"));
      } else {
        slow2 = int(parse_uint(s_arg.c_str(), "physical_straggler"));
        if (NUM_STRAGGLERS == 2) slow1 = (slow2 == num_ranks - 2) ? num_ranks - 1 : num_ranks - 2;
      }
    } else if (NUM_STRAGGLERS == 2) {
      slow1 = num_ranks - 2; slow2 = num_ranks - 1;
    }
    auto raw_seed = argc > 7 ? parse_uint(argv[7], "seed") : 5470;
    auto raw_topo = argc > 8 ? parse_uint(argv[8], "topo") : 0;
    if (!raw_bytes || raw_bytes % min_div || raw_bytes > size_t(INT_MAX) * 4 ||
        raw_iters < 1 || raw_iters > 100000 || raw_warmups > 10000 ||
        slow2 < 0 || slow2 >= num_ranks || (slow1 >= 0 && (slow1 >= num_ranks || slow1 == slow2)) ||
        (NUM_STRAGGLERS == 2 && slow1 < 0) || raw_seed > UINT32_MAX || raw_topo > 1)
      throw std::runtime_error("invalid bytes/iters/warmups/straggler/seed/topo (bytes must be divisible by 4*(n-k))");
    if (selected != "all" && selected != "nccl" && selected != "generated")
      throw std::runtime_error("unknown algorithm");

    const size_t bytes = raw_bytes, count = bytes / sizeof(float), chunk = count / size_t(fast_n);
    const int iterations = raw_iters, warmups = raw_warmups, phys_straggler = slow2, topo = raw_topo;
    const double delay = std::max(delay1, delay2);
    const uint32_t seed = raw_seed;

    // Perlmutter numbers GPUs opposite CPU groups (GPU 3 is next to CPUs 0-15).
    int n_devices = 0; MP_CUDA(cudaGetDeviceCount(&n_devices));
    const char* local_env = std::getenv("SLURM_LOCALID");
    int device = n_devices - 1 - ((local_env ? std::atoi(local_env) : phys_rank) % n_devices);
    MP_CUDA(cudaSetDevice(device));

    std::vector<int> logical_to_phys(num_ranks);
    if (NUM_STRAGGLERS == 2) {
      int k = 0;
      for (int p = 0; p < num_ranks; ++p)
        if (p != slow1 && p != slow2) logical_to_phys[k++] = p;
      logical_to_phys[num_ranks - 2] = slow1;
      logical_to_phys[num_ranks - 1] = slow2;
    } else if (topo && num_ranks == 8) {
      // Optimal 2-node split for ir/n8.json: {0,2,3,6} on non-straggler node, {1,4,5,7} on straggler node
      // (cuts cross-node transfers from 37 -> 21 and makes rounds 1, 7, 8 pure NVLink).
      int s_node = phys_straggler / 4, o_node = 1 - s_node;
      const int o_logical[4] = {0, 2, 3, 6}, s_logical[3] = {1, 4, 5};
      for (int i = 0; i < 4; ++i) logical_to_phys[o_logical[i]] = o_node * 4 + i;
      int k = 0;
      for (int i = 0; i < 4; ++i)
        if (s_node * 4 + i != phys_straggler) logical_to_phys[s_logical[k++]] = s_node * 4 + i;
      logical_to_phys[7] = phys_straggler;
    } else {
      std::iota(logical_to_phys.begin(), logical_to_phys.end(), 0);
      std::swap(logical_to_phys[phys_straggler], logical_to_phys[num_ranks - 1]);
    }
    int logical_rank = int(std::find(logical_to_phys.begin(), logical_to_phys.end(), phys_rank) - logical_to_phys.begin());
    const bool is_straggler = (logical_rank >= fast_n);

    ncclUniqueId world_id;
    if (phys_rank == 0) MP_NCCL(ncclGetUniqueId(&world_id));
    MPI_Bcast(&world_id, sizeof(world_id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclComm_t world_comm, fast_comm = nullptr;
    MP_NCCL(ncclCommInitRank(&world_comm, num_ranks, world_id, phys_rank));

    // Sub-communicator ordered by logical_rank so ReduceScatter writes chunk r at d_buffer + r*chunk.
    MPI_Comm fast_mpi = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, is_straggler ? MPI_UNDEFINED : 0, logical_rank, &fast_mpi);
    if (!is_straggler) {
      ncclUniqueId fast_id;
      if (logical_rank == 0) MP_NCCL(ncclGetUniqueId(&fast_id));
      MPI_Bcast(&fast_id, sizeof(fast_id), MPI_BYTE, 0, fast_mpi);
      MP_NCCL(ncclCommInitRank(&fast_comm, fast_n, fast_id, logical_rank));
    }

    cudaStream_t stream; MP_CUDA(cudaStreamCreate(&stream));
    float *d_buffer = nullptr, *d_tempbuf = nullptr;
    MP_CUDA(cudaMalloc(&d_buffer, bytes));
    MP_CUDA(cudaMalloc(&d_tempbuf, chunk * sizeof(float)));

    int khz = 0, nccl_ver = 0, rt_ver = 0, drv_ver = 0, reported_khz = 0;
    MP_CUDA(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, device));
    MP_NCCL(ncclGetVersion(&nccl_ver));
    MP_CUDA(cudaRuntimeGetVersion(&rt_ver)); MP_CUDA(cudaDriverGetVersion(&drv_ver));
    int my_khz = (phys_rank == slow2) ? khz : 0;
    MPI_Allreduce(&my_khz, &reported_khz, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    const double my_delay = (phys_rank == slow2) ? delay2 : ((phys_rank == slow1) ? delay1 : 0.0);
    const auto my_cycles = static_cast<unsigned long long>(my_delay * khz);

    if (phys_rank == 0) {
      std::string map;
      for (int r = 0; r < num_ranks; ++r) map += (r ? ":" : "") + std::to_string(logical_to_phys[r]);
      std::printf("META,ranks=%d,k=%d,nccl=%d,cuda_runtime=%d,cuda_driver=%d,logical_to_phys=%s,stragglers=%d:%d,delays=%g:%g,clock_khz=%d,seed=%u,warmups=%d\n",
                  num_ranks, NUM_STRAGGLERS, nccl_ver, rt_ver, drv_ver, map.c_str(), slow1, slow2, delay1, delay2, reported_khz, seed, warmups);
    }

    auto sync_stream = [&]() {
      MP_CUDA(cudaGetLastError()); MP_CUDA(cudaStreamSynchronize(stream));
      ncclResult_t err = ncclSuccess;
      MP_NCCL(ncclCommGetAsyncError(world_comm, &err)); MP_NCCL(err);
      if (fast_comm) { MP_NCCL(ncclCommGetAsyncError(fast_comm, &err)); MP_NCCL(err); }
    };
    auto reset = [&]() {
      fill_pattern_mp<<<std::min<size_t>((count + 255) / 256, 4096), 256, 0, stream>>>(d_buffer, count, phys_rank, seed);
      MP_CUDA(cudaGetLastError());
      MP_CUDA(cudaMemsetAsync(d_tempbuf, 0, chunk * sizeof(float), stream));
      sync_stream(); MPI_Barrier(MPI_COMM_WORLD);
    };
    auto run = [&](const std::string& alg, bool inject) {
      if (inject && my_cycles) {
        gpu_sleep_kernel_mp<<<1, 1, 0, stream>>>(my_cycles); MP_CUDA(cudaGetLastError());
      }
      if (alg == "nccl") {
        MP_NCCL(ncclAllReduce(d_buffer, d_buffer, count, ncclFloat, ncclSum, world_comm, stream));
      } else {
        if (!is_straggler) {
          MP_NCCL(ncclReduceScatter(d_buffer, d_buffer + size_t(logical_rank) * chunk, chunk, ncclFloat, ncclSum, fast_comm, stream));
          MP_CUDA(cudaStreamSynchronize(stream)); // Finish fast_comm before world_comm; overlaps straggler delay.
        }
        gen_stragglar_allreduce_mp(d_buffer, d_tempbuf, stream, world_comm, logical_rank, num_ranks, logical_to_phys.data(), chunk);
      }
      sync_stream();
    };

    std::vector<float> reference(count), actual(count);
    reset(); run("nccl", false);
    MP_CUDA(cudaMemcpy(reference.data(), d_buffer, bytes, cudaMemcpyDeviceToHost));
    int ok = 1, all_ok = 0;
    for (size_t i = 0; i < count; ++i)
      if (!close_value(reference[i], expected_value(i, seed, num_ranks))) { ok = 0; break; }
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if (!all_ok) throw std::runtime_error("NCCL reference does not match independent CPU sum");
    if (phys_rank == 0) std::printf("CHECK,reference_cpu,PASS\n");

    auto validate = [&]() {
      MP_CUDA(cudaMemcpy(actual.data(), d_buffer, bytes, cudaMemcpyDeviceToHost));
      double local_err = 0, global_err = 0; int local_ok = 1, global_ok = 0;
      for (size_t i = 0; i < count; ++i) {
        if (!close_value(actual[i], reference[i])) {
          std::fprintf(stderr, "FAIL: phys %d (logical %d), idx %zu, actual %.9g, expected %.9g\n",
                       phys_rank, logical_rank, i, actual[i], reference[i]);
          local_ok = 0; break;
        }
        local_err = std::max(local_err, std::abs(double(actual[i]) - reference[i]));
      }
      MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
      MPI_Allreduce(&local_err, &global_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      if (!global_ok) throw std::runtime_error("correctness mismatch");
      return global_err;
    };

    std::vector<std::string> algs = selected == "all" ? std::vector<std::string>{"nccl", "generated"} : std::vector<std::string>{selected};
    for (const auto& alg : algs)
      for (int w = 0; w < warmups; ++w) { reset(); run(alg, true); validate(); }

    if (phys_rank == 0)
      std::printf("kind,algorithm,bytes,iteration,delay_ms,physical_straggler,seed,runtime_ms,max_abs_error,correct\n");
    for (int iter = 0; iter < iterations; ++iter) {
      for (size_t a = 0; a < algs.size(); ++a) {
        const auto& alg = algs[(a + iter) % algs.size()];
        reset();
        auto t0 = std::chrono::steady_clock::now();
        run(alg, true);
        double local_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), max_ms = 0;
        MPI_Allreduce(&local_ms, &max_ms, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        double err = validate();
        if (phys_rank == 0) {
          std::printf("RESULT,%s,%zu,%d,%.6f,%d,%u,%.9f,%.9g,PASS\n", alg.c_str(), bytes, iter, delay, phys_straggler, seed, max_ms, err);
          std::fflush(stdout);
        }
      }
    }

    MP_CUDA(cudaFree(d_buffer)); MP_CUDA(cudaFree(d_tempbuf));
    MP_NCCL(ncclCommDestroy(world_comm));
    if (fast_comm) MP_NCCL(ncclCommDestroy(fast_comm));
    if (fast_mpi != MPI_COMM_NULL) MPI_Comm_free(&fast_mpi);
    MP_CUDA(cudaStreamDestroy(stream));
    MPI_Barrier(MPI_COMM_WORLD);
    if (phys_rank == 0) std::printf("PASS: every sample on all %d ranks matches ncclAllReduce\n", num_ranks);
    MPI_Finalize(); return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[rank %d] FAIL: %s\n", phys_rank, e.what());
    MPI_Abort(MPI_COMM_WORLD, 1); return 1;
  }
}
