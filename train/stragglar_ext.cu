// Thin C ABI wrapper around compiled StragglAR (gen_n8_mp.cu) for PyTorch ctypes.
// Avoids MPI/PyTorch ABI conflicts: Python broadcasts ncclUniqueIds over Gloo.
#include "../gen/gen_stragglar_mp.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <nccl.h>
#include <numeric>
#include <vector>

#define EXT_CUDA(cmd) do { cudaError_t e_ = (cmd); if (e_ != cudaSuccess) { \
  std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::abort(); } } while (0)
#define EXT_NCCL(cmd) do { ncclResult_t r_ = (cmd); if (r_ != ncclSuccess) { \
  std::fprintf(stderr, "NCCL %s:%d: %s\n", __FILE__, __LINE__, ncclGetErrorString(r_)); std::abort(); } } while (0)

__global__ void ext_sleep_kernel(unsigned long long cycles) {
  const auto start = clock64();
  while (clock64() - start < cycles) {}
}

struct StragglarCtx {
  int phys_rank = 0, logical_rank = 0, num_ranks = 0, khz = 0;
  bool is_straggler = false;
  std::vector<int> logical_to_phys;
  ncclComm_t world_comm = nullptr, fast_comm = nullptr;
  float* d_tempbuf = nullptr;
  size_t temp_floats = 0;
};

static StragglarCtx g_ctx;

extern "C" {

int stragglar_unique_id_size() { return int(sizeof(ncclUniqueId)); }

void stragglar_get_unique_id(char* out_bytes) {
  ncclUniqueId id;
  EXT_NCCL(ncclGetUniqueId(&id));
  std::copy(reinterpret_cast<const char*>(&id),
            reinterpret_cast<const char*>(&id) + sizeof(id), out_bytes);
}

void stragglar_init(int phys_rank, int num_ranks, int phys_straggler, int device,
                    const char* world_id_bytes, const char* fast_id_bytes) {
  EXT_CUDA(cudaSetDevice(device));
  g_ctx.phys_rank = phys_rank;
  g_ctx.num_ranks = num_ranks;
  g_ctx.logical_to_phys.resize(num_ranks);
  std::iota(g_ctx.logical_to_phys.begin(), g_ctx.logical_to_phys.end(), 0);
  std::swap(g_ctx.logical_to_phys[phys_straggler], g_ctx.logical_to_phys[num_ranks - 1]);
  g_ctx.logical_rank = int(std::find(g_ctx.logical_to_phys.begin(), g_ctx.logical_to_phys.end(), phys_rank)
                           - g_ctx.logical_to_phys.begin());
  g_ctx.is_straggler = (g_ctx.logical_rank == num_ranks - 1);
  EXT_CUDA(cudaDeviceGetAttribute(&g_ctx.khz, cudaDevAttrClockRate, device));

  ncclUniqueId wid;
  std::copy(world_id_bytes, world_id_bytes + sizeof(wid), reinterpret_cast<char*>(&wid));
  EXT_NCCL(ncclCommInitRank(&g_ctx.world_comm, num_ranks, wid, phys_rank));

  if (!g_ctx.is_straggler) {
    ncclUniqueId fid;
    std::copy(fast_id_bytes, fast_id_bytes + sizeof(fid), reinterpret_cast<char*>(&fid));
    EXT_NCCL(ncclCommInitRank(&g_ctx.fast_comm, num_ranks - 1, fid, g_ctx.logical_rank));
  }
}

void stragglar_gpu_sleep(double delay_ms, void* stream_ptr) {
  if (delay_ms <= 0.0) return;
  auto cycles = static_cast<unsigned long long>(delay_ms * g_ctx.khz);
  ext_sleep_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(cycles);
  EXT_CUDA(cudaGetLastError());
}

void stragglar_nccl_allreduce(float* d_buf, size_t count, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  EXT_NCCL(ncclAllReduce(d_buf, d_buf, count, ncclFloat, ncclSum, g_ctx.world_comm, stream));
}

void stragglar_allreduce(float* d_buf, size_t count, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  size_t chunk = count / size_t(g_ctx.num_ranks - 1);
  if (chunk > g_ctx.temp_floats) {
    if (g_ctx.d_tempbuf) EXT_CUDA(cudaFree(g_ctx.d_tempbuf));
    EXT_CUDA(cudaMalloc(&g_ctx.d_tempbuf, chunk * sizeof(float)));
    g_ctx.temp_floats = chunk;
  }
  if (!g_ctx.is_straggler) {
    EXT_NCCL(ncclReduceScatter(d_buf, d_buf + size_t(g_ctx.logical_rank) * chunk, chunk,
                               ncclFloat, ncclSum, g_ctx.fast_comm, stream));
    EXT_CUDA(cudaStreamSynchronize(stream));
  }
  gen_stragglar_allreduce_mp(d_buf, g_ctx.d_tempbuf, stream, g_ctx.world_comm,
                             g_ctx.logical_rank, g_ctx.num_ranks,
                             g_ctx.logical_to_phys.data(), chunk);
  EXT_CUDA(cudaGetLastError());
}

void stragglar_destroy() {
  if (g_ctx.d_tempbuf) { cudaFree(g_ctx.d_tempbuf); g_ctx.d_tempbuf = nullptr; }
  if (g_ctx.fast_comm) { ncclCommDestroy(g_ctx.fast_comm); g_ctx.fast_comm = nullptr; }
  if (g_ctx.world_comm) { ncclCommDestroy(g_ctx.world_comm); g_ctx.world_comm = nullptr; }
}

}  // extern "C"
