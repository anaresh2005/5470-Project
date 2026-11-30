// Entry point for multi-process code produced by the StragglAR code generator.
//
// Multi-process style (one MPI process per GPU, comms from ncclCommInitRank):
// works on a single node (4 GPUs) or across multiple nodes (8+ GPUs).
//
// How to call it:
//   - chunkSize = count / (numRanks - 1), where count is floats per GPU.
//     d_buffer holds (numRanks - 1) chunks; chunk c starts at d_buffer + c * chunkSize.
//   - d_tempbuf must hold at least chunkSize floats (scratch for "add" ops).
//   - logicalRank is this process's rank in the schedule (0..numRanks-1), where
//     numRanks - 1 is the straggler.
//   - logicalToPhys[r] gives the physical NCCL rank in `comm` corresponding to
//     logical schedule rank r.
//   - Before calling: non-straggler ranks (logicalRank < numRanks - 1) must
//     complete ReduceScatter on a sub-communicator ordered by logicalRank, and
//     the straggler (logicalRank == numRanks - 1) may have an injected delay
//     enqueued on `stream`.
//   - The function only enqueues work on `stream`. The caller synchronizes
//     `stream` and does all timing.
//   - On return (after sync), every rank's d_buffer holds the full AllReduce sum.

#pragma once

#include <cstddef>
#include <cuda_runtime.h>
#include <nccl.h>

void gen_stragglar_allreduce_mp(float* d_buffer, float* d_tempbuf,
                                cudaStream_t stream, ncclComm_t comm,
                                int logicalRank, int numRanks,
                                const int* logicalToPhys, size_t chunkSize);
