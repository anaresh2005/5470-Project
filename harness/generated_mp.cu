// Checked wrapper around generated multi-process StragglAR code.
// Compile with -DGEN_MP_SOURCE='"../gen/gen_n8_mp.cu"' (or gen_n4_mp.cu).
#include "common.h"

namespace checked_mp {
inline ncclResult_t group_start() { auto r = ncclGroupStart(); NCCL(r); return r; }
inline ncclResult_t group_end() { auto r = ncclGroupEnd(); NCCL(r); return r; }
inline ncclResult_t send(const void* b, size_t n, ncclDataType_t t, int peer,
                         ncclComm_t c, cudaStream_t s) {
  auto r = ncclSend(b, n, t, peer, c, s); NCCL(r); return r;
}
inline ncclResult_t recv(void* b, size_t n, ncclDataType_t t, int peer,
                         ncclComm_t c, cudaStream_t s) {
  auto r = ncclRecv(b, n, t, peer, c, s); NCCL(r); return r;
}
}  // namespace checked_mp

#define ncclGroupStart checked_mp::group_start
#define ncclGroupEnd checked_mp::group_end
#define ncclSend checked_mp::send
#define ncclRecv checked_mp::recv

#ifndef GEN_MP_SOURCE
#define GEN_MP_SOURCE "../gen/gen_n8_mp.cu"
#endif

#include GEN_MP_SOURCE
