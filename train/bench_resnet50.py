"""Item 5: ResNet-50 multi-GPU training benchmark (stock NCCL vs. compiled StragglAR).

Runs identical ResNet-50 forward + backward + gradient-sync + SGD steps across
8 GPUs (2 Perlmutter nodes), injecting a straggler stall on one rank's backward
pass. Uses a single flattened float32 gradient buffer synced via libstragglar_mp8.so.
"""
import argparse
import ctypes
import os
import time
from statistics import median

import torch
import torch.distributed as dist
import torch.nn as nn
import torchvision.models as models


def load_lib(path):
    lib = ctypes.CDLL(path)
    lib.stragglar_unique_id_size.restype = ctypes.c_int
    lib.stragglar_get_unique_id.argtypes = [ctypes.c_char_p]
    lib.stragglar_init.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_char_p,
    ]
    lib.stragglar_gpu_sleep.argtypes = [ctypes.c_double, ctypes.c_void_p]
    lib.stragglar_nccl_allreduce.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.stragglar_allreduce.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    return lib


def build_model(name):
    builders = {
        "resnet50": models.resnet50,
        "resnet152": models.resnet152,
        "vit_b_16": models.vit_b_16,
        "vit_l_16": models.vit_l_16,
        "convnext_large": models.convnext_large,
    }
    if name not in builders:
        raise ValueError(f"unknown model {name!r} (choose from {', '.join(builders)})")
    return builders[name](weights=None).cuda()


def run_benchmark(lib, model_name, alg, rank, world_size, slow_rank, batch_size, steps, warmups, delay_ms, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    model = build_model(model_name)
    # Broadcast initial weights from rank 0 so all ranks & both algorithms start identically.
    for p in model.parameters():
        cpu_p = p.detach().cpu()
        dist.broadcast(cpu_p, src=0)
        p.data.copy_(cpu_p.cuda())

    params = [p for p in model.parameters() if p.requires_grad]
    total_elems = sum(p.numel() for p in params)
    pad = (world_size - 1 - (total_elems % (world_size - 1))) % (world_size - 1)
    grad_buf = torch.zeros(total_elems + pad, dtype=torch.float32, device="cuda")

    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    crit = nn.CrossEntropyLoss()
    stream = torch.cuda.Stream()
    stream_ptr = ctypes.c_void_p(stream.cuda_stream)

    # Deterministic per-rank synthetic ImageNet-sized batch (224x224x3).
    gen = torch.Generator(device="cuda").manual_seed(seed + rank)
    x = torch.randn(batch_size, 3, 224, 224, device="cuda", generator=gen)
    y = torch.randint(0, 1000, (batch_size,), device="cuda", generator=gen)

    step_times, losses = [], []
    sync_fn = lib.stragglar_nccl_allreduce if alg == "nccl" else lib.stragglar_allreduce

    for step in range(warmups + steps):
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()

        with torch.cuda.stream(stream):
            opt.zero_grad(set_to_none=False)
            loss = crit(model(x), y)
            loss.backward()

            if rank == slow_rank and delay_ms > 0:
                lib.stragglar_gpu_sleep(delay_ms, stream_ptr)

            # Pack gradients -> AllReduce -> unpack.
            off = 0
            for p in params:
                n = p.numel()
                grad_buf[off : off + n].copy_(p.grad.view(-1))
                off += n
            if pad:
                grad_buf[total_elems:].zero_()

            sync_fn(ctypes.c_void_p(grad_buf.data_ptr()), total_elems + pad, stream_ptr)
            grad_buf.mul_(1.0 / world_size)

            off = 0
            for p in params:
                n = p.numel()
                p.grad.view(-1).copy_(grad_buf[off : off + n])
                off += n

            opt.step()
        stream.synchronize()
        local_ms = (time.perf_counter() - t0) * 1000.0
        t_tensor = torch.tensor([local_ms], dtype=torch.float64)
        dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX)
        max_ms = float(t_tensor.item())

        if step >= warmups:
            step_times.append(max_ms)
            losses.append(float(loss.item()))
            if rank == 0:
                print(f"STEP,{alg},{step - warmups},{batch_size},{delay_ms:g},{max_ms:.4f},{loss.item():.6f}", flush=True)

    return step_times, losses, total_elems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="build/libstragglar_mp8.so")
    ap.add_argument("--model", default="vit_b_16")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--warmups", type=int, default=5)
    ap.add_argument("--delay-ms", type=float, default=30.0)
    ap.add_argument("--slow-rank", type=int, default=7)
    ap.add_argument("--seed", type=int, default=5470)
    args = ap.parse_args()

    rank = int(os.environ["SLURM_PROCID"])
    world_size = int(os.environ["SLURM_NTASKS"])
    local_rank = int(os.environ["SLURM_LOCALID"])
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    dist.init_process_group(backend="gloo")
    n_dev = torch.cuda.device_count()
    device = n_dev - 1 - (local_rank % n_dev)
    torch.cuda.set_device(device)

    lib = load_lib(args.lib)
    id_sz = lib.stragglar_unique_id_size()
    wid_buf = ctypes.create_string_buffer(id_sz)
    fid_buf = ctypes.create_string_buffer(id_sz)

    if rank == 0:
        lib.stragglar_get_unique_id(wid_buf)
    w_t = torch.tensor(list(wid_buf.raw), dtype=torch.uint8)
    dist.broadcast(w_t, src=0)
    wid_buf = ctypes.create_string_buffer(bytes(w_t.tolist()), id_sz)

    fast_ranks = [r for r in range(world_size) if r != args.slow_rank]
    fast_group = dist.new_group(ranks=fast_ranks)
    if rank != args.slow_rank:
        if rank == fast_ranks[0]:
            lib.stragglar_get_unique_id(fid_buf)
        f_t = torch.tensor(list(fid_buf.raw), dtype=torch.uint8)
        dist.broadcast(f_t, src=fast_ranks[0], group=fast_group)
        fid_buf = ctypes.create_string_buffer(bytes(f_t.tolist()), id_sz)

    lib.stragglar_init(rank, world_size, args.slow_rank, device, wid_buf, fid_buf)

    if rank == 0:
        print("kind,algorithm,step,batch_per_gpu,delay_ms,step_ms,loss", flush=True)

    nccl_ms, nccl_loss, n_params = run_benchmark(
        lib, args.model, "nccl", rank, world_size, args.slow_rank, args.batch_size, args.steps, args.warmups, args.delay_ms, args.seed
    )
    strag_ms, strag_loss, _ = run_benchmark(
        lib, args.model, "stragglar", rank, world_size, args.slow_rank, args.batch_size, args.steps, args.warmups, args.delay_ms, args.seed
    )

    if rank == 0:
        m_nccl, m_strag = median(nccl_ms), median(strag_ms)
        max_loss_diff = max(abs(a - b) for a, b in zip(nccl_loss, strag_loss))
        global_bs = args.batch_size * world_size
        print(f"SUMMARY,{args.model},params={n_params},grad_mib={n_params*4/2**20:.2f},delay_ms={args.delay_ms:g},"
              f"nccl_ms={m_nccl:.3f},stragglar_ms={m_strag:.3f},speedup={m_nccl/m_strag:.4f},"
              f"nccl_img_s={global_bs/(m_nccl/1e3):.1f},stragglar_img_s={global_bs/(m_strag/1e3):.1f},"
              f"max_loss_diff={max_loss_diff:.3e}", flush=True)

    lib.stragglar_destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
