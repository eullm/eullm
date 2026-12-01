"""All-reduce bandwidth between the GPUs of one or more nodes (Fast Lane, line B0).

Run by torchrun, one process per GPU (sbatch_allreduce_bench.slurm on 1, 2,
4 and 8 whole nodes of Leonardo). For each message size it times the
all-reduce of a bf16 tensor and prints, on rank 0, the algorithm bandwidth
(bytes / time) and the bus bandwidth (the same times 2(n-1)/n, what
nccl-tests calls busbw: comparable across GPU counts, and close to the link
speed when the network is the limit). Rows go to --out as JSON lines, so the
four node counts end in one file: the curve the report and the Large Scale
application ask for, measured rather than declared.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path


def bus_bandwidth(nbytes: int, seconds: float, world: int) -> tuple[float, float]:
    """(algorithm, bus) bandwidth in GB/s of an all-reduce of nbytes over world ranks."""
    alg = nbytes / seconds / 1e9
    return alg, alg * 2 * (world - 1) / world if world > 1 else alg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sizes-mb", default="1,16,64,256,1024",
                    help="message sizes in MiB, comma-separated")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True, help="JSONL, one row a size (appended)")
    a = ap.parse_args(argv)

    import torch
    import torch.distributed as dist

    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    nodes = int(os.environ.get("SLURM_NNODES", "1"))
    if rank == 0:
        print(f"[allreduce] {world} GPUs on {nodes} node(s), first {socket.gethostname()}",
              flush=True)
    rows = []
    for mb in (int(x) for x in a.sizes_mb.split(",") if x.strip()):
        n = mb * 2**20 // 2  # bf16 elements
        x = torch.ones(n, dtype=torch.bfloat16, device="cuda")
        for _ in range(a.warmup):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        dist.barrier()
        t = time.perf_counter()
        for _ in range(a.iters):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t) / a.iters
        alg, bus = bus_bandwidth(n * 2, dt, world)
        row = {"job": os.environ.get("SLURM_JOB_ID", ""), "nodes": nodes, "gpus": world,
               "mib": mb, "seconds": round(dt, 6), "algbw_gbs": round(alg, 2),
               "busbw_gbs": round(bus, 2)}
        rows.append(row)
        if rank == 0:
            print(f"[allreduce] {mb:>5} MiB: {dt * 1e3:9.2f} ms, algbw {alg:7.2f} GB/s, "
                  f"busbw {bus:7.2f} GB/s", flush=True)
        del x
    if rank == 0:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
