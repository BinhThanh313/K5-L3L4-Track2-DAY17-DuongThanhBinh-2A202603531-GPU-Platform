"""Bonus (+2): torch.distributed (gloo backend on CPU) all-reduce vs Ring formula.

Measures:
  1. Point-to-point loopback bandwidth B (N=2, send/recv).
  2. dist.all_reduce latency for N in {2, 4} and tensor sizes S in {8, 32, 64} MB.
  3. Compares measured time against theoretical ring all-reduce:
         T_ring = 2 * (N - 1) / N * (S / B)

Run from repo root:
    python submission/bonus/gloo_allreduce.py
"""
from __future__ import annotations

import json
import os
import socket
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

SIZES_MB = [8, 32, 64]
WARMUP = 3
ITERS = 10


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker_p2p(rank: int, world_size: int, port: int, out_q) -> None:
    os.environ["USE_LIBUV"] = "0"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    size_mb = 32
    n_elems = (size_mb * 1024 * 1024) // 4
    buf = torch.ones(n_elems, dtype=torch.float32)

    # Ping-pong send/recv so both ranks synchronize each iteration
    times = []
    for i in range(WARMUP + ITERS):
        dist.barrier()
        t0 = time.perf_counter()
        if rank == 0:
            dist.send(buf, dst=1)
            dist.recv(buf, src=1)
        else:
            dist.recv(buf, src=0)
            dist.send(buf, dst=0)
        dt = (time.perf_counter() - t0) / 2.0  # one-way transfer time
        if i >= WARMUP:
            times.append(dt)

    if rank == 0:
        med_s = statistics.median(times)
        bw_mb_s = size_mb / med_s
        out_q.put({"size_mb": size_mb, "one_way_ms": med_s * 1000, "bw_mb_s": bw_mb_s})
    dist.destroy_process_group()


def _worker_allreduce(rank: int, world_size: int, port: int, out_q) -> None:
    os.environ["USE_LIBUV"] = "0"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    results = []
    for size_mb in SIZES_MB:
        n_elems = (size_mb * 1024 * 1024) // 4
        t = torch.full((n_elems,), float(rank + 1), dtype=torch.float32)
        times = []
        for i in range(WARMUP + ITERS):
            t.fill_(float(rank + 1))
            dist.barrier()
            t0 = time.perf_counter()
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            dt = time.perf_counter() - t0
            if i >= WARMUP:
                times.append(dt)
        expected = sum(range(1, world_size + 1))
        ok = abs(t[0].item() - expected) < 1e-3
        if rank == 0:
            results.append({
                "world_size": world_size,
                "size_mb": size_mb,
                "median_ms": statistics.median(times) * 1000,
                "min_ms": min(times) * 1000,
                "correct": ok,
            })
    if rank == 0:
        out_q.put(results)
    dist.destroy_process_group()


def main() -> None:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()

    # 1. Measure loopback P2P bandwidth B
    p2p_port = _free_port()
    mp.spawn(_worker_p2p, args=(2, p2p_port, q), nprocs=2, join=True)
    p2p = q.get()
    bw = p2p["bw_mb_s"]
    print(f"P2P loopback bandwidth B (32 MB): {bw:.1f} MB/s (one-way {p2p['one_way_ms']:.2f} ms)")

    # 2. Measure all-reduce for N=2 and N=4
    rows = []
    for n in (2, 4):
        port = _free_port()
        mp.spawn(_worker_allreduce, args=(n, port, q), nprocs=n, join=True)
        for r in q.get():
            ring_ms = (2.0 * (n - 1) / n) * (r["size_mb"] / bw) * 1000.0
            r["ring_formula_ms"] = round(ring_ms, 2)
            r["ratio_measured_over_ring"] = round(r["median_ms"] / ring_ms, 2)
            r["median_ms"] = round(r["median_ms"], 2)
            r["min_ms"] = round(r["min_ms"], 2)
            rows.append(r)
            print(f"  N={n}  S={r['size_mb']:2d} MB  measured={r['median_ms']:6.2f} ms  "
                  f"ring_formula={ring_ms:6.2f} ms  ratio={r['ratio_measured_over_ring']:.2f}x  ok={r['correct']}")

    out_path = Path("results/bonus/gloo_allreduce.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"p2p": p2p, "allreduce": rows}, indent=2), encoding="utf-8")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
