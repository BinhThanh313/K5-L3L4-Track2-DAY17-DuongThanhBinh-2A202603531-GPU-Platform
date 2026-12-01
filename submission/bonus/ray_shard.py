"""Bonus (+1): Rewrite Section 2 stage 5 sharding using local Ray and compare
against multiprocessing (spawn) in lab/s2/distdata.py.

Run from repo root:
    python submission/bonus/ray_shard.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RAY_AUTH_MODE", "disabled")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ray

from lab.s2.distdata import parcels, run as run_mp
from lab.s2.shard import shard_key, shard_of
from lab.s2.workloads import w2_checksum


@ray.remote
def _ray_worker(rank: int, n: int, ids: list[str]) -> tuple[int, list[str], float]:
    t0 = time.perf_counter()
    mine = [p for p in ids if shard_of(shard_key(p), n) == rank]
    for p in mine:
        w2_checksum(len(p), blocks=1)
    return rank, mine, time.perf_counter() - t0


def _run_ray_once(ids_ref, n: int) -> dict:
    t0 = time.perf_counter()
    got = ray.get([_ray_worker.remote(r, n, ids_ref) for r in range(n)])
    wall = time.perf_counter() - t0
    seen: dict[str, int] = {}
    for _, mine, _ in got:
        for p in mine:
            seen[p] = seen.get(p, 0) + 1
    counts = {r: len(m) for r, m, _ in got}
    secs = {r: round(s, 4) for r, _, s in got}
    return {
        "n": n,
        "total": len(seen),
        "processed_once": sum(1 for v in seen.values() if v == 1),
        "duplicates": sum(1 for v in seen.values() if v > 1),
        "missing": 6000 - len(seen),
        "per_worker": counts,
        "per_worker_s": secs,
        "wall_s": round(wall, 4),
        "imbalance": round(max(counts.values()) / (6000 / n), 4),
    }


def main() -> None:
    n = 4
    mp_res = run_mp(n)
    print(f"[multiprocessing spawn] wall={mp_res['wall_s']:.3f}s  "
          f"once={mp_res['processed_once']}  imbalance={mp_res['imbalance']:.2f}x")

    t_init0 = time.perf_counter()
    ray.init(num_cpus=n, ignore_reinit_error=True, log_to_driver=False, include_dashboard=False)
    ray_init_s = time.perf_counter() - t_init0

    ids = parcels()
    ids_ref = ray.put(ids)  # stored once in Plasma shared-memory object store
    ray_cold = _run_ray_once(ids_ref, n)
    ray_warm = _run_ray_once(ids_ref, n)
    ray.shutdown()

    print(f"[ray init]              init={ray_init_s:.3f}s")
    print(f"[ray cold task]         wall={ray_cold['wall_s']:.3f}s  "
          f"once={ray_cold['processed_once']}  imbalance={ray_cold['imbalance']:.2f}x")
    print(f"[ray warm task]         wall={ray_warm['wall_s']:.3f}s  "
          f"once={ray_warm['processed_once']}  imbalance={ray_warm['imbalance']:.2f}x")

    out = {
        "ray_version": ray.__version__,
        "mp_spawn": {
            "wall_s": round(mp_res["wall_s"], 4),
            "processed_once": mp_res["processed_once"],
            "duplicates": mp_res["duplicates"],
            "missing": mp_res["missing"],
            "imbalance": round(mp_res["imbalance"], 4),
            "per_worker": mp_res["per_worker"],
        },
        "ray_init_s": round(ray_init_s, 4),
        "ray_cold_run": ray_cold,
        "ray_warm_run": ray_warm,
    }
    out_path = Path("results/bonus/ray_shard.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
