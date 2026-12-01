"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Queue-based autoscaler that accounts for arrival rate, backlog drain,
    in-flight starting workers, and cold-start-aware scale-down stabilization."""
    current = obs.ready + obs.starting
    cap = max(obs.capacity, 1e-6)

    prev_waiting = mem.get("prev_waiting", 0)
    prev_t = mem.get("prev_t", obs.t)
    dt = max(obs.t - prev_t, DECIDE_EVERY)
    mem["prev_waiting"] = obs.waiting
    mem["prev_t"] = obs.t

    # Estimate arrival rate from current served rate + queue growth rate.
    queue_growth_rate = max(0.0, (obs.waiting - prev_waiting) / dt)
    est_arrival_rate = obs.running + queue_growth_rate

    # Target draining existing backlog within one decision interval (5 s)
    # so waiting time stays close to the 2 s SLO without over-provisioning.
    drain_horizon = float(DECIDE_EVERY)
    backlog_rate = obs.waiting / drain_horizon

    # Total workers needed (includes both ready and starting workers, avoiding double-counting).
    desired = max(MIN_WORKERS, math.ceil((est_arrival_rate + backlog_rate) / cap))
    desired = min(MAX_WORKERS, desired)

    # Stabilization window on scale-down so we do not thrash and pay cold_s repeatedly.
    window = max(20.0, min(40.0, obs.cold_s))
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]

    if desired < current:
        if obs.waiting > 0:
            desired = current
        else:
            desired = max(d for _, d in hist)

    return desired


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
