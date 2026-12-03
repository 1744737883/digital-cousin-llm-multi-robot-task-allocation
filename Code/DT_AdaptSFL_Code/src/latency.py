from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass
class ClientAction:
    client_id: int
    active: bool
    executor: str
    cut: int
    edge_id: int


@dataclass
class WindowCost:
    round_latency_s: float
    migration_latency_s: float
    synchronization_latency_s: float
    aggregation_latency_s: float
    window_latency_s: float
    server_allocations_tflops: Dict[int, float]


def conditional_server_allocation(
    outside_delay_s: Sequence[float],
    server_work_tflops: Sequence[float],
    total_server_tflops: float,
    tol: float = 1e-8,
    max_iter: int = 200,
):
    if len(outside_delay_s) == 0:
        return 0.0, []
    lo = max(outside_delay_s) + 1e-12
    hi = max(
        outside_delay_s[i] + len(outside_delay_s) * server_work_tflops[i] / total_server_tflops
        for i in range(len(outside_delay_s))
    )
    def load(x):
        return sum(server_work_tflops[i] / max(x - outside_delay_s[i], 1e-12)
                   for i in range(len(outside_delay_s)))
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if load(mid) > total_server_tflops:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol:
            break
    x_star = hi
    allocations = [server_work_tflops[i] / max(x_star - outside_delay_s[i], 1e-12)
                   for i in range(len(outside_delay_s))]
    return x_star, allocations


def estimate_window_cost(
    actions: Sequence[ClientAction],
    config: dict,
    profile: dict,
    window_rounds: int,
    previous_actions: Dict[int, ClientAction] | None = None,
    force_refresh: bool = False,
) -> WindowCost:
    active = [a for a in actions if a.active]
    if not active:
        raise ValueError("At least one client must be active")
    previous_actions = previous_actions or {}
    batch = int(config["training"]["batch_size"])
    phys_cfg = config["resources"]
    net_cfg = config["network"]
    model_name = config["experiment"]["model"]
    model_profile = profile[model_name]
    edge_counts: Dict[int, int] = {}
    for action in active:
        if action.executor == "dt":
            edge_counts[action.edge_id] = edge_counts.get(action.edge_id, 0) + 1

    outside, server_work, client_ids = [], [], []
    sync_delays, migration_delays = [], []
    for action in active:
        cut = int(action.cut)
        cut_profile = model_profile["cuts"][str(cut)]
        prefix_flops = float(cut_profile["prefix_flops_per_sample"])
        suffix_flops = float(cut_profile["suffix_flops_per_sample"])
        activation_bytes = float(cut_profile["activation_bytes"])
        gradient_bytes = float(cut_profile["gradient_bytes"])
        if action.executor == "dt":
            edge_compute = float(phys_cfg["edge_server_tflops"])
            executor_rate = edge_compute / max(edge_counts[action.edge_id], 1)
            up_rate = float(net_cfg["edge_central_mbps"])
            down_rate = float(net_cfg["edge_central_mbps"])
            sync_rate = float(net_cfg["device_edge_mbps"])
            old = previous_actions.get(action.client_id)
            refresh = (force_refresh or bool(config["dt"]["refresh_each_window"])
                       or old is None or old.executor != "dt")
            sync = (float(config["dt"]["incremental_payload_mb"]) * 8.0 /
                    max(sync_rate, 1e-9)) if refresh else 0.0
        else:
            executor_rate = float(config["client_profiles"][str(action.client_id)]["compute_tflops"])
            up_rate = float(config["client_profiles"][str(action.client_id)]["uplink_mbps"])
            down_rate = float(net_cfg["device_downlink_mbps"])
            sync = 0.0
        # TFLOP/s and FLOP are used consistently; MB/Mbps gives seconds after *8.
        client_compute = batch * prefix_flops / max(executor_rate * 1e12, 1.0)
        uplink = batch * activation_bytes * 8.0 / max(up_rate * 1e6, 1.0)
        downlink = batch * gradient_bytes * 8.0 / max(down_rate * 1e6, 1.0)
        net = float(net_cfg["one_way_protocol_delay_ms"]) * 2.0 / 1000.0
        outside.append(client_compute + uplink + downlink + net)
        server_work.append(batch * suffix_flops / 1e12)
        client_ids.append(action.client_id)
        sync_delays.append(sync)

        old = previous_actions.get(action.client_id)
        if old is None or old.cut != action.cut or old.executor != action.executor:
            param_mb = float(cut_profile["prefix_parameter_mb"])
            mig_rate = up_rate if action.executor == "dt" else up_rate
            migration_delays.append(param_mb * 8.0 / max(mig_rate, 1e-9))
        else:
            migration_delays.append(0.0)

    round_latency, allocations = conditional_server_allocation(
        outside, server_work, float(phys_cfg["central_server_tflops"])
    )
    # Central prefix aggregation and executor parameter redistribution.
    max_prefix_mb = max(float(model_profile["cuts"][str(a.cut)]["prefix_parameter_mb"])
                         for a in active)
    aggregation = (
        2.0 * max_prefix_mb * 8.0 / max(float(net_cfg["device_downlink_mbps"]), 1e-9)
        + max_prefix_mb / max(float(net_cfg["aggregation_throughput_mb_s"]), 1e-9)
    )
    sync_latency = max(sync_delays, default=0.0)
    migration_latency = max(migration_delays, default=0.0)
    window_latency = migration_latency + sync_latency + window_rounds * round_latency + aggregation
    return WindowCost(
        round_latency_s=round_latency,
        migration_latency_s=migration_latency,
        synchronization_latency_s=sync_latency,
        aggregation_latency_s=aggregation,
        window_latency_s=window_latency,
        server_allocations_tflops={cid: float(v) for cid, v in zip(client_ids, allocations)},
    )


def convergence_residual(
    actions: Sequence[ClientAction], window_rounds: int, config: dict
) -> float:
    active = [a for a in actions if a.active]
    if not active:
        return math.inf
    total = sum(float(config["client_profiles"][str(a.client_id)]["num_samples"]) for a in active)
    weights = [float(config["client_profiles"][str(a.client_id)]["num_samples"]) / total
               for a in active]
    n_all = sum(float(v["num_samples"]) for v in config["client_profiles"].values())
    coverage = total / max(n_all, 1.0)
    beta = float(config["convergence"]["smoothness_beta"])
    eta = float(config["training"]["learning_rate"])
    nu2 = float(config["convergence"]["gradient_variance"])
    h = float(config["convergence"]["participation_bias_scale"]) * (1.0 - coverage) ** 2
    delta2 = float(config["dt"]["gradient_bias_bound"]) ** 2
    dt_bias = sum(w * (delta2 if a.executor == "dt" else 0.0) for w, a in zip(weights, active))
    cmax = max(a.cut for a in active)
    g_u2 = float(config["convergence"]["prefix_second_moment_by_cut"][str(cmax)])
    rho = (window_rounds - 1) * (2 * window_rounds - 1) / 6.0
    v = sum(w * w * nu2 for w in weights)
    return (beta * eta * v + 3.0 * beta * beta * eta * eta * rho * g_u2
            + 3.0 * h + 3.0 * dt_bias)
