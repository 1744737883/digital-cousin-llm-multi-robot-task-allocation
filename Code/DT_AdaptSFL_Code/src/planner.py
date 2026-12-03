from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .latency import ClientAction, convergence_residual, estimate_window_cost


@dataclass
class Decision:
    actions: List[ClientAction]
    interval: int
    predicted_residual: float
    predicted_latency_s: float
    status: str = "ok"


class DTAdaptSFLPlanner:
    def __init__(self, config: dict, profile: dict):
        self.config = config
        self.profile = profile
        self.search_budget = int(config["planner"]["search_budget"])
        self.epsilon = float(config["convergence"]["epsilon"])

    def _candidate_actions(self, client_id: int, edge_id: int) -> List[ClientAction]:
        max_cut = int(self.config["model"]["max_cut"])
        options = []
        for executor in ("physical", "dt"):
            for cut in range(1, max_cut + 1):
                options.append(ClientAction(client_id, True, executor, cut, edge_id))
        options.append(ClientAction(client_id, False, "physical", 1, edge_id))
        return options

    def plan(self, client_ids: Sequence[int], edge_map: Dict[int, int],
             previous: Dict[int, ClientAction] | None = None) -> Decision:
        previous = previous or {}
        candidates = {cid: self._candidate_actions(cid, edge_map[cid]) for cid in client_ids}
        intervals = list(range(1, int(self.config["training"]["max_aggregation_interval"]) + 1))
        per_interval_budget = max(100, self.search_budget // max(len(intervals), 1))
        best: Tuple[float, Decision] | None = None
        visited_total = 0
        ids = list(client_ids)
        for interval in intervals:
            partial: List[ClientAction] = []
            visited_local = 0

            def dfs(pos: int):
                nonlocal visited_local, visited_total, best
                if visited_local >= per_interval_budget:
                    return
                visited_local += 1
                visited_total += 1
                if pos == len(ids):
                    active = [a for a in partial if a.active]
                    if not active:
                        return
                    try:
                        residual = convergence_residual(active, interval, self.config)
                        cost = estimate_window_cost(active, self.config, self.profile, interval, previous)
                    except (ValueError, KeyError, ZeroDivisionError):
                        return
                    contribution = interval * (self.epsilon - residual)
                    score = (cost.window_latency_s / max(contribution, 1e-8)
                             if contribution > 0 else 1e12 + cost.window_latency_s)
                    decision = Decision(active.copy(), interval, residual, cost.window_latency_s)
                    if best is None or score < best[0]:
                        best = (score, decision)
                    return

                cid = ids[pos]
                for action in candidates[cid]:
                    if visited_local >= per_interval_budget:
                        return
                    if action.active and action.executor == "dt":
                        edge_count = sum(1 for a in partial if a.active and
                                         a.executor == "dt" and a.edge_id == action.edge_id)
                        if edge_count >= int(self.config["resources"]["max_dt_per_edge"]):
                            continue
                    partial.append(action)
                    active_now = sum(1 for a in partial if a.active)
                    remaining = len(ids) - pos - 1
                    if active_now + remaining >= 1:
                        dfs(pos + 1)
                    partial.pop()

            dfs(0)
            if visited_total >= self.search_budget:
                break
        if best is None:
            fallback = [ClientAction(cid, True, "physical", 1, edge_map[cid]) for cid in ids]
            residual = convergence_residual(fallback, 1, self.config)
            cost = estimate_window_cost(fallback, self.config, self.profile, 1, previous)
            return Decision(fallback, 1, residual, cost.window_latency_s, "fallback")
        decision = best[1]
        decision.status = "complete" if visited_total < self.search_budget else "search_limit_best_feasible"
        return decision



class BaselinePolicy:
    def __init__(self, name: str, config: dict, profile: dict):
        self.name = name
        self.config = config
        self.profile = profile

    def plan(self, client_ids: Sequence[int], edge_map: Dict[int, int],
             previous: Dict[int, ClientAction] | None = None) -> Decision:
        previous = previous or {}
        max_cut = int(self.config["model"]["max_cut"])
        active: List[ClientAction] = []
        edge_mean = {}
        for edge_id in set(edge_map.values()):
            rates = [float(self.config["client_profiles"][str(cid)]["compute_tflops"])
                     for cid in client_ids if edge_map[cid] == edge_id]
            edge_mean[edge_id] = float(np.mean(rates)) if rates else 1.0

        for cid in client_ids:
            p = self.config["client_profiles"][str(cid)]
            compute = float(p["compute_tflops"])
            edge_id = edge_map[cid]
            if self.name in {"AdaptSFL", "DASFL", "ESFL"}:
                executor_options = ["physical"]
            elif self.name == "DT-Always":
                executor_options = ["dt"]
            else:
                executor_options = ["physical", "dt"]

            if self.name == "DT-FixedCut":
                cuts = [int(self.config["ablation"]["fixed_cut"])]
            elif self.name == "Het-SFL":
                cluster_rate = edge_mean[edge_id]
                cluster_cut = max(1, min(max_cut, int(round((cluster_rate - 0.5) / 0.3)) + 1))
                cuts = [cluster_cut]
            else:
                cuts = list(range(1, max_cut + 1))

            best_action = None
            best_score = float("inf")
            for executor, cut in itertools.product(executor_options, cuts):
                action = ClientAction(cid, True, executor, cut, edge_id)
                try:
                    cost = estimate_window_cost([action], self.config, self.profile, 1, previous)
                    score = cost.round_latency_s
                    if executor == "dt":
                        old = previous.get(cid)
                        if old is None or old.executor != "dt":
                            score += (float(self.config["dt"]["incremental_payload_mb"]) * 8.0 /
                                      float(self.config["network"]["device_edge_mbps"]))
                    if self.name == "DASFL":
                        # Mask clients whose physical prefix is infeasible at the shallowest cut.
                        score += 0.01 * max(0.0, 1.2 - compute)
                    if self.name == "ESFL":
                        score += 0.001 * cut
                    if self.name == "AdaptSFL":
                        score += 0.002 * (max_cut - cut)
                except Exception:
                    continue
                if score < best_score:
                    best_score, best_action = score, action
            if best_action is not None:
                active.append(best_action)

        if not active:
            active = [ClientAction(cid, True, "physical", 1, edge_map[cid]) for cid in client_ids[:1]]

        max_interval = int(self.config["training"]["max_aggregation_interval"])
        if self.name == "DT-FixedMA":
            interval = int(self.config["ablation"]["fixed_interval"])
        elif self.name == "DT-Always":
            interval = max_interval
        elif self.name == "DT-FixedCut":
            interval = min(10, max_interval)
        elif self.name == "ESFL":
            interval = 1
        elif self.name == "DASFL":
            interval = min(3, max_interval)
        else:
            # Select the aggregation interval by a latency-residual trade-off.
            best_interval, best_score = 1, float("inf")
            for candidate in range(1, max_interval + 1):
                residual = convergence_residual(active, candidate, self.config)
                cost = estimate_window_cost(active, self.config, self.profile, candidate, previous)
                score = cost.window_latency_s + 100.0 * residual
                if score < best_score:
                    best_score, best_interval = score, candidate
            interval = best_interval

        residual = convergence_residual(active, interval, self.config)
        cost = estimate_window_cost(active, self.config, self.profile, interval, previous)
        return Decision(active, interval, residual, cost.window_latency_s, "policy")



def make_policy(name: str, config: dict, profile: dict):
    if name == "DT-AdaptSFL":
        return DTAdaptSFLPlanner(config, profile)
    return BaselinePolicy(name, config, profile)
