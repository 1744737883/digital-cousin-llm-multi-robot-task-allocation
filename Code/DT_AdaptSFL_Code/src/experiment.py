from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import client_loaders, load_cifar, make_partitions
from .latency import ClientAction, estimate_window_cost
from .models import build_blocks
from .planner import make_policy
from .profile import profile_model
from .training import SplitFederatedTrainer
from .utils import append_csv, load_json, save_json, seed_everything


TASKS = {
    "cifar10_iid_vgg16": {"dataset": "cifar10", "distribution": "iid", "model": "vgg16", "classes": 10, "target": 78.0},
    "cifar10_noniid_vgg16": {"dataset": "cifar10", "distribution": "noniid", "model": "vgg16", "classes": 10, "target": 72.0},
    "cifar100_noniid_resnet18": {"dataset": "cifar100", "distribution": "noniid", "model": "resnet18", "classes": 100, "target": 40.0},
}
METHODS = ["DT-AdaptSFL", "DASFL", "AdaptSFL", "Het-SFL", "ESFL", "DT-FixedMA", "DT-FixedCut", "DT-Always"]


def build_runtime_config(base: dict, task: dict, seed: int, n_clients: int) -> dict:
    cfg = json.loads(json.dumps(base))
    cfg["experiment"].update(task)
    cfg["experiment"]["seed"] = seed
    cfg["experiment"]["n_clients"] = n_clients
    cfg["model"]["max_cut"] = 5
    profiles = {}
    rng = np.random.default_rng(seed)
    for cid in range(n_clients):
        profiles[str(cid)] = {
            "compute_tflops": float(rng.uniform(*cfg["resources"]["physical_compute_range_tflops"])),
            "uplink_mbps": float(rng.uniform(*cfg["network"]["physical_uplink_range_mbps"])),
            "num_samples": 2500.0,
            "edge_id": int(cid % cfg["topology"]["edge_servers"]),
        }
    cfg["client_profiles"] = profiles
    return cfg


def get_profile(profile_path: Path, model_name: str, num_classes: int, device: torch.device):
    if profile_path.exists():
        all_profiles = load_json(profile_path)
        key = "vgg16" if model_name.lower() == "vgg16" else "resnet18"
        if key in all_profiles:
            return all_profiles
    result = {
        "vgg16": profile_model("vgg16", 10, profile_path.parent, "cpu", 1),
        "resnet18": profile_model("resnet18", 100, profile_path.parent, "cpu", 1),
    }
    save_json(profile_path, result)
    return result


def run_one(args, base_config, task_name, method, seed):
    task = TASKS[task_name]
    n_clients = args.clients
    cfg = build_runtime_config(base_config, task, seed, n_clients)
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train_set, test_set = load_cifar(task["dataset"], args.data_root, download=True)
    partitions = make_partitions(
        train_set, n_clients, task["distribution"], seed,
        alpha=float(cfg["data"]["dirichlet_alpha"]),
    )
    loaders = client_loaders(train_set, partitions, int(cfg["training"]["batch_size"]), args.workers)
    sample_counts = {cid: len(indices) for cid, indices in partitions.items()}
    for cid, count in sample_counts.items():
        cfg["client_profiles"][str(cid)]["num_samples"] = float(count)
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False, num_workers=args.workers)

    profile_path = Path(args.output_dir) / "profiles.json"
    profiles = get_profile(profile_path, task["model"], task["classes"], device)
    policy = make_policy(method, cfg, profiles)
    trainer = SplitFederatedTrainer(
        task["model"], task["classes"], n_clients, device,
        learning_rate=float(cfg["training"]["learning_rate"]),
        momentum=float(cfg["training"]["momentum"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
        proxy_noise_sigma=float(cfg["dt"]["input_perturbation_sigma"]),
    )
    edge_map = {cid: int(cfg["client_profiles"][str(cid)]["edge_id"]) for cid in range(n_clients)}
    previous: Dict[int, ClientAction] = {}
    elapsed = 0.0
    target_time = float("nan")
    rows = []
    round_index = 0
    while round_index < args.max_rounds and elapsed < args.max_time_s:
        decision = policy.plan(list(range(n_clients)), edge_map, previous)
        actions = decision.actions
        trainer.train_window(actions, decision.interval, loaders, sample_counts)
        cost = estimate_window_cost(actions, cfg, profiles, decision.interval, previous)
        elapsed += cost.window_latency_s
        round_index += decision.interval
        loss, accuracy = trainer.evaluate(test_loader)
        row = {
            "task": task_name,
            "method": method,
            "seed": seed,
            "round": round_index,
            "simulated_time_s": elapsed,
            "test_loss": loss,
            "test_accuracy_pct": accuracy,
            "target_accuracy_pct": task["target"],
            "window_interval": decision.interval,
            "active_clients": len(actions),
            "dt_clients": sum(a.executor == "dt" for a in actions),
            "max_cut": max(a.cut for a in actions),
            "predicted_residual": decision.predicted_residual,
            "planner_status": decision.status,
            "round_latency_s": cost.round_latency_s,
            "sync_latency_s": cost.synchronization_latency_s,
            "migration_latency_s": cost.migration_latency_s,
            "aggregation_latency_s": cost.aggregation_latency_s,
        }
        rows.append(row)
        if np.isnan(target_time) and accuracy >= task["target"]:
            target_time = elapsed
        previous = {a.client_id: a for a in actions}
        if accuracy >= task["target"]:
            break

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "training_log.csv"
    fields = list(rows[0].keys()) if rows else ["task", "method", "seed", "round", "simulated_time_s"]
    for row in rows:
        append_csv(log_path, row, fields)
    summary = {
        "task": task_name,
        "method": method,
        "seed": seed,
        "target_accuracy_pct": task["target"],
        "reached_target": bool(not np.isnan(target_time)),
        "time_to_target_s": None if np.isnan(target_time) else float(target_time),
        "final_round": int(round_index),
        "final_simulated_time_s": float(elapsed),
        "final_test_accuracy_pct": float(rows[-1]["test_accuracy_pct"]) if rows else None,
    }
    summary_path = output / "time_to_target.csv"
    append_csv(summary_path, summary, list(summary.keys()))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--output-dir", default="./outputs")
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument("--clients", type=int, default=20)
    parser.add_argument("--max-rounds", type=int, default=300)
    parser.add_argument("--max-time-s", type=float, default=4000.0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    base = load_json(args.config)
    summaries = []
    for task in args.tasks:
        if task not in TASKS:
            raise ValueError(f"Unknown task: {task}")
        for method in args.methods:
            if method not in METHODS:
                raise ValueError(f"Unknown method: {method}")
            for seed in args.seeds:
                summaries.append(run_one(args, base, task, method, seed))
    save_json(Path(args.output_dir) / "run_summary.json", summaries)


if __name__ == "__main__":
    main()
