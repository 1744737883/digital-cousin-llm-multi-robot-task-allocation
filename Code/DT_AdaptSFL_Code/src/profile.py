from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile

from .models import build_blocks, count_parameters


def _block_flops(module: nn.Module, x: torch.Tensor) -> tuple[float, torch.Tensor]:
    module = module.to(x.device)
    module.train()
    x = x.detach().requires_grad_(True)
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True, with_flops=True) as prof:
        out = module(x)
        out.float().mean().backward()
    flops = sum(float(getattr(event, "flops", 0) or 0) for event in prof.key_averages())
    return flops, out.detach()


def profile_model(model_name: str, num_classes: int, output_dir: str | Path,
                  device: str = "cpu", batch_size: int = 1) -> dict:
    device_obj = torch.device(device)
    blocks = build_blocks(model_name, num_classes).to(device_obj)
    x = torch.randn(batch_size, 3, 32, 32, device=device_obj)
    block_flops = []
    block_outputs = []
    block_param_bytes = []
    for block in blocks:
        flops, x = _block_flops(block, x)
        block_flops.append(max(flops / max(batch_size, 1), 1.0))
        block_outputs.append(int(x.numel() * x.element_size() / max(batch_size, 1)))
        block_param_bytes.append(int(count_parameters(block) * 4))
    total = sum(block_flops)
    prefix_params = []
    running = 0
    for value in block_param_bytes:
        running += value
        prefix_params.append(running)
    cuts: Dict[str, dict] = {}
    for cut in range(1, len(blocks)):
        cuts[str(cut)] = {
            "prefix_flops_per_sample": float(sum(block_flops[:cut])),
            "suffix_flops_per_sample": float(sum(block_flops[cut:])),
            "activation_bytes": int(block_outputs[cut - 1]),
            "gradient_bytes": int(block_outputs[cut - 1]),
            "prefix_parameter_mb": float(prefix_params[cut - 1] / (1024.0 * 1024.0)),
        }
    result = {
        "model": model_name,
        "num_classes": num_classes,
        "batch_size_for_profile": batch_size,
        "block_flops_per_sample": block_flops,
        "total_flops_per_sample": float(total),
        "cuts": cuts,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return result


def profile_all(output_path: str | Path, device: str = "cpu", batch_size: int = 1):
    results = {
        "vgg16": profile_model("vgg16", 10, Path(output_path).parent, device, batch_size),
        "resnet18": profile_model("resnet18", 100, Path(output_path).parent, device, batch_size),
    }
    Path(output_path).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
