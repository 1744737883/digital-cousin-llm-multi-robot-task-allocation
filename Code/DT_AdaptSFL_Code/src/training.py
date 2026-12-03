from __future__ import annotations

from copy import deepcopy
from typing import Dict, Iterable, List, Sequence

import torch
from torch import nn

from .latency import ClientAction
from .models import build_blocks, clone_blocks, forward_blocks


class SplitFederatedTrainer:
    def __init__(self, model_name: str, num_classes: int, n_clients: int,
                 device: torch.device, learning_rate: float = 5e-4,
                 momentum: float = 0.0, weight_decay: float = 0.0,
                 proxy_noise_sigma: float = 0.0):
        self.model_name = model_name
        self.num_classes = num_classes
        self.n_clients = n_clients
        self.device = device
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.proxy_noise_sigma = proxy_noise_sigma
        self.template = build_blocks(model_name, num_classes)
        self.cmax = 0
        self.prefixes: Dict[int, nn.ModuleList] = {}
        self.prefix_optimizers: Dict[int, torch.optim.Optimizer] = {}
        self.shared_suffix = nn.ModuleList()
        self.shared_optimizer = None
        self._reconfigure(1)

    def _optimizer(self, module: nn.Module):
        return torch.optim.SGD(
            module.parameters(), lr=self.learning_rate,
            momentum=self.momentum, weight_decay=self.weight_decay,
        )

    def _assemble_full_blocks(self) -> nn.ModuleList:
        if not self.prefixes:
            return clone_blocks(self.template)
        prefix_items = list(self.prefixes.items())
        ref = prefix_items[0][1]
        avg_prefix = clone_blocks(ref)
        with torch.no_grad():
            for key, p in avg_prefix.named_parameters():
                vals = [dict(m.named_parameters())[key].detach() for _, m in prefix_items]
                p.copy_(torch.stack(vals, dim=0).mean(dim=0))
            for key, b in avg_prefix.named_buffers():
                vals = [dict(m.named_buffers())[key].detach() for _, m in prefix_items]
                if vals and vals[0].dtype.is_floating_point:
                    b.copy_(torch.stack(vals, dim=0).mean(dim=0))
                elif vals:
                    b.copy_(vals[0])
        full = clone_blocks(avg_prefix)
        full.extend(clone_blocks(self.shared_suffix))
        return full

    def _reconfigure(self, new_cmax: int):
        total_blocks = len(self.template)
        new_cmax = max(1, min(int(new_cmax), total_blocks - 1))
        if self.cmax == new_cmax and self.shared_suffix:
            return
        full = self._assemble_full_blocks()
        self.cmax = new_cmax
        base_prefix = clone_blocks(list(full)[:new_cmax])
        self.shared_suffix = clone_blocks(list(full)[new_cmax:]).to(self.device)
        self.shared_suffix.train()
        self.prefixes = {
            i: clone_blocks(base_prefix).to(self.device) for i in range(self.n_clients)
        }
        self.prefix_optimizers = {i: self._optimizer(m) for i, m in self.prefixes.items()}
        self.shared_optimizer = self._optimizer(self.shared_suffix)

    def _ensure_prefix(self, client_id: int):
        if client_id not in self.prefixes:
            self.prefixes[client_id] = clone_blocks(list(self._assemble_full_blocks())[:self.cmax]).to(self.device)
            self.prefix_optimizers[client_id] = self._optimizer(self.prefixes[client_id])

    def _forward_split(self, prefix: nn.ModuleList, x: torch.Tensor, cut: int):
        x_client = x
        for block in list(prefix)[:cut]:
            x_client = block(x_client)
        cut_leaf = x_client.detach().requires_grad_(True)
        server_value = cut_leaf
        for block in list(prefix)[cut:]:
            server_value = block(server_value)
        logits = forward_blocks(self.shared_suffix, server_value)
        return logits, x_client, cut_leaf

    def train_window(self, actions: Sequence[ClientAction], window_rounds: int,
                     loaders: Dict[int, Iterable], sample_counts: Dict[int, int]):
        active = [a for a in actions if a.active]
        if not active:
            raise ValueError("At least one active client is required")
        cmax = max(a.cut for a in active)
        self._reconfigure(cmax)
        for action in active:
            self._ensure_prefix(action.client_id)
        total_samples = sum(sample_counts[a.client_id] for a in active)
        weights = {a.client_id: sample_counts[a.client_id] / total_samples for a in active}
        iterators = {cid: iter(loader) for cid, loader in loaders.items()}
        criterion = nn.CrossEntropyLoss()
        shared_params = list(self.shared_suffix.parameters())

        for _ in range(window_rounds):
            shared_grad_sum = [torch.zeros_like(p, device=self.device) for p in shared_params]
            for action in active:
                cid = action.client_id
                try:
                    x, y = next(iterators[cid])
                except StopIteration:
                    iterators[cid] = iter(loaders[cid])
                    x, y = next(iterators[cid])
                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                if action.executor == "dt" and self.proxy_noise_sigma > 0:
                    x = x + torch.randn_like(x) * self.proxy_noise_sigma
                    x = torch.clamp(x, -3.0, 3.0)

                prefix = self.prefixes[cid]
                prefix.train()
                self.shared_suffix.train()
                local_opt = self.prefix_optimizers[cid]
                local_opt.zero_grad(set_to_none=True)
                for p in shared_params:
                    p.grad = None
                logits, client_output, cut_leaf = self._forward_split(prefix, x, action.cut)
                loss = criterion(logits, y)
                loss.backward()
                cut_grad = cut_leaf.grad
                if cut_grad is not None:
                    client_output.backward(cut_grad)
                for idx, p in enumerate(shared_params):
                    if p.grad is not None:
                        shared_grad_sum[idx].add_(p.grad.detach(), alpha=weights[cid])
                local_opt.step()

            self.shared_optimizer.zero_grad(set_to_none=True)
            for p, grad in zip(shared_params, shared_grad_sum):
                p.grad = grad
            self.shared_optimizer.step()

        self._aggregate_prefixes(active, sample_counts)

    def _aggregate_prefixes(self, active: Sequence[ClientAction], sample_counts: Dict[int, int]):
        ids = [a.client_id for a in active]
        total = sum(sample_counts[i] for i in ids)
        state_dicts = [self.prefixes[i].state_dict() for i in ids]
        averaged = {}
        for key in state_dicts[0]:
            first = state_dicts[0][key]
            if first.dtype.is_floating_point:
                value = sum(state_dicts[j][key] * (sample_counts[ids[j]] / total)
                            for j in range(len(ids)))
            else:
                value = first.clone()
            averaged[key] = value
        for cid in self.prefixes:
            self.prefixes[cid].load_state_dict(averaged)

    def full_model(self) -> nn.Sequential:
        full_blocks = self._assemble_full_blocks()
        model = nn.Sequential(*list(full_blocks)).to(self.device)
        model.eval()
        return model

    @torch.no_grad()
    def evaluate(self, test_loader) -> tuple[float, float]:
        model = self.full_model()
        criterion = nn.CrossEntropyLoss(reduction="sum")
        loss_sum, correct, total = 0.0, 0, 0
        for x, y in test_loader:
            x, y = x.to(self.device), y.to(self.device)
            logits = model(x)
            loss_sum += float(criterion(logits, y).item())
            correct += int((logits.argmax(1) == y).sum().item())
            total += int(y.numel())
        return loss_sum / max(total, 1), 100.0 * correct / max(total, 1)

    def state_dict(self):
        return {
            "cmax": self.cmax,
            "prefixes": {str(k): v.state_dict() for k, v in self.prefixes.items()},
            "shared_suffix": self.shared_suffix.state_dict(),
        }
