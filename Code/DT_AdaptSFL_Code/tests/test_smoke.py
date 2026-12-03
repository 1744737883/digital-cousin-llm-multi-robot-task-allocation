import torch
from torch.utils.data import DataLoader, TensorDataset

from src.latency import ClientAction, conditional_server_allocation
from src.models import build_blocks, forward_blocks
from src.training import SplitFederatedTrainer


def test_conditional_allocation():
    x, alloc = conditional_server_allocation([0.01, 0.02], [0.1, 0.2], 2.0)
    assert x > 0.02
    assert abs(sum(alloc) - 2.0) < 1e-4


def test_model_forward():
    blocks = build_blocks("resnet18", 10)
    x = torch.randn(2, 3, 32, 32)
    y = forward_blocks(blocks, x)
    assert y.shape == (2, 10)


def test_split_training_one_round():
    device = torch.device("cpu")
    trainer = SplitFederatedTrainer("resnet18", 10, 2, device, learning_rate=1e-4)
    x = torch.randn(16, 3, 32, 32)
    y = torch.randint(0, 10, (16,))
    loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=False)
    actions = [
        ClientAction(0, True, "physical", 1, 0),
        ClientAction(1, True, "dt", 2, 0),
    ]
    trainer.train_window(actions, 1, {0: loader, 1: loader}, {0: 16, 1: 16})
    model = trainer.full_model()
    assert model(torch.randn(2, 3, 32, 32)).shape == (2, 10)
