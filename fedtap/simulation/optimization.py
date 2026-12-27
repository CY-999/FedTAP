"""Local optimization and clean-root operations on the global model."""

from copy import deepcopy

import torch
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_, parameters_to_vector

from fedtap.benchmarks.attacks import align, poison_batch


@torch.no_grad()
def calibrate(model, root, device):
    """Use only the same held-out training root for global BN calibration."""
    model.train()
    layers = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    saved = [m.momentum for m in layers]
    for m in layers:
        m.reset_running_stats()
        m.momentum = None
    for x, _ in root:
        model(x.to(device))
    for m, value in zip(layers, saved):
        m.momentum = value
    model.eval()


def descent(model, root, device, lr):
    model.eval()
    model.zero_grad(set_to_none=True)
    for x, y in root:
        loss = F.cross_entropy(model(x.to(device)), y.to(device), reduction="sum")
        (loss / len(root.dataset)).backward()
    step = -lr * torch.cat([v.grad.detach().flatten() for v in model.parameters()])
    model.zero_grad(set_to_none=True)
    return step


def local_update(model, base, loader, cfg, device, fragment, previous, rng):
    local = deepcopy(model).train()
    active = fragment is not None
    params = cfg["attack_params"]
    lr = cfg["lr"] * (params.get("malicious_lr_factor", 1.0) if active else 1.0)
    optimizer = torch.optim.SGD(
        local.parameters(),
        lr=lr,
        momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"],
    )
    for _ in range(cfg["epochs"]):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if active and cfg["poison_ratio"] is not None:
                x, y = poison_batch(x, y, fragment, cfg, rng)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(local(x), y).backward()
            clip_grad_norm_(
                local.parameters(), cfg["grad_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            if active and cfg["attack"] == "lga":
                align(local, model, previous, params)
    with torch.no_grad():
        return parameters_to_vector(local.parameters()) - base
