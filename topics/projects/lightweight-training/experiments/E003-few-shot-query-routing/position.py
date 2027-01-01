"""E003 pilot position interventions for the 16-by-16 inspection grid."""

import math

import torch
from torch import nn


_SIDE = 16
_WIDTH = 3584


def _coordinates(indices):
    if indices.ndim != 1 or indices.dtype != torch.long:
        raise ValueError("expected one-dimensional long indices in original grid order")
    return torch.stack((indices // _SIDE, indices % _SIDE), dim=-1)


class P2(nn.Module):
    """Add a gated Fourier coordinate hint after the inspection Adapter."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(16, _WIDTH, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.projection.weight)
        self.alpha = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        self.register_buffer(
            "frequencies", math.pi * torch.tensor([1, 2, 4, 8], dtype=torch.float32),
            persistent=False,
        )

    def forward(self, adapted, indices):
        if adapted.shape != (len(indices), _WIDTH) or adapted.dtype != torch.bfloat16:
            raise ValueError("expected adapted BF16 vectors [K,3584]")
        coordinates = _coordinates(indices)
        with torch.autocast(device_type=adapted.device.type, enabled=False):
            phases = coordinates.float().unsqueeze(-1) * (self.frequencies / (_SIDE - 1))
            features = torch.stack((phases.sin(), phases.cos()), dim=-1).flatten(1)
            hint = self.alpha * self.projection(features)
            return (adapted.float() + hint).to(torch.bfloat16)


def intervene(positions, query_start, indices, mode):
    """Return an independent Host.pack position tensor after the chosen intervention."""
    if positions.ndim != 2 or positions.size(0) != 3:
        raise ValueError("expected Host.pack positions [3, sequence_length]")
    if not 0 < query_start < positions.size(1) or query_start + len(indices) >= positions.size(1):
        raise ValueError("expected inspection visual span bounded by image start and end markers")
    changed = positions.clone()
    if mode == "p0":
        return changed
    if mode == "shift":
        changed[:, query_start - 1:] += 2
        return changed
    if mode == "scale":
        local = _coordinates(indices).T
        scaled = (6 * local + 19) // 8  # floor(0.75 * (x - 7.5) + 8)
        changed[1:, query_start:query_start + len(indices)] += scaled - local
        return changed
    raise ValueError(f"unknown position intervention {mode!r}")
