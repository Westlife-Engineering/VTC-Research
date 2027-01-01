"""E003 position interventions for the fixed 16-by-16 inspection grid."""

from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F

import position


_SIDE = position._SIDE
_WIDTH = position._WIDTH


def _permutation(indices, seed, *, labels=None):
    """Draw uniformly conditional on no assignment retaining its original position label."""
    n = len(indices)
    if n < 2:
        raise ValueError("a derangement needs at least two selected cells")
    if labels is None:
        labels = torch.arange(n)
    else:
        labels = labels.detach().cpu()
        if labels.shape != (n,) or int(labels.unique(return_counts=True)[1].max()) * 2 > n:
            raise ValueError("cannot derange this coordinate multiset")
    generator = torch.Generator().manual_seed(seed)
    for _ in range(4096):
        order = torch.randperm(n, generator=generator)
        if bool((labels[order] != labels).all()):
            return order.to(indices.device)
    raise RuntimeError("could not draw a valid coordinate derangement")


def intervene(positions, query_start, indices, mode, *, seed=42):
    """Edit only packed coordinates, using the original inspection token indices."""
    if mode in ("p0", "shift", "scale"):
        return position.intervene(positions, query_start, indices, mode)
    if mode == "scale_shuffle":
        changed = position.intervene(positions, query_start, indices, "scale")
        visual = changed[1:, query_start:query_start + len(indices)]
        # Spatial coordinates may collide after scaling. Reject permutations that
        # exchange two distinct indices carrying the very same scaled coordinates.
        labels = visual[0] * 1024 + visual[1]
        visual.copy_(visual.index_select(1, _permutation(indices, seed, labels=labels)))
        return changed

    changed = position.intervene(positions, query_start, indices, "p0")
    end = query_start + len(indices)
    if mode == "shift26":
        changed[:, query_start - 1:] += 26
    elif mode == "text_shift":
        changed[:, end + 1:] += 2
    elif mode == "global_shift":
        changed += 2
    else:
        raise ValueError(f"unknown position intervention {mode!r}")
    return changed


def collision_stats(positions, query_start, count):
    """Count cells sharing a coordinate and excess cells beyond unique coordinates."""
    if count <= 0:
        raise ValueError("expected a nonempty inspection span")
    query = positions[1:, query_start:query_start + count].T
    _, multiplicities = query.unique(dim=0, return_counts=True)
    duplicate = count - len(multiplicities)
    shared = int(multiplicities[multiplicities > 1].sum().item())
    return dict(cells=count, duplicate=duplicate, shared=shared,
                duplicate_fraction=duplicate / count, shared_fraction=shared / count)


def _fourier(coordinates, frequencies):
    phases = coordinates.float().unsqueeze(-1) * (frequencies / (_SIDE - 1))
    return torch.stack((phases.sin(), phases.cos()), dim=-1).flatten(1)


def _frequencies():
    return math.pi * torch.tensor([1, 2, 4, 8], dtype=torch.float32)


def _conditions(indices, coordinates):
    """Normalized offset from the selected centroid and occupancy of valid neighbors."""
    locations = coordinates.float() / (_SIDE - 1)
    deviation = locations - locations.mean(dim=0, keepdim=True)
    directions = coordinates.new_tensor([
        [-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1],
    ])
    neighbors = coordinates[:, None, :] + directions
    valid = ((neighbors >= 0) & (neighbors < _SIDE)).all(dim=-1)
    neighbors = neighbors.clamp(0, _SIDE - 1)
    flat = neighbors[..., 0] * _SIDE + neighbors[..., 1]
    selected = torch.zeros(_SIDE * _SIDE, dtype=torch.bool, device=indices.device)
    selected[indices] = True
    occupancy = (selected[flat] & valid).sum(dim=1) / valid.sum(dim=1)
    return torch.cat((deviation, occupancy[:, None]), dim=1)


def _dynamic_features(indices, frequencies, mode, seed):
    coordinates = position._coordinates(indices)
    base = _fourier(coordinates, frequencies)
    if mode == "coords":
        conditions = base.new_zeros((len(indices), 3))
    else:
        conditions = _conditions(indices, coordinates)
        if mode == "shuffled_dynamic":
            conditions = conditions.index_select(0, _permutation(indices, seed))
    return torch.cat((base, conditions), dim=1)


def _finish_hint(adapted, hint, indices, output_mode, strength, seed, return_hint):
    if output_mode == "zero":
        hint = torch.zeros_like(hint)
    elif output_mode == "shuffled":
        hint = hint.index_select(0, _permutation(indices, seed))
    elif output_mode == "mean":
        hint = hint.mean(dim=0, keepdim=True).expand_as(hint)
    elif output_mode == "random":
        generator = torch.Generator(device=adapted.device).manual_seed(seed)
        direction = torch.randn(hint.shape, device=adapted.device, dtype=torch.float32,
                                generator=generator)
        hint = F.normalize(direction, dim=1) * torch.linalg.vector_norm(hint, dim=1, keepdim=True)
    elif output_mode != "normal":
        raise ValueError(f"unknown output control {output_mode!r}")
    hint = strength * hint
    result = (adapted.float() + hint).to(torch.bfloat16)
    return (result, hint) if return_hint else result


def _validate_adapted(adapted, indices):
    if adapted.shape != (len(indices), _WIDTH) or adapted.dtype != torch.bfloat16:
        raise ValueError("expected adapted BF16 vectors [K,3584]")


def hint_ratios(adapted, hint):
    """Per-cell FP32 hint norm divided by the pre-hint feature norm."""
    magnitude = torch.linalg.vector_norm(hint.float(), dim=1)
    reference = torch.linalg.vector_norm(adapted.float(), dim=1)
    return magnitude / reference.clamp_min(torch.finfo(torch.float32).tiny)


class P2(position.P2):
    """P2 with equal-parameter inputs and post-fit output controls."""

    def __init__(self, input_mode="coords"):
        super().__init__()
        if input_mode not in ("coords", "constant", "shuffled"):
            raise ValueError(f"unknown P2 input {input_mode!r}")
        self.input_mode = input_mode

    def forward(self, adapted, indices, *, output_mode="normal", strength=1.0, seed=42,
                return_hint=False):
        _validate_adapted(adapted, indices)
        coordinates = position._coordinates(indices)
        with torch.autocast(device_type=adapted.device.type, enabled=False):
            features = _fourier(coordinates, self.frequencies)
            if self.input_mode == "constant":
                # Match the L2 norm of the 16-dimensional Fourier input.
                features = torch.full_like(features, 1 / math.sqrt(2))
            elif self.input_mode == "shuffled":
                features = features.index_select(0, _permutation(indices, seed))
            hint = self.alpha * self.projection(features)
            return _finish_hint(adapted, hint, indices, output_mode, strength, seed, return_hint)


def _zero_output_mlp(width):
    network = nn.Sequential(
        nn.Linear(19, 32, dtype=torch.float32),
        nn.GELU(),
        nn.Linear(32, width, dtype=torch.float32),
    )
    nn.init.zeros_(network[-1].weight)
    nn.init.zeros_(network[-1].bias)
    return network


class P3(nn.Module):
    """Write an inspection hint conditioned on the geometry of the selected cells."""

    def __init__(self, input_mode="coords_dynamic"):
        super().__init__()
        if input_mode not in ("coords_dynamic", "coords", "shuffled_dynamic"):
            raise ValueError(f"unknown P3 input {input_mode!r}")
        self.input_mode = input_mode
        self.network = _zero_output_mlp(_WIDTH)
        self.register_buffer("frequencies", _frequencies(), persistent=False)

    def forward(self, adapted, indices, *, output_mode="normal", strength=1.0, seed=42,
                return_hint=False, shuffle_conditions=False):
        _validate_adapted(adapted, indices)
        if shuffle_conditions and self.input_mode != "coords_dynamic":
            raise ValueError("shuffled conditions require the full P3 input")
        mode = "shuffled_dynamic" if shuffle_conditions else self.input_mode
        with torch.autocast(device_type=adapted.device.type, enabled=False):
            hint = self.network(_dynamic_features(indices, self.frequencies, mode, seed))
            return _finish_hint(adapted, hint, indices, output_mode, strength, seed, return_hint)


class P4(nn.Module):
    """Predict bounded FP32 row and column offsets without changing visual vectors."""

    def __init__(self, input_mode="coords_dynamic"):
        super().__init__()
        if input_mode not in ("coords_dynamic", "coords", "global"):
            raise ValueError(f"unknown P4 input {input_mode!r}")
        self.input_mode = input_mode
        if input_mode == "global":
            self.offset = nn.Parameter(torch.zeros(2, dtype=torch.float32))
        else:
            self.network = _zero_output_mlp(2)
            self.register_buffer("frequencies", _frequencies(), persistent=False)

    def forward(self, indices, *, seed=42):
        with torch.autocast(device_type=indices.device.type, enabled=False):
            if self.input_mode == "global":
                return (2 * self.offset.tanh()).expand(len(indices), 2)
            return 2 * self.network(_dynamic_features(
                indices, self.frequencies, self.input_mode, seed
            )).tanh()


def with_offsets(positions, query_start, offsets):
    """Add continuous offsets only to the inspection row and column phases."""
    if offsets.ndim != 2 or offsets.size(1) != 2 or offsets.dtype != torch.float32:
        raise ValueError("expected FP32 offsets [K,2]")
    end = query_start + len(offsets)
    if positions.ndim != 2 or positions.size(0) != 3 or not 0 < query_start < end < positions.size(1):
        raise ValueError("expected packed [3,L] positions and a bounded inspection span")
    spatial = positions[1:].float() + F.pad(offsets.T, (query_start, positions.size(1) - end))
    return torch.cat((positions[:1].float(), spatial), dim=0)


@contextmanager
def differentiable_rope(lm):
    """Enable gradients for FP32 phase positions on this frozen SDPA host only."""
    import transformers
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLRotaryEmbedding

    rotary = lm.rotary_emb
    if (transformers.__version__ != "4.49.0" or type(rotary) is not Qwen2_5_VLRotaryEmbedding
            or lm._attn_implementation != "sdpa" or "dynamic" in rotary.rope_type):
        raise ValueError("P4 requires the pinned Qwen2.5-VL SDPA rotary implementation")
    if "forward" in vars(rotary):
        raise RuntimeError("unexpected Qwen2.5-VL rotary forward override")
    original = rotary.forward
    native = type(rotary).forward.__wrapped__

    def forward(x, position_ids):
        if position_ids.is_floating_point():
            return native(rotary, x, position_ids)
        return original(x, position_ids)

    # Qwen uses position_ids only for the shared rotary tables on this SDPA path.
    # Its causal mask and cache_position use separate integer sequence indices.
    rotary.forward = forward
    try:
        yield
    finally:
        del rotary.forward

class P5(nn.Module):
    """Broadcast one direction from the router. No answer, mask, new token or M-RoPE edit."""

    MODES = ('peak', 'count', 'shuffled', 'constant')

    def __init__(self, input_mode='peak'):
        super().__init__()
        if input_mode not in self.MODES:
            raise ValueError('unknown P5 direction source')
        self.input_mode = input_mode
        self.vectors = nn.Parameter(torch.zeros((4, _WIDTH), dtype=torch.float32))

    def select(self, indices, scores, seed):
        if scores is None or scores.ndim != 1 or scores.numel() != _SIDE ** 2:
            raise ValueError('P5 requires all original router scores')
        if indices.ndim != 1 or indices.dtype != torch.long or len(indices) not in (16,64):
            raise ValueError('P5 requires selected indices in raster order')
        quadrant = (indices // 128) * 2 + ((indices % 16) // 8)
        if self.input_mode == 'count':
            counts = (quadrant[:,None] == torch.arange(4, device=indices.device)).sum(0)
            return counts.argmax()
        if self.input_mode == 'constant':
            return torch.zeros((), dtype=torch.long, device=indices.device)
        active = scores.index_select(0,indices)
        if self.input_mode == 'shuffled':
            active = active.index_select(0,_permutation(indices, seed))
        return quadrant.gather(0,active.argmax().view(1))[0]

    def forward(self, adapted, indices, scores, *, seed=42, output_mode='normal', return_hint=False):
        _validate_adapted(adapted,indices)
        selected = self.select(indices,scores,seed)
        with torch.autocast(device_type=adapted.device.type, enabled=False):
            v = self.vectors.index_select(0,selected.view(1))
            # Each cell receives the same direction. A zero vector is an exact identity with a finite derivative.
            unit = v * (.1 * torch.rsqrt(v.square().mean() + .003**2))
            if output_mode == 'zero':
                unit = torch.zeros_like(v)
            elif output_mode in ('common','centered','centered_opposite','centered_lr','centered_ud'):
                if self.input_mode not in ('peak','shuffled') or self.training:
                    raise ValueError('direction decomposition requires a fitted four-row head at evaluation')
                all_rows=self.vectors*(.1*torch.rsqrt(self.vectors.square().mean(1,keepdim=True)+.003**2))
                common=all_rows.mean(0,keepdim=True)
                centered=unit-common
                if output_mode=='common':
                    unit=common
                elif output_mode=='centered':
                    unit=centered
                else:
                    # The two low bits encode column then row. Keep the actual peak's norm.
                    flip={'centered_lr':1,'centered_ud':2,'centered_opposite':3}[output_mode]
                    alt=all_rows.index_select(0,(selected^flip).view(1))-common
                    unit=F.normalize(alt,dim=1)*torch.linalg.vector_norm(centered)
            elif output_mode in ('opposite','random'):
                if output_mode == 'opposite':
                    alt = self.vectors.index_select(0,(3-selected).view(1))
                else:
                    gen = torch.Generator(device=v.device).manual_seed(seed)
                    alt = torch.randn(v.shape,dtype=torch.float32,device=v.device,generator=gen)
                unit = F.normalize(alt,dim=1) * torch.linalg.vector_norm(unit)
            elif output_mode != 'normal':
                raise ValueError('unknown P5 control')
            rms = adapted.detach().float().square().mean(dim=1,keepdim=True).sqrt()
            hint = rms * unit
            result = (adapted.float()+hint).to(torch.bfloat16)
            return (result,hint) if return_hint else result
