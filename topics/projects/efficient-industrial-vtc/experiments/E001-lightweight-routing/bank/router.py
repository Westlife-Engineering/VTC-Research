"""In-request selection on raster-ordered Qwen2.5-VL merger rows."""

from contextlib import contextmanager, nullcontext
import hashlib
import sys

import numpy as np
import torch

from .assets import AP192, TAPS, read_asset, read_legacy, tensor_hash
from .native import HERE, native, select
from .policy import SIDE, UP_BASE, policy


E007 = HERE.parents[3] / "industrial-visual-routing/experiments/E007-native-resolution-routing"
if str(E007) not in sys.path:
    sys.path.append(str(E007))
from e007.features import normalize, patch_scores, unit_rows
from e007.select import rank_scale


MERGER_BLOCK = 2048
NEIGHBORS = 10
FEATURE_DIM = 3584
PATCH_DIM = 1280
EPS = 1.0e-8


def required_taps(method):
    return TAPS[method]


@contextmanager
def capture_blocks(vision, method):
    """Collect raw vision-window-order activations during exactly one tower forward."""
    values, handles = {}, []
    try:
        for n in required_taps(method):
            def save(_module, _args, output, layer=n):
                values[layer] = output

            handles.append(vision.blocks[n - 1].register_forward_hook(save))
        yield values
    finally:
        for handle in handles:
            handle.remove()


def _upload(source, device):
    return source.to(device=device, non_blocking=source.is_pinned())


def _patches(input_tensor, cells, device, inverse_window):
    if (input_tensor.shape != (4 * cells, PATCH_DIM) or input_tensor.dtype != torch.bfloat16 or
            input_tensor.device != device):
        raise ValueError("unexpected tapped Qwen feature tensor")
    if inverse_window is None:
        return input_tensor
    return input_tensor.reshape(cells, 4, PATCH_DIM).index_select(0, inverse_window).reshape(-1, PATCH_DIM)


def _similarities(query, bank):
    """E006 best similarity and distance chunks for a deferred stable neighbor merge."""
    best = query.new_full((len(query),), -torch.inf)
    distances = []
    for ref in bank.split(MERGER_BLOCK):
        sim = query @ ref.T
        best = torch.maximum(best, sim.amax(1))
        distances.append(1.0 - sim.clamp_(-1, 1))
    return 1.0 - best.clamp(-1, 1), distances


def _nearest(parts):
    indices = values = None
    for off, distances in enumerate(parts):
        pos = torch.argsort(distances, dim=1, stable=True)[:, :20].contiguous()
        vals = distances.gather(1, pos)
        pos.add_(off * MERGER_BLOCK)
        if indices is None:
            indices, values = pos, vals
        else:
            joined = torch.cat((values, vals), dim=1)
            sort = torch.argsort(joined, dim=1, stable=True)[:, :20]
            indices = torch.cat((indices, pos), dim=1).gather(1, sort)
            values = joined.gather(1, sort)
    return indices[:, :NEIGHBORS]


def _residual_gram(query, bank, indices):
    average = torch.zeros_like(query)
    for i in range(NEIGHBORS):
        average.add_(bank.index_select(0, indices[:, i]))
    residual = query - average / NEIGHBORS
    norm = torch.linalg.vector_norm(residual, dim=1, keepdim=True)
    direction = torch.where(norm < EPS, query, residual / norm.clamp_min(EPS))
    return direction @ direction.T


class BankRouter:
    def __init__(self, method, bank):
        self.method = method
        self.bank = bank
        self.taps = required_taps(method)
        h, w = bank.shape
        n = h * w
        expected = {
            "merger": ((n * bank.references, FEATURE_DIM), torch.bfloat16),
            "window3": ((2, n), torch.float32),
            **{f"layer{layer}": ((4 * n * bank.references, PATCH_DIM), torch.bfloat16)
               for layer in self.taps},
        }
        for key, rows in bank.raw.items():
            if (tuple(rows.shape), rows.dtype) != expected[key] or rows.device.type != "cpu":
                raise ValueError(f"invalid bank dimensions, dtype, or device: {key}")
        if self.method != AP192:
            native()  # Resolve the selector before timing the first request.

    @classmethod
    def legacy(cls, method, dataset, category, *, pin_memory=True):
        return cls(method, read_legacy(method, dataset, category, pin_memory))

    @classmethod
    def legacy_many(cls, method, products, *, pin_memory=True):
        """Preload only the named products. Returns a dictionary keyed by (dataset, category)."""
        return {
            (dataset, category): cls.legacy(method, dataset, category, pin_memory=pin_memory)
            for dataset, category in sorted(set(products))
        }

    @classmethod
    def from_asset(cls, method, manifest_path, *, pin_memory=True):
        return cls(method, read_asset(method, manifest_path, pin_memory))

    @torch.inference_mode()
    def route(self, visual, *, shape, k, blocks=None, inverse_window=None, trace=False, meter=None):
        """Return ascending GPU int64 indices and the exact per-request route metadata.

        If the tapped blocks are already in raster order, leave inverse_window unset.
        A supplied inverse_window maps raw window order back to raster cell order.
        """
        shape = tuple(shape)
        n = shape[0] * shape[1]
        device = visual.device
        if shape != self.bank.shape or visual.shape != (n, FEATURE_DIM):
            raise ValueError(f"query must match the bank grid {self.bank.shape}")
        if visual.dtype != torch.bfloat16 or not 1 <= k <= n or (k < 2 and self.method != AP192):
            raise ValueError("expected BF16 Qwen merger rows and a valid kept-row budget")
        if device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32:
            raise ValueError("frozen bank retrieval requires TF32 disabled")
        if inverse_window is not None and (inverse_window.shape != (n,) or
                                           inverse_window.device != device or
                                           inverse_window.dtype != torch.long):
            raise ValueError("unexpected inverse window permutation")
        blocks = {} if blocks is None else blocks
        if any(layer not in blocks for layer in self.taps):
            raise ValueError(f"{self.method} requires vision block output(s) {self.taps}")
        segment = meter.segment if meter is not None else lambda _name: nullcontext()

        with segment("features"):
            patches = {layer: _patches(blocks[layer], n, device, inverse_window) for layer in self.taps}
        if self.method == AP192:
            with segment("bank_transfer"):
                layer16 = _upload(self.bank.raw["layer16"], device)
            with segment("patch_search"):
                anomaly, similarity = patch_scores(patches[16], normalize(layer16), n, template=True)
                scores = anomaly * (0.5 + 0.5 * similarity)
            with segment("select"):
                order = torch.argsort(scores, descending=True, stable=True)[:k]
                picked = order.sort().values
            info = dict(action=AP192, branch=None, x=None, steps=0,
                        bank_bytes=self.bank.raw["layer16"].nbytes)
            if trace:
                info.update(selection_order=order.tolist(), scores_sha=tensor_hash(scores))
            return picked, self._metadata(info)

        with segment("features"):
            query = normalize(visual)
            gram = query @ query.T
        with segment("bank_transfer"):
            merger_raw = _upload(self.bank.raw["merger"], device)
            members = {layer: _upload(self.bank.raw[f"layer{layer}"], device) for layer in self.taps}
        with segment("merger_search"):
            normal = unit_rows(merger_raw)
            del merger_raw
            a0, parts = _similarities(query, normal)
        with segment("patch_search"):
            maps = [a0]
            for layer in self.taps:
                refs = normalize(members.pop(layer))
                score, _ = patch_scores(patches[layer], refs, n)
                maps.append(score)
                del refs
            matrix = torch.stack(maps).cpu().numpy()
        with segment("risk"):
            branch, action, signals = policy(matrix, self.bank.stats, k)
        residual = None
        if action not in (SIDE, UP_BASE):
            # Every U branch needs residual coverage for its ranked prefix, even
            # when its final action is the base coverage branch.
            with segment("neighbors"):
                indices = _nearest(parts)
            with segment("residual_gram"):
                residual = _residual_gram(query, normal, indices).cpu().numpy()
        del normal, parts
        window = self.bank.raw["window3"]
        transferred = self.bank.nbytes - window.nbytes
        anomaly = matrix[0]
        if action == SIDE:
            with segment("window_transfer"):
                reference = _upload(window, device)
                transferred += window.nbytes
            with segment("window"):
                local = ((a0 - reference[0]) / reference[1].clamp_min(1.0e-6)).cpu().numpy()
                anomaly, _ = rank_scale(local, np.sort(anomaly, kind="stable"), anomaly)
        with segment("select"):
            order, info = select(action, shape, k, gram.cpu().numpy(), anomaly, residual, trace=trace)
            picked = torch.from_numpy(np.sort(order)).to(device=device)
        info.update(branch=branch, signals=signals, bank_bytes=transferred)
        if trace:
            info.update(selection_order=order.tolist(), maps_sha=hashlib.sha256(matrix.tobytes()).hexdigest())
        return picked, self._metadata(info)

    def _metadata(self, info):
        return {
            "method": self.method,
            "bank_sha": self.bank.source_hash,
            "normal_maps_sha": self.bank.normal_maps_hash,
            "bank_references": self.bank.references,
            **info,
        }
