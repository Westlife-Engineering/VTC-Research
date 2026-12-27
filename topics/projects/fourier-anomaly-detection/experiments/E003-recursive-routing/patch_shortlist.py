"""One nominated normal cell per query cell, or a reference-free patch contrast."""
import operator

import torch

from bank.router import MERGER_BLOCK, _similarities, _upload
from e007.features import normalize, unit_rows


CELLS, PATCHES = 576, 4
MERGER_DIM, PATCH_DIM = 3584, 1280
ROWS = CELLS * PATCHES
MODES = ("near", "roll", "within")


def _matrix(x, count, width, *, bank=False):
    if (not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16 or x.ndim != 2
            or x.shape[1] != width or not len(x) or len(x) % count
            or (not bank and len(x) != count)):
        raise ValueError("expected raw BF16 rows of the prescribed grid and width")
    if x.device.type not in ("cpu", "cuda"):
        raise ValueError("expected CPU or CUDA rows")
    if x.is_cuda and torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("the frozen FP32 search requires TF32 disabled")


@torch.inference_mode()
def nearest(q, ref, exclude_image=None):
    """Return merger anomaly and first normal-cell index in the unfiltered bank."""
    _matrix(q, CELLS, MERGER_DIM)
    _matrix(ref, CELLS, MERGER_DIM, bank=True)
    if q.device != ref.device:
        raise ValueError("merger query and library must be colocated")
    if exclude_image is not None:
        n = len(ref) // CELLS
        if isinstance(exclude_image, bool) or n < 2 or not 0 <= operator.index(exclude_image) < n:
            raise ValueError("invalid leave-one-image-out request")
        start = operator.index(exclude_image) * CELLS
    with torch.autocast(device_type=q.device.type, enabled=False):
        a, blocks = _similarities(normalize(q), unit_rows(ref))
        best = index = None
        for i, block in enumerate(blocks):
            offset = i * MERGER_BLOCK
            if exclude_image is not None:
                lo, hi = max(0, start-offset), min(block.shape[1], start+CELLS-offset)
                if lo < hi:
                    block[:, lo:hi] = torch.inf
            # First minimum of the rounded distance, not argmax of raw similarity.
            value, pos = block.min(dim=1)
            pos.add_(offset)
            if best is None:
                best, index = value, pos
            else:
                better = value < best
                index = torch.where(better, pos, index)
                best = torch.where(better, value, best)
    return (a if exclude_image is None else best), index


def _query(q, mode):
    _matrix(q, ROWS, PATCH_DIM)
    if mode not in MODES:
        raise ValueError("unknown patch mode")


def _library(ref, nn):
    _matrix(ref, ROWS, PATCH_DIM, bank=True)
    if not ref.is_contiguous():
        raise ValueError("require contiguous raster-order patch bank")
    if not isinstance(nn, torch.Tensor) or nn.dtype != torch.long or nn.shape != (CELLS,):
        raise ValueError("expected one int64 nomination per cell")
    return ref.view(-1, PATCHES, PATCH_DIM)


def _nominate(nn, mode):
    return nn.roll(CELLS // 2) if mode == "roll" else nn


def _gather_host(cells, nn, mode, *, pin):
    ids = _nominate(nn.contiguous().cpu(), mode)
    selected = torch.empty((CELLS, PATCHES, PATCH_DIM), device="cpu", dtype=cells.dtype,
                           pin_memory=pin)
    return torch.index_select(cells, 0, ids, out=selected)


def _compare(q, chosen):
    with torch.autocast(device_type=q.device.type, enabled=False):
        x = normalize(q).reshape(CELLS, PATCHES, PATCH_DIM)
        y = x if chosen is None else normalize(chosen)
        cosine = torch.bmm(x, y.transpose(1, 2)).clamp_(-1, 1)
        if chosen is None:
            cosine.diagonal(dim1=1, dim2=2).fill_(1)
            return 1.0 - cosine.amin(dim=(1, 2))
        return (1.0 - cosine.amax(dim=2)).amax(dim=1)


@torch.inference_mode()
def distances(q, ref, nn, mode):
    """Device-resident reference implementation, with results in query order."""
    _query(q, mode)
    if mode == "within":
        return _compare(q, None)
    cells = _library(ref, nn)
    if q.device != ref.device or q.device != nn.device:
        raise ValueError("direct lookup requires colocated query, reference, and indices")
    return _compare(q, cells.index_select(0, _nominate(nn, mode)))


@torch.inference_mode()
def shortlist(q, ref_host, nn, mode):
    """Gather only nominated rows on the host, preserving duplicates and their order."""
    _query(q, mode)
    info = dict(mode=mode, rows=0, gathered_bytes=0, upload_bytes=0, download_bytes=0)
    if mode == "within":
        return _compare(q, None), info
    cells = _library(ref_host, nn)
    if ref_host.device.type != "cpu" or nn.device.type not in ("cpu", "cuda"):
        raise ValueError("shortlist requires a CPU reference and CPU or CUDA indices")
    if nn.is_cuda and nn.device != q.device:
        raise ValueError("indices on a different accelerator")
    selected = _gather_host(cells, nn, mode, pin=q.is_cuda)
    info.update(rows=ROWS, gathered_bytes=selected.nbytes,
                upload_bytes=selected.nbytes if q.is_cuda else 0,
                download_bytes=nn.nbytes if nn.is_cuda else 0)
    return _compare(q, _upload(selected, q.device)), info
