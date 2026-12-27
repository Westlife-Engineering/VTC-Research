"""R122. Re-extract a 616-square support bank and fit the R69 UEN/MAD cut in memory."""
from __future__ import annotations

import hashlib
import statistics

import numpy as np
import torch

import frontend as fe
import row_subset
import runio
import support
from bank.policy import MAD_TO_SD, RISK_THRESHOLD
from control import digest
from e007.features import loo_distances


EDGE = 616
SIDE = 22
CELLS = SIDE ** 2
LAYERS = ("layer8", "layer16", "layer24")
FIELDS = ("merger", *LAYERS)
WIDTH = dict(merger=3584, layer8=1280, layer16=1280, layer24=1280)
TOL = 1.e-5


def _identity(name, images):
    n = len(images)
    assert n == (12 if name == "MVTec/toothbrush" else 32)
    assert len({r["group_id"] for r in images}) == len({r["id"] for r in images}) == n
    assert all(runio.product(r) == name and r["role"] == "support"
               and r["official"] == "train" and not r["label"] for r in images)
    return dict(product=name, n=n, keyset=support.keyset(images), revision=fe.MODEL_REVISION,
                ids=[r["id"] for r in images], edge=EDGE, shape=[SIDE, SIDE], cells=CELLS,
                method="typical", rule="uen_mad")


def _inverse(side):
    # Independent of host.vi.get_window_index, including the ragged last windows.
    def key(i):
        y, x = divmod(i, side)
        return y // 4, x // 4, y % 4, x % 4
    return torch.tensor(sorted(range(side * side), key=key), dtype=torch.long,
                        device="cpu").argsort()


def _raster(block, inverse):
    cells = len(inverse)
    q = fe._patches(block, cells, block.device, inverse)
    rows = 4 * inverse[:, None] + torch.arange(4, device=block.device)
    assert torch.equal(q, block.index_select(0, rows.flatten()))
    return q.contiguous().cpu()


def _extract(host, image, inverse):
    # Capture the actual pre-reordering merger result, without a second visual pass.
    captured = []
    hook = host.vi.merger.register_forward_hook(lambda _m, _args, out: captured.append(out))
    try:
        p = fe.prepare(host, image, fe.TAP, edge=EDGE, check=True)
    finally:
        hook.remove()
    assert len(captured) == 1 and p.shape == (SIDE, SIDE) and p.grid == [[1, 2*SIDE, 2*SIDE]]
    assert p.ref_n == 0 and p.inputs.shape == (1, CELLS + 37)
    assert p.pos.shape == (3, 1, CELLS + 37) and tuple(p.blocks) == (8, 16, 24)
    assert host.options(p, ["Yes", "No"]) == [9454, 2753]
    assert p.inverse.dtype == torch.long and torch.equal(p.inverse, inverse)
    assert p.query.shape == (CELLS, WIDTH["merger"])
    assert p.query.dtype == captured[0].dtype == torch.bfloat16
    assert torch.equal(captured[0].index_select(0, inverse), p.query)
    assert torch.equal(p.hidden[0, p.qpos], p.query)
    values = {"merger": p.query.contiguous().cpu()}
    for key, layer in zip(LAYERS, fe.TAP, strict=True):
        values[key] = _raster(p.blocks[layer], p.inverse)
    return values, dict(visual_hash=runio.sha_tensor(values["merger"]),
                        position_hash=runio.sha_tensor(p.pos),
                        input_ids_hash=runio.sha_tensor(p.inputs))


def _typical(full):
    """Select raw rows and check the local identities before discarding any patch."""
    chosen, index = row_subset.compact(full, "typical")
    n, cells, width = chosen.shape
    assert index.shape == (n, cells) and index.dtype == torch.long
    assert chosen.dtype == torch.bfloat16 and chosen.is_contiguous()
    assert index.min() >= 0 and index.max() < 4
    for q, kept, local in zip(full, chosen, index, strict=True):
        four = q.view(cells, 4, width)
        expected = four[torch.arange(cells, device="cpu"), local]
        assert torch.equal(kept.view(torch.int16), expected.view(torch.int16))
        # Verify the medoid including ties using the upstream FP32 Gram reduction.
        with torch.autocast(device_type="cpu", enabled=False):
            unit = fe.normalize(four)
            sim = (unit @ unit.transpose(1, 2)).clamp(-1., 1.)
        diag = torch.arange(4, device="cpu")
        sim[:, diag, diag] = 0.
        assert torch.equal(local, sim.sum(-1).max(-1).indices)
    return chosen.view(n*cells, width), index


def _drop(rows, i, cells):
    return torch.cat((rows[:i*cells], rows[(i+1)*cells:]))


def _merger_loo(bank, cells):
    """Primary E007 masked search. Witness uses a physically shorter bank."""
    unit = fe.unit_rows(bank)
    primary = loo_distances(unit, cells)
    check = torch.stack([fe._similarities(fe.normalize(q), _drop(unit, i, cells))[0]
                         for i, q in enumerate(bank.split(cells))])
    return primary, check


def _layer_loo(queries, bank):
    """Primary Q22 physical deletion. Witness keeps bank shape and masks by image ID."""
    n, rows, width = queries.shape
    cells = rows // 4
    assert rows == 4*cells and bank.shape == (n*cells, width) and n >= 2
    assert queries.dtype == bank.dtype == torch.bfloat16
    owner = torch.arange(len(bank), device=bank.device) // cells
    parts = [(fe.normalize(b), ids) for b, ids in
             zip(bank.split(4608), owner.split(4608), strict=True)]
    primary, check = [], []
    for i, query in enumerate(queries):
        q = query.to(bank.device)
        primary.append(fe.patch_scores(q, _drop(bank, i, cells), cells)[0])
        x = fe.normalize(q)
        best = x.new_full((rows,), -torch.inf)
        for ref, ids in parts:
            sim = x @ ref.T
            sim.masked_fill_(ids[None] == i, -torch.inf)
            best = torch.maximum(best, sim.amax(1))
            del sim
        check.append((1. - best.clamp(-1., 1.)).view(cells, 4).amax(1))
    return torch.stack(primary), torch.stack(check)


def _threshold(values):
    y = np.asarray(values, dtype=np.float64)
    assert y.ndim == 1 and len(y) >= 2 and np.isfinite(y).all() and 0 <= y.min() <= y.max() <= 16
    center = np.median(y)
    mad = np.median(np.abs(y - center))
    assert mad > 0 and (RISK_THRESHOLD, MAD_TO_SD) == (1.255, 1.4826)
    cut = center + RISK_THRESHOLD * MAD_TO_SD * mad
    # Independently fit on the G66 scale. R69 feeds classify() the unscaled cut.
    scaled = [8. * float(v) for v in values]
    med = statistics.median(scaled)
    dev = statistics.median(abs(v - med) for v in scaled)
    assert 8. * center == med and 8. * mad == dev and 8. * cut == med + 1.255 * 1.4826 * dev
    return dict(median=float(center), mad=float(mad), cut=float(cut), high=int((y >= cut).sum()))


def _peaks(maps):
    assert maps.ndim == 3 and maps.shape[1] == 4 and maps.dtype == np.float32
    assert np.isfinite(maps).all() and maps.min() >= 0 and maps.max() <= 2
    total = maps[:, 0].astype(np.float64)
    for layer in (1, 2, 3):
        total += maps[:, layer]
    cells = np.argsort(-total, axis=1, kind="stable")[:, :2]
    peaks = np.take_along_axis(total, cells, axis=1)
    values = peaks[:, 0] + peaks[:, 1]
    ordered = np.partition(total, -2, axis=1)
    assert np.array_equal(values * 8., 8. * ordered[:, -1] + 8. * ordered[:, -2])
    return values, cells, peaks


def _fit(maps, witness, refs):
    assert maps.shape == witness.shape == (len(refs), len(FIELDS), CELLS)
    y, cells, peaks = _peaks(maps)
    alt = _peaks(witness)[0]
    main = _threshold(y)
    difference = np.abs(maps - witness)
    assert difference.max() <= TOL
    cross = _threshold(alt)
    fields = {k: dict(checks=len(y), changed=int(np.count_nonzero(d)), peak=float(d.max()))
              for k, d in zip(FIELDS, difference.transpose(1, 0, 2), strict=True)}
    checks = dict(fields=fields, alt_cut=cross["cut"], cut_delta=cross["cut"] - main["cut"],
                  high_disagree=int(np.count_nonzero((y >= main["cut"]) != (alt >= cross["cut"]))))
    for i, ref in enumerate(refs):
        ref.update(peak_cells=cells[i].tolist(), peak_values=peaks[i].tolist())
    return dict(loo=y.tolist(), normal_sha=hashlib.sha256(maps.tobytes()).hexdigest(),
                checks=checks, **main)


def _field(t):
    return dict(sha=runio.sha_tensor(t), shape=list(t.shape), bytes=t.nbytes, dtype=str(t.dtype))


def _layer_receipt(q, rows, corners):
    return dict(query_sha=runio.sha_tensor(q), retained_sha=runio.sha_tensor(rows),
                corner_sha=runio.sha_tensor(corners), counts=torch.bincount(corners, minlength=4).tolist())


@torch.inference_mode()
def build(host, name, images):
    """One verified product in original support order. No reads of old feature banks."""
    meta = _identity(name, images)
    n = len(images)
    if host.device.type == "cuda":
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.is_autocast_enabled()
    inverse = _inverse(SIDE).to(host.device)
    full = {k: torch.empty((n, CELLS * (1 if k == "merger" else 4), WIDTH[k]),
                           dtype=torch.bfloat16, device="cpu") for k in FIELDS}
    refs = []
    for i, record in enumerate(images):
        with runio.rgb(record) as image:
            values, info = _extract(host, image, inverse)
        for k in FIELDS:
            full[k][i].copy_(values[k])
        refs.append(dict(id=record["id"], image=record["sha256"], layers={}, **info))
        del values

    raw = {"merger": full.pop("merger").view(n*CELLS, -1)}
    primary, check = _merger_loo(raw["merger"].to(host.device), CELLS)
    results = [(primary, check)]
    for k in LAYERS:
        queries = full.pop(k)
        raw[k], local = _typical(queries)
        for i, rows in enumerate(raw[k].split(CELLS)):
            refs[i]["layers"][k] = _layer_receipt(queries[i], rows, local[i])
        results.append(_layer_loo(queries, raw[k].to(host.device)))
        del queries
    maps, witness = (torch.stack(part, dim=1).cpu().numpy() for part in zip(*results, strict=True))
    meta.update(fields={k: _field(raw[k]) for k in FIELDS}, refs=refs, **_fit(maps, witness, refs))
    meta["signature"] = digest(meta)
    return raw, validate(raw, meta, name, images)


def _hash(value):
    assert isinstance(value, str) and len(value) == 64 and bytes.fromhex(value).hex() == value


def validate(raw, meta, name, images):
    """CPU-only integrity checks. The caller pins the original metadata digest externally."""
    assert digest({k: v for k, v in meta.items() if k != "signature"}) == meta["signature"]
    for k, v in _identity(name, images).items():
        assert meta[k] == v, k
    n = len(images)
    assert set(meta["fields"]) == set(raw) == set(FIELDS)
    for k, t in raw.items():
        assert t.device.type == "cpu" and t.dtype == torch.bfloat16 and t.is_contiguous()
        assert t.shape == (n*CELLS, WIDTH[k]) and meta["fields"][k] == _field(t), k
    assert len(meta["refs"]) == len(meta["loo"]) == n
    _hash(meta["normal_sha"])
    for i, (r, ref) in enumerate(zip(images, meta["refs"], strict=True)):
        assert (ref["id"], ref["image"]) == (r["id"], r["sha256"])
        for k in ("position_hash", "input_ids_hash"):
            _hash(ref[k])
            assert ref[k] == meta["refs"][0][k]
        selected = slice(i*CELLS, (i+1)*CELLS)
        assert ref["visual_hash"] == runio.sha_tensor(raw["merger"][selected])
        assert set(ref["layers"]) == set(LAYERS)
        for k in LAYERS:
            layer = ref["layers"][k]
            assert layer["retained_sha"] == runio.sha_tensor(raw[k][selected])
            _hash(layer["query_sha"])
            _hash(layer["corner_sha"])
            counts = layer["counts"]
            assert len(counts) == 4 and sum(counts) == CELLS and all(type(c) is int and c >= 0 for c in counts)
        a, b = ref["peak_cells"]
        x, y = ref["peak_values"]
        assert a != b and 0 <= a < CELLS and 0 <= b < CELLS
        assert 8 >= x >= y >= 0 and (x > y or a < b) and x+y == meta["loo"][i]
    for k, v in _threshold(meta["loo"]).items():
        assert meta[k] == v, k
    check = meta["checks"]
    assert set(check["fields"]) == set(FIELDS)
    for row in check["fields"].values():
        assert row["checks"] == n and 0 <= row["changed"] <= n*CELLS and 0 <= row["peak"] <= TOL
        assert (row["changed"] == 0) == (row["peak"] == 0.)
    assert 0 <= check["high_disagree"] <= n and check["alt_cut"] - meta["cut"] == check["cut_delta"]
    if not any(row["changed"] for row in check["fields"].values()):
        assert check["high_disagree"] == check["cut_delta"] == 0
    return meta
