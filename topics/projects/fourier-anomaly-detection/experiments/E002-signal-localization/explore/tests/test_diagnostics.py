"""Synthetic Y quality seals only. Live task directories are never read."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import torch

from explore import bands, context, diagnostics as diag
from explore.catalog import METHODS, PACKS
from signalops import dispatch
from signalops.provenance import canonical, digest, read, sha, write
from signalops.spectral import Spectral
from signalops.windows import AREAS, side


@pytest.mark.parametrize("size", [(1, 17), (32, 32), (64, 64), (79, 93), (4224, 1056)])
def test_geometry_independent_of_audit(size):
    source, _, masks = context._geometry(*size[::-1], torch.device("cpu"))
    assert diag._geometry(*size) == (*source.shape, int((masks.sum(0) == 0).sum()), int(masks.sum()))


def test_group_class_database_and_raw_counts():
    values = [
        ("a", "x", 1, 1.), ("a", "x", 1, -1.), ("a", "x", 2, 1.),
        ("a", "y", 3, 1.), ("b", "z", 4, 0.),
    ]
    rows = [dict(db=db, category=c, arm="H", group=g, subset="tiny", delta=d, n_active=int(d > 0))
            for db, c, g, d in values]
    table = diag._rollup(rows, deltas=["delta"])
    row = table[table.db == "equal-db"].iloc[0]
    assert (row.images, row.groups, row.classes, row.n_active) == (5, 4, 3, 3)
    assert row.delta == .375
    assert (row.n_delta_up_images, row.n_delta_down_images) == (3, 1)
    assert (row.n_delta_up_groups, row.n_delta_down_groups) == (2, 0)


def _spectral(empty):
    rgb = torch.rand((3, 64, 64), generator=torch.Generator().manual_seed(125))
    q = Spectral(torch.zeros_like(rgb) if empty else rgb)
    # A weak intermittent band loses under the legacy epsilon but wins after doubling.
    power = torch.zeros((3, 3, 3))
    if not empty:
        power[0] = .01
        power[1, 1, 1] = .003
    q._powers[32] = power
    maps = q.maps(set(PACKS["Q15"] + PACKS["Q11"]))
    diagnostics = {"Q15": q.meta, "Q11": {}}
    for op in ("FRawMasked", "FKurtosis"):
        response, diagnostics[op] = bands.compute(PACKS[op], q)
        maps.update(response)
    return diagnostics, maps


def _ring(k, held):
    refs = k - int(held)
    return dict(nominal_k=k, references=refs, windows=9, ring_pairs=9*refs,
                ring_nonzero=2*refs, ring_empty_windows=1, ring_valid_cells=28)


def _save_predictions(path, preds):
    (path / "pred.jsonl").write_bytes(b"".join(canonical(p)+b"\n" for p in preds))
    seal = read(path / "seal.json")
    seal["files"] = {f: sha(path/f) for f in ("pred.jsonl", "heldout.json", "grid.z")}
    write(path / "seal.json", seal)


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    monkeypatch.setattr(dispatch, "TASKS", tmp_path / "tasks")
    jobs, images, paths = [], [], {}
    synthetic_maps = {empty: _spectral(empty) for empty in [False, True]}

    def key(uid):
        return dict(uid=uid, effective=digest(uid), rgb=digest(uid))

    queries = ["win", "lose", "miss", "normal", "other"]
    for op in sorted(diag.OPS):
        k = METHODS[op]["k"]
        methods = PACKS[op]
        refs = [f"r{i}" for i in range(k)]
        req = dict(op=op, arm="M", methods=methods, protocol="synthetic", size=[64, 64],
                   native=[64, 64], reference=list(map(key, refs)), support=[key("cal")],
                   queries=list(map(key, queries)))
        task = digest(["quality", req])
        # The real plan omits request. The sealed copy is the only source.
        jobs.append(dict(arm="M", cat="sample", task=task, methods=methods, kind="quality", op=op))
        path = dispatch.TASKS / task / "attempt"
        paths[op] = path
        write(path.parent / "accepted.json", dict(attempt=path.name))
        write(path / "request.json", req)
        write(path / "seal.json", dict(request=digest(req), reference=dict(uids=refs),
                                       support=1, queries=len(queries), methods=methods))
        (path / "grid.z").write_bytes(b"synthetic")
        folds = []
        for i, uid in enumerate(refs):
            row = dict(uid=uid, train=refs[:i]+refs[i+1:])
            scores = dict(mean=i, top=i+.5)
            if op in context.SPECS:
                row.update(values={m: scores for m in methods}, diagnostics=_ring(k, True))
            else:
                row.update(scores)
            folds.append(row)
        write(path / "heldout.json", folds)
        predictions = []
        for uid in ["cal", *queries]:
            stats, maps = synthetic_maps[uid == "normal"]
            audit = _ring(k, False) if op in context.SPECS else stats.get(op, {})
            p = dict(uid=uid, effective=digest(uid), failed=False, meta=dict(diagnostics=audit))
            payload = {}
            for m in methods:
                answer = maps.get(m, torch.ones((64, 64)))
                score = float(answer.max())
                if uid == "cal":
                    payload[m] = score
                    continue
                kind = uid if uid in ("normal", "other") else "tiny"
                band = {"Q15": 1, "Q15_mean": 1, "FKurtosis": 2}.get(m, 0)
                if m.startswith("Q15_b"):
                    band = int(m[-1])
                if uid == "normal":
                    band = 0
                hit = float((band, uid) in {(2, "win"), (1, "lose"), (3, "miss")})
                if m.endswith("RingF"):
                    hit = 1.
                windows = [[b, p, 0, band, 32, band, side(64, 64, b), .4, .1, 1, 1] for b, p in AREAS]
                payload[m] = dict(windows=windows, score=score, empty=bool(score == 0),
                                  map_sha256=hashlib.sha256(answer.numpy().tobytes()).hexdigest())
                images.append(dict(uid=uid, group="pair" if uid in ("win", "lose") else uid,
                                   db="a2", category="sample", kind=kind, arm="M", method=m,
                                   ref=f"K{k}" if k else "main", area=10, hot=1,
                                   coverage=hit if kind != "normal" else np.nan,
                                   miss=1-hit if kind != "normal" else np.nan,
                                   score=score, empty=bool(score == 0), **dict(zip(diag.WINDOW, windows[0][2:]))))
            p["scores" if uid == "cal" else "methods"] = payload
            predictions.append(p)
        _save_predictions(path, predictions)
    return jobs, pd.DataFrame(images).sample(frac=1, random_state=2), paths, tmp_path / "tables"


def test_end_to_end_controls_upper_bound_and_context(synthetic):
    jobs, images, _, out = synthetic
    diag.summarize(jobs[::-1], out, images)
    assert {p.name for p in out.iterdir()} == set(diag.COMPACT)
    choices, covers, spectrum, pairs, rings, loo = (pd.read_csv(out / name) for name in diag.COMPACT)
    primary = choices[(choices.category == "sample") & (choices.subset == "all")].iloc[0]
    assert (primary.images, primary.n_map_checks, primary.n_new_b2, primary.n_new_b0) == (5, 15, 4, 1)
    assert primary.q15_double_switch_raw_rate == .8
    assert primary.q15_double_switch_rate == .75
    assert not choices.n_new_half_switch.any() and not choices.n_new_double_switch.any()
    assert choices.loc[choices.subset == "calibration", "n_map_checks"].eq(0).all()
    case = covers[covers.category == "sample"].iloc[0]
    assert (case.images, case.groups, case.FKurtosis, case.Q15, case.image_upper) == (3, 2, .25, .25, 1.)
    assert (case.n_delta_q15_up_images, case.n_delta_q15_down_images) == (1, 1)
    assert (case.n_delta_q15_up_groups, case.n_delta_q15_down_groups) == (0, 0)
    assert case.gain_q15 == case.loss_q15 == .25
    assert case.new_b1_contribution + case.new_b2_contribution + case.new_b3_contribution == case.delta_q15
    assert spectrum.b3_eps_dominant_rate.eq(1.).all()
    assert pairs.overlap.between(0, 1).all()
    for k in (4, 16):
        cells = rings[(rings.category == "sample") & (rings.k == k)].set_index("subset")
        assert cells.loc["all", "n_pairs"] == 5 * 9 * k
        assert cells.loc["all", "offset_rate"] == pytest.approx(2/9)
        assert cells.loc["tiny", "interaction_F_T"] == 1
        assert cells.loc["loo", "n_pairs"] == k * 9 * (k - 1)
        assert cells.loc["loo_first4", "images"] == 4
        assert len(loo[loo.k == k]) == 16
    assert loo.first4_top.eq(2.).all() and loo[loo.k == 16].mean_top.eq(8.).all()


@pytest.mark.parametrize("defect,match", [
    ("hash", "response differs"), ("score", "calibration score"), ("ring", "disagree"),
    ("train", "leave-one-out"), ("uid", "sealed/scored mismatch"), ("corrupt", "fingerprint"),
])
def test_reject_inconsistent_evidence_before_writing(synthetic, defect, match):
    jobs, images, paths, out = synthetic
    path = paths["K4ctxSameT" if defect in ("ring", "train") else "FKurtosis"]
    preds = [json.loads(line) for line in (path / "pred.jsonl").read_bytes().splitlines()]
    if defect == "hash":
        preds[1]["methods"]["FKurtosis"]["map_sha256"] = digest("different")
    elif defect == "score":
        preds[0]["scores"]["FKurtosis"] += 1
    elif defect == "ring":
        preds[1]["meta"]["diagnostics"]["ring_nonzero"] += 1
    elif defect == "train":
        folds = read(path / "heldout.json")
        folds[0]["train"][0] = folds[0]["uid"]
        write(path / "heldout.json", folds)
    elif defect == "uid":
        images.loc[images.method == "Q15", "uid"] += "_mismatch"
    _save_predictions(path, preds)
    if defect == "corrupt":
        (path / "heldout.json").write_text("[] ")
    with pytest.raises(ValueError, match=match):
        diag.summarize(jobs, out, images)
    assert not out.exists()
