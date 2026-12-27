"""DINO13c. Attribute losses to coverage and competition under the original calls."""

import csv
import numpy as np
from common import OUT, expired, parent_file, save, sha
from contrast.score import P
from evidence.verify import mask_cells
from peakspace.peaks import get, select
from scorecard import read, parents, table
from spatialzoom.cross import ARMS, REAL, policies, slot
from spatialzoom.regions import donor, overlap
from spatialzoom.diagnose import data, outcomes, summarize_all, route


def allocation(low, positions):
    """All readout orders are functions of the low map and original coordinates."""
    rows = len(low)
    assert positions.shape == (rows, 1372)
    yield "main", positions[:, :784]
    w = overlap(20, 56)
    s = (w @ low.reshape(rows, 20, 20) @ w.T).reshape(rows, -1)
    visible = np.zeros((rows, 3136), bool)
    np.put_along_axis(visible, positions, True, axis=1)
    assert (visible.sum(1) == 1372).all()
    scores = np.where(visible, s, -np.inf)
    yield "priority", np.argsort(-scores, axis=1, kind="stable")[:, :784]
    group = np.arange(3136).reshape(28, 2, 28, 2).transpose(0, 2, 1, 3).reshape(784, 4)
    reps = group[np.arange(784)[None, :], scores[:, group].argmax(2)]
    assert get(visible, reps).all()
    yield "one", reps
    k = np.arange(3136)
    r = (2 * (k // 56) - 55) ** 2 + (2 * (k % 56) - 55) ** 2
    yield "central", np.argsort(np.where(visible, r, 99999), axis=1, kind="stable")[:, :784]
    yield "extra", positions


def detail(tiny, mask, old, truth, read, kept, original, opened, x, stable, own):
    obs = get(mask, x.positions[tiny]).any(1)
    prior = get(mask, truth.positions[tiny]).any(1)
    orig = prior & opened
    recall = (kept[tiny] & mask).any(1)
    available = (original[tiny] & mask).any(1)
    retained = opened & prior & obs
    lost = opened & prior & ~obs
    assert np.all(retained <= recall)
    assert not ((~available) & recall).any()
    assert (retained.sum() + lost.sum()) == orig.sum()
    assert not ((kept & ~original).any())
    new = own["last"]
    oldboth = old["alert"][tiny] & old["last"]
    newboth = own["alert"][tiny] & new
    d = dict(
        original_hit_not_read=(orig & ~recall).sum(),
        original_hit_visible_lost=(lost & recall).sum(),
        original_hit_retained=retained.sum(),
        original_hit_absent=(orig & ~available).sum(),
        query_available=(opened & available).sum(),
        query_read=(opened & recall).sum(),
        micro_active=own["call"][tiny].sum(),
        active_hits=(own["call"][tiny] & obs).sum(),
        last_up=(new & ~old["last"]).sum(),
        last_down=(~new & old["last"]).sum(),
        alert_hit_up=(newboth & ~oldboth).sum(),
        alert_hit_down=(~newboth & oldboth).sum(),
        terminal_without_hit=(~new & own["alert"][tiny]).sum(),
        fixed_hit_and_alarm=(stable["alert"][tiny] & stable["last"]).sum(),
    )
    assert (
        d["original_hit_not_read"] + d["original_hit_visible_lost"] + d["original_hit_retained"] == orig.sum()
    )
    return d


def main():
    jobs = parents()[:2]
    score = read(jobs[0])["score"]
    meta = read(read(score)["geometry"])
    check = []
    for i, j in enumerate(jobs):
        s = read(j)
        assert s["score"] == score and s["keys"] == list(ARMS[i]) and not s["probe"]
        entries = {
            (r["product"], r["id"], r["arm"]): r["sha"]
            for r in csv.DictReader(parent_file(j, "checks.csv").open())
        }
        assert len(entries) == s["count"] == 774 * len(ARMS[i])
        check.append(entries)
    records = []
    drift = []
    for p in P:
        expired()
        rows, h, g, tiny, bank, (low, high) = data(meta["curve"], meta["read9"], p)
        ids = [r["id"] for r in rows + h]
        pri = policies(low, rows + h)
        mask = mask_cells([rows[k] for k in tiny], 56) > 0
        truth = select(high, 56, "far32")
        a, b = bank[280, "g2"], bank[784, "far32"]
        old = route(a["z"], b["z"], b["hit"], a["hit"], rows, g, tiny)
        opened = old["call"][tiny]
        saved = {}
        for i, j in enumerate(jobs):
            info = read(j, p + ".json")
            alt = donor(rows + h)
            assert (
                info["ids"] == ids and info["cross"] == alt.tolist() and info["cross2"] == alt[alt].tolist()
            )
            with np.load(parent_file(j, p + ".npz")) as archive:
                for k in ARMS[i]:
                    ids0 = slot(pri, k)
                    pos = archive[k + ".ix"]
                    np.testing.assert_array_equal(pos, ids0)
                    raw = archive[k + ".d"]
                    assert raw.shape == (len(ids), 1372 if k in REAL else 784)
                    for idx, vec in zip(ids, raw, strict=True):
                        assert check[i].pop((p, idx, k)) == sha(vec.tobytes())
                    full = np.full_like(high, -np.inf)
                    np.put_along_axis(full, pos[:, : raw.shape[1]], raw, axis=1)
                    valid = np.isfinite(full)
                    for mode, ix in allocation(low, pos):
                        if mode != "main" and k not in REAL:
                            break
                        keep = np.zeros_like(valid)
                        np.put_along_axis(keep, ix, True, 1)
                        assert np.all(keep.sum(1) == len(ix[0]))
                        label = k + "." + mode
                        x = select(np.where(keep, full, -np.inf), 56, "far32")
                        info, own, fixed = outcomes(rows, g, tiny, a, b, high, keep, truth, mask, x)
                        stats = detail(tiny, mask, old, truth, ix, keep, valid, opened, x, fixed, own)
                        if label == "mix.main":
                            ref = x
                        if mode == "main":
                            for group, subset in (("tiny", tiny[opened]), ("normal", g["neg"])):
                                delta = x.score[subset] - ref.score[subset]
                                eq = x.positions[subset] == ref.positions[subset]
                                drift.append(
                                    dict(
                                        product=p,
                                        arm=k,
                                        group=group,
                                        n=len(subset),
                                        raw_sum=delta.sum(),
                                        raw_abs_sum=np.abs(delta).sum(),
                                        raw_abs_max=np.abs(delta).max(),
                                        first=eq[:, 0].sum(),
                                        both=eq.all(1).sum(),
                                    )
                                )
                        records.append(
                            dict(
                                product=p,
                                arm=label,
                                readout="far32",
                                policy=k,
                                budget=ix.shape[1],
                                **info,
                                **stats
                            )
                        )
                        for name, v in dict(
                            score=x.score,
                            coords=x.positions.astype(np.int16),
                            alert=own["alert"],
                            call=own["call"],
                            fixed=fixed["alert"],
                            z=own["z"],
                        ).items():
                            saved[label + "." + name] = v
        save(p + ".json", dict(ids=ids))
        np.savez_compressed(OUT / (p + ".npz"), **saved)
    assert not any(check)
    totals = summarize_all(records)
    ref = {r["arm"]: r for r in csv.DictReader(parent_file(score, "macro.csv").open())}
    for r in totals:
        k, mode = r["arm"].split(".")
        original = "far32." + ("mix196pool" if k == "mean" else k + "196sample") + ".complete"
        if mode == "main" and original in ref:
            for m in ("m14", "joint", "last_both", "micro", "fp", "calls", "open_keep"):
                assert abs(float(ref[original][m]) - r[m]) < 1.0e-10
    table("macro.csv", totals)
    table("product.csv", records)
    table("drift.csv", drift)
    save(
        "summary.json",
        dict(
            score=score,
            jobs=jobs,
            policies=len(totals),
            dev=506,
            readout="far32",
            context="For synthetic contexts only main queries are valid locations and can be retrieved.",
            attribution="Original true call and hit. Loss from not reading any marked query or from a non-winning marked query.",
            budget="Query count from 1372 encoded patches. Extra reads all patches. Same 25088 full bank throughout.",
        ),
    )


if __name__ == "__main__":
    main()
