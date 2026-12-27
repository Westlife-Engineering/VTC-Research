"""R88 checks. Only this post-inference reader accesses Q09 and parent predictions."""
from collections import defaultdict
from hashlib import sha256

import numpy as np

from arm_checks import EVIDENCE, VISUAL, eq_or_fail, same
from control import R, digest, get, put, sha
from map_store import Evidence, expand
from online_equivalence import audit_physical
from pin_router import ARMS, GATES
from runio import product, rows
from study import path_for


LIMIT = 2.**-11
LOW, HIGH = "X_RO_2_FO", "X_OO_8_FO"
SOURCE = {"R01": [LOW, HIGH], "G84": ["r84_b_pin", "r84_a_pin", "r84_b_shift"],
          "G64": ["r64_all_ub"]}
# Independent channel numbering in Q09 order. Last column is the query translation.
PLAN = {
    "r88_b_pin": ((0, 1, 3), (2,), 0),
    "r88_a_pin": ((0,), (1, 2, 3), 0),
    "r88_b_shift": ((0, 1, 3), (2,), 288),
    "r88_full": ((0, 1, 2, 3), (), 0),
}
PROMPT = ("visual_hash", "position_hash_full", "ids_hash", "mask_hash", "n", "text_rows", "grid")


def signature(x):
    return sha256(x.tobytes(order="C")).hexdigest()


def expected(d, arm):
    keep, missing, shift = PLAN[arm]
    score = sum(d[i].astype(np.float64) for i in keep)
    top = np.lexsort((np.arange(576), -score))[:2].tolist()
    ids = [(i + shift) % 576 for i in top] if missing else []
    base = float(score[top[0]] + score[top[1]])
    value = base + sum(float(d[j, i]) for j in missing for i in ids)
    return top, ids, base, value


def refit(normal, arm):
    values = np.array([expected(d, arm)[3] for d in normal])
    median = float(np.median(values))
    mad = float(np.median(abs(values - median)))
    assert mad > 0
    cut = median + 1.255 * 1.4826 * mad
    return dict(cut=cut, median=median, mad=mad, score_sha=signature(values),
                support_high=int((values >= cut).sum()))


def price(n, arm):
    assert n in (12, 32)
    missing = PLAN[arm][1]
    counts = [8 if i in missing else 2304 for i in (1, 2, 3)]
    m = n*576*3584*2
    b = n*2304*1280*2*3
    return dict(references=n, middle_bytes=b, merger_bytes=m, bank_bytes=m+b, statistic_bytes=8,
                resident_bytes=m+b+8, rows_per_tap=counts, query_rows=sum(counts),
                pair_count=sum(counts)*2304*n, merger_pairs=576*576*n, index_bytes=16 if missing else 0)


def metadata(products):
    assert list(PLAN) == ARMS and GATES == SOURCE["G84"] + SOURCE["G64"]
    path = path_for("G84", "out/fits.json")
    fingerprint = sha(path)
    fits = get(path)
    old = get(path_for("G64", "out/fits.json"))
    cert = R/"bank/certified.json"
    signatures = get(cert)["products"]
    parent = get(path_for("D09", "out/summary.json"))
    assert parent["certificate"] == sha(cert)
    assert signatures.keys() == parent["products"].keys() == old.keys() == fits.keys() and len(fits) == 27
    out = {}
    for key in sorted(products):
        folder = R/"bank"/key
        before = parent["products"][key]
        assert sha(folder/"verified.json") == before["source"]
        bank = get(folder/"verified.json")
        ids = [r["id"] for r in bank["refs"]]
        count = len(ids)
        assert len(set(ids)) == count == before["n"] and bank["product"] == key
        normal_sha = sha(folder/"normal.npy")
        assert signatures[key] == before["normal"] == normal_sha
        normal = np.load(folder/"normal.npy", allow_pickle=False)
        assert normal.shape == (count, 4, 576) and normal.dtype == np.float32
        assert 0 <= normal.min() <= normal.max() <= 2
        for x in (fits[key], old[key]):
            assert x["ids"] == digest(ids) and x["n"] == count and x["source"] == normal_sha
        sizes = {k: bank["fields"][k]["bytes"] for k in ("merger", "layer8", "layer16", "layer24")}
        assert sizes["merger"] == count*576*3584*2
        assert all(sizes[k] == count*2304*1280*2 for k in sizes if k != "merger")
        source = bank["files"]["bank.safetensors"]["sha"]
        bank_sha = digest(dict(source=source, normal=normal_sha, ids=digest(ids), tensors=sizes))
        cuts, keys = {}, {}
        for arm, gate in zip(ARMS, GATES, strict=True):
            fit = refit(normal, arm)
            assert fit == fits[key]["gates"][gate]
            if arm == "r88_full":
                prior = old[key]["gates"]["all"]
                assert all(fit[k] == prior[k] for k in ("median", "mad", "cut"))
                assert fit["support_high"] == prior["roles"]["support"]["high"]
                assert signature(normal) == prior["loo_sha"]
            cuts[gate] = fit["cut"]
            keys[gate] = digest(dict(file=fingerprint, product=key, gate=gate, cut=fit["cut"]))
        out[key] = dict(n=count, source=source, bank_signature=bank_sha, normal=normal_sha, cuts=cuts,
                        fits_sha=fingerprint, fits=keys, tensors=sizes,
                        prices={a: price(count, a) for a in ARMS})
    return out


def compare(row, ref, d, best, cut):
    """Compare every physically evaluated patch before clipping, then every pooled cell."""
    arm = row["arm"]
    keep, missing, _ = PLAN[arm]
    top, cells, base, truth = expected(d, arm)
    assert row["nominees"] == top and row["checked_cells"] == cells
    assert row["base_sha"] == signature(d[list(keep)]) and row["merger_sha"] == signature(d[0])
    assert ref["maps_sha"] == signature(d)
    assert ref["signals"] == dict(pool=truth, cut=cut)
    assert set(row["maxima_sha"]) == {"8", "16", "24"}
    for j in keep[1:]:
        assert row["maxima_sha"][str(8*j)] == signature(best[j-1])
    if not missing:
        assert row["maps_sha"] == ref["maps_sha"] and row["supplement_sha"] is None and row["sparse"] == []
        actual = base
        pairs = []
    else:
        assert row["maps_sha"] is None
        assert ref["nominees"] == top and ref["supplement_ids"] == [cells]*len(missing)
        assert ref["base_sha"] == row["base_sha"]
        lookup = d[np.ix_(missing, cells)]
        assert ref["supplement_sha"] == signature(lookup)
        raw = np.asarray(row["sparse"], dtype=np.float64)
        assert raw.shape == (len(missing), 8) and np.isfinite(raw).all()
        measured = raw.astype(np.float32)
        assert np.array_equal(measured, raw)
        for j, line in zip(missing, measured, strict=True):
            assert row["maxima_sha"][str(8*j)] == signature(line)
        held = best.reshape(3, 576, 4)[np.ix_(np.array(missing)-1, cells)].reshape(-1, 8)
        err = abs(raw-held)
        assert err.max() <= LIMIT, (row["id"], arm, "sparse maximum", float(err.max()))
        pooled = (np.float32(1.) - np.clip(measured, -1., 1.)).reshape(-1, 2, 4).max(2)
        assert row["supplement_sha"] == signature(pooled)
        actual = base + sum(map(float, pooled.ravel()))
        pairs = []
        changed = measured.view(np.uint32) != held.view(np.uint32)
        for h, j in enumerate(missing):
            for r in np.flatnonzero(changed[h]):
                c = cells[r//4]
                pairs.append(dict(tap=8*j, cell=c, corner=int(r%4), patch=4*c+int(r%4),
                                  actual=float(raw[h, r]), expected=float(held[h, r]),
                                  abs=float(err[h, r])))
    assert row["signals"] == dict(pool=actual, cut=cut)
    cell_delta = abs(pooled.astype(float)-lookup) if missing else np.empty(0)
    gap = actual - truth
    assert abs(gap) <= float(cell_delta.sum())
    flip = (actual >= cut) != (truth >= cut)
    assert not flip or (pairs and gap and abs(truth-cut) <= abs(gap))
    detail = dict(id=row["id"], arm=arm, nominees=top, checked_cells=cells, cut=cut,
                  live=actual, replay=truth, gap=gap, flip=flip, changes=pairs)
    totals = dict(nonexact=int(bool(pairs)), sparse_rows=8*len(missing), changed_rows=len(pairs),
                  changed_cells=int(np.count_nonzero(cell_delta)), pool_changed=int(gap != 0.),
                  pool_increased=int(gap > 0.), pool_decreased=int(gap < 0.), abs_pool=abs(gap),
                  flips=int(flip), up=int(flip and gap > 0), down=int(flip and gap < 0),
                  max_abs=max((p["abs"] for p in pairs), default=0.),
                  max_cell_abs=float(cell_delta.max(initial=0.)), max_pool_abs=abs(gap))
    return totals, detail


def check(group, basis, desc, rec, witness, sim):
    assert sim.shape == (desc["n"], 7488) and sim.dtype == np.float32
    d = expand(sim)
    best = sim[:, 576:].max(0).reshape(3, 2304)
    first = group[ARMS[0]]
    assert witness["n"] == desc["n"] and witness["support_index"] is None
    assert witness["maps"] == signature(d) and witness["visual"] == first["visual_hash"]
    assert witness["signature"] == digest({k: first[k] for k in PROMPT})
    assert first["role"] == rec["role"] and first["sha256"] == rec["sha256"]
    result = {}
    for arm, gate in zip(ARMS, GATES, strict=True):
        row, ref = group[arm], basis[gate]
        assert row["arm"] == arm and row["gate_arm"] == ref["arm"] == gate
        assert row["bank_signature"] == desc["bank_signature"] and row["fits_sha"] == desc["fits_sha"]
        assert row["fit_sha"] == desc["fits"][gate]
        for k, v in price(desc["n"], arm).items():
            assert row[k] == v, (row["id"], arm, k)
        same(first, row, ("merger_sha", "gram_sha"))
        counts, detail = compare(row, ref, d, best, desc["cuts"][gate])
        for x, value in ((ref, detail["replay"]), (row, detail["live"])):
            low = value < detail["cut"]
            action = LOW if low else HIGH
            assert x["branch"] == ("L" if low else "H") and x["action"] == action
            assert x["k"] == x["steps"] == 192 and x["x"] is None
            same(x, basis[action], (*VISUAL, *EVIDENCE, "n", "text_rows", "action", "steps"))
        assert ref["action_source"] == ref["readout_source"] == "R01"
        assert ref["readout_arm"] == basis[ref["action"]]["readout_arm"]
        assert row["tracks"] == {row["action"]: 192} and not row["dual"] and not row["local_used"]
        assert row["residual_used"] is (row["branch"] == "L")
        assert row["nearest_sha"] == (witness["nearest"] if row["residual_used"] else None)
        for x in (basis[LOW], basis[HIGH], ref, *group.values()):
            eq_or_fail(row, x)
        if not detail["flip"]:
            same(row, ref, (*EVIDENCE, "action", "branch"))
        origin = group[row["readout_arm"]]
        assert origin["readout_arm"] == origin["arm"]
        same(row, origin, ("selected", "position_hash", "yes", "no", "score"))
        counts.update(row_pairs=row["pair_count"], merger_pairs=row["merger_pairs"],
                      full_pairs=3*2304**2*desc["n"], query_rows=row["query_rows"],
                      index_bytes=row["index_bytes"], residual=int(row["residual_used"]),
                      tap_signatures=len(row["maxima_sha"]), sparse_signatures=len(row["sparse"]),
                      full_signatures=3-len(row["sparse"]), nearest_signatures=int(row["nearest_sha"] is not None),
                      changed_set=int(row["selected"] != ref["selected"]),
                      changed_score=int(row["score"] != ref["score"]))
        result[arm] = counts, detail
    return result


def audit(root, frozen):
    assert set(frozen["cpu"]) == {"G64", "G84", "D09"}
    cfg = frozen["config"]
    assert {"R00a1", "R01", "Q09"} <= set(cfg["requires"])
    path = path_for("G84", "out/fits.json")
    assert frozen["assets"][str(path)] == sha(path)
    samples = {v["id"]: v for v in rows(cfg["samples"])}
    maxima = defaultdict(dict)
    worst, flips = {}, []
    with Evidence("Q09") as source:
        assert source.root.name in frozen["parent_run_ids"]

        def independent(group, basis, desc):
            sid = group[ARMS[0]]["id"]
            rec = samples[sid]
            values = check(group, basis, desc, rec, source.index[sid], source.read(rec, full=True)["maxima"])
            aggregates = {}
            for arm, (counts, event) in values.items():
                key = rec["dataset"], rec["role"], arm, group[arm]["branch"]
                peaks = maxima[key]
                for name in ("max_abs", "max_cell_abs", "max_pool_abs"):
                    peaks[name] = max(peaks.get(name, 0.), counts.pop(name))
                if event["changes"]:
                    peak = max(event["changes"], key=lambda x: x["abs"])
                    if arm not in worst or peak["abs"] > worst[arm]["abs"]:
                        worst[arm] = dict(id=sid, product=product(rec), role=rec["role"], **peak)
                if event["flip"]:
                    flips.append(dict(product=product(rec), role=rec["role"], **event))
                aggregates[arm] = counts
            return aggregates

        result = audit_physical(root, frozen, "pin_router", ARMS, SOURCE, metadata, independent)
    out = root/"arm_checks.json"
    report = get(out)
    for line in report["summary"]:
        line.update(maxima.pop(tuple(line[k] for k in ("dataset", "role", "arm", "branch"))))
    assert not maxima and len(flips) == sum(v["flips"] for v in report["summary"])
    report.update(limit=LIMIT, worst=worst, flips=flips,
                  exact=not worst, same_dispatch=not flips)
    put(out, report)
    return dict(result, arm_checks=sha(out), pin_exact=not worst, pin_flips=len(flips))
