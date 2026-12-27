"""D97j. Does directing fine rows at defects improve the actual decision? A only."""
from __future__ import annotations

from collections import defaultdict
import csv
from itertools import groupby
import json
import math
from pathlib import Path
import sys

import numpy as np

R, S, B, T = range(4)
NAMES = ("m97_residual", "m97_shift", "m97_blur", "m97_blur_shift")
PAIRS = ((R, B), (S, T), (R, S), (B, T))
METRICS = {"tiny_recall": "tiny", "recall": "anomaly", "fpr": "normal"}
TABLES = ("cuts", "pairs", "interaction", "counterexamples")
CELLS = ("neither", "res_only", "shift_only", "both")


def config():
    return dict(name="D97j", program="mosaic_effects.py", kind="analysis", parents=["D97","R97","S97"],
                pred=["R97"], samples=["A","calibration"], reserve_bytes=100_000_000,
                decision="records/D97j.md", code=["paired.py","mosaic_verify.py","test_mosaic_effects.py"],
                arms=list(NAMES), pairs=[[NAMES[x], NAMES[y]] for x,y in PAIRS],
                outputs=["summary.json", "cases.jsonl", *(k+".csv" for k in TABLES)])


def close(a, b):
    if b is None:
        assert a is None, (a, b)
    else:
        assert math.isclose(a, b, rel_tol=0, abs_tol=1e-10), (a, b)


def threshold(cal):
    assert cal.ndim == 2 and len(cal) and np.isfinite(cal).all()
    return np.sort(cal, axis=0)[(19*len(cal)+19)//20-1]


def did(cells):
    """Input last axis R,S,B,T. Use signed integers for binary interactions."""
    x = np.asarray(cells)
    if x.dtype.kind == "b":
        x = x.astype(np.int8)
    return (x[..., R] - x[..., S]) - (x[..., B] - x[..., T])


def masks(labels, tiny):
    assert not np.any(tiny & ~labels)
    return dict(normal=~labels, tiny=tiny, other=labels & ~tiny, anomaly=labels)


def strata(labels, tiny, area):
    """Use the same two footprints even for within-layout true versus blurred detail."""
    total, left, right = area.T
    assert np.array_equal(total > 0, labels)
    assert np.all((area >= 0) & (area <= total[:, None]))
    for size, mask in masks(labels, tiny).items():
        yield size, "all", "all", mask
        if size == "normal":
            continue
        for event, a, b in (("half", 2*left >= total, 2*right >= total),
                            ("zero", left == 0, right == 0)):
            code = a.astype(int) + 2*b
            for i, cell in enumerate(CELLS):
                yield size, event, cell, mask & (code == i)


def geometry(sample, record):
    for k in ("id", "group_id", "role", "dataset", "product", "sha256", "pixel_sha", "annotation_sha256"):
        assert record[k] == sample[k], k
    assert record["role"] == "A" and record["size"] == (
        "tiny" if sample["tiny"] else "other" if sample["label"] else "normal")
    area = record["area144"]
    assert len(area) == 144 and all(type(x) is int and x >= 0 for x in area)
    total = sum(area)
    assert total == 144 * sample.get("area", 0) and bool(total) == bool(sample["label"])
    d = record["scores"]["residual"]
    assert len(d) == 144 and all(math.isfinite(v) and v >= 0 for v in d)
    res = sorted(range(144), key=lambda i: -d[i])[:16]
    shifted = [12*(i//12)+(i+6)%12 for i in res]
    assert res == record["order"]["residual"][:16] and shifted == record["order"]["shift"][:16]
    return (total, sum(area[i] for i in res), sum(area[i] for i in shifted)), sorted(res), sorted(shifted)


def _unique(rows, key):
    out = {}
    for row in rows:
        k = key(row)
        assert k not in out
        out[k] = row
    return out


def load(state):
    import study as st
    import paired
    import mosaic_verify as mv
    from verify_run import readlines

    cfg = config()
    assert state["config"] == cfg and tuple(mv.ARMS[:4]) == NAMES
    assert state["samples"] == {k: st.sha(st.manifest(k)) for k in cfg["samples"]}
    source = {}
    for j, tag in enumerate(cfg["parents"]):
        root, f, status, files = st.info(tag)
        assert root.name == state["parents"][j] and status["receipt"] == state["receipts"][tag]
        assert f["samples"] == ({"A":state["samples"]["A"]} if tag == "D97" else state["samples"])
        source[tag] = f
        if tag == "R97":
            paths = files
    assert source["R97"]["cpu"]["D97"] == dict(run_id=state["parents"][0],receipt=state["receipts"]["D97"])
    assert source["S97"]["receipts"]["R97"] == state["receipts"]["R97"]
    assert source["S97"]["config"]["pred"] == ["R01","R97"]
    assert source["R97"]["config"]["level"] == "complete"
    assert source["R97"]["config"]["arms"] == mv.ARMS
    assert source["R97"]["code"]["mosaic_verify.py"] == state["code"]["mosaic_verify.py"]
    assert source["S97"]["code"]["paired.py"] == state["code"]["paired.py"]
    samples = paired.manifests(st.manifest("A"), st.manifest("calibration"))
    assert len(samples) == 12221
    locations = {}
    for o in readlines(st.path_for("D97", "out/observations.jsonl")):
        sid = o["id"]
        assert sid not in locations
        locations[sid] = geometry(samples[sid], o)
    assert len(locations) == 2381 and set(locations) == {i for i,r in samples.items() if r["role"] == "A"}
    # No image/annotation bytes and no R01 reads. R97 contains all 12 fresh outputs.
    data = []
    seen = set()
    assert paths and all(Path(p).name == "predictions.jsonl" for p in paths)
    for file in paths:
        st.check_stop()
        for sid, block in groupby(readlines(file), key=lambda z:z["id"]):
            assert sid in samples and sid not in seen
            seen.add(sid)
            x = samples[sid]
            batch = _unique(block, lambda r:r["arm"])
            assert list(batch) == mv.ARMS
            for arm, item in batch.items():
                mv.row(item,x,arm)
            mv.compare(batch)
            area = (0, 0, 0)
            if x["role"] == "A":
                area, left, right = locations.pop(sid)
                for j, arm in enumerate(NAMES):
                    assert batch[arm]["fine"] == (left if j in (R,B) else right)
            data.append(dict(id=sid, group=x["group_id"], ds=x["dataset"], product=x["product"],
                             role=x["role"], label=bool(x["label"]), tiny=x["tiny"], area=area,
                             scores=[batch[m]["score"] for m in mv.ARMS],
                             active=[batch[m]["active_sha"] for m in NAMES],
                             position=[batch[m]["position_hash"] for m in NAMES]))
    assert seen == set(samples) and not locations
    summary = st.get(st.path_for("S97", "out/summary.json"))
    products = st.get(st.path_for("S97", "out/details.json"))["products"]
    assert summary["split"] == "A" and summary["seed"] == 42 and summary["resamples"] == 2000
    assert summary["design"]["factorials"]["alignment_detail"] == [NAMES[i] for i in (T,B,S,R)]
    assert all(summary["selected_counts"][a] == 0 for a in mv.ARMS)
    return data, mv.ARMS, summary, products


def _auc(scores, labels):
    """Per-product positive-vs-negative pairs, half credit for exact ties."""
    if not labels.any() or labels.all():
        return None
    v = scores[labels,None] - scores[~labels][None,:]
    return float((v > 0).mean() + .5*(v == 0).mean())


def verify_score(report, names, score, cuts, y, tiny, products):
    """Check all available mosaic arms, the four pairs and the frozen 2x2."""
    quality = _unique(report["quality"], lambda r:r["arm"])
    pairs = _unique(report["pairs"], lambda r:(r["candidate"], r["reference"]))
    effects = _unique(report["effects"],lambda r:(r["factorial"],r["effect"]))
    calls = score > cuts
    checks = 0
    for j, arm in enumerate(names):
        q = quality[arm]
        auc = [_auc(score[ii,j],y[ii]) for ii in products]
        valid = [z for z in auc if z is not None]
        assert q["denominator"]["macro_auroc"] == len(valid)
        close(q["macro_auroc"]["point"], 100*sum(valid)/len(valid) if valid else None)
        checks += 1
    for metric, size in METRICS.items():
        mask = masks(y,tiny)[size]
        n = int(mask.sum())
        hits = calls[mask].sum(axis=0)
        def rate(diff):
            return 100*float(diff)/n if n else None
        for j, arm in enumerate(names):
            q = quality[arm]
            assert q["denominator"][metric] == n and q["numerator"][metric] == hits[j]
            close(q[metric]["point"], rate(hits[j]))
            checks += 1
        for a,b in PAIRS:
            ref = pairs[NAMES[a],NAMES[b]]
            close(ref[metric]["point"], rate(hits[a]-hits[b]))
            fixed = score[mask,a] > cuts[mask,b]
            close(ref["fixed_threshold"][metric]["point"], rate(fixed.sum()-hits[b]))
            win = (calls[mask,a] == y[mask]) & (calls[mask,b] != y[mask])
            loss = (calls[mask,a] != y[mask]) & (calls[mask,b] == y[mask])
            assert ref["transitions"][metric] == dict(n=n, rescued=int(win.sum()), lost=int(loss.sum()))
            checks += 1
        for contrast, delta in (("first",(hits[B]-hits[T]+hits[R]-hits[S])/2),
                                ("second",(hits[S]-hits[T]+hits[R]-hits[B])/2),
                                ("interaction",did(hits))):
            close(effects["alignment_detail",contrast][metric]["point"], rate(delta))
            checks += 1
    return checks



def contrasts(s, cuts):
    own = did(s > cuts)
    matched = did(s > cuts[:, [B,T,B,T]])
    common = did(s > cuts[:, B,None])
    return dict(own=own, matched=matched, common=common, calibration=own-matched, raw=did(s))


def interaction(meta, score, cuts):
    out = dict(meta)
    if len(score):
        for key, values in contrasts(score,cuts).items():
            out[key+"_avg"] = values.mean()
            out[key+"_pos"] = (values > 0).sum()
            out[key+"_neg"] = (values < 0).sum()
            if key != "raw":
                out[key+"_net"] = values.sum()
                out[key+"_pp"] = 100*values.mean()
        assert out["calibration_net"] == out["own_net"] - out["matched_net"]
    return out


def changes(meta, score, cuts, active, position, i, j):
    row = dict(**meta, candidate=NAMES[i], reference=NAMES[j])
    if not len(score):
        return row
    x, ref = score[:,i], score[:,j]
    same = active[:,i] == active[:,j]
    same_pos = position[:,i] == position[:,j]
    equal = x == ref
    assert np.all(~(same & same_pos) | equal)
    if (i,j) in ((R,B),(S,T)):
        assert same_pos.all()
    row.update(mean_score=x.mean(),mean_ref=ref.mean(),mean_delta=(x-ref).mean(),
               mean_abs_delta=np.abs(x-ref).mean(),higher=(x > ref).sum(),lower=(x < ref).sum(),
               equal=equal.sum(),same_active=same.sum(),same_position=same_pos.sum(),
               same_input=(same & same_pos).sum(),changed_active_tied=(~same & equal).sum())
    prev = ref > cuts[:,j]
    own = x > cuts[:,i]
    fixed = x > cuts[:,j]
    row.update(ref_alarm=prev.sum(), threshold_flip=(own != fixed).sum(),
               threshold_only=((own != prev) & (fixed == prev)).sum(),
               canceled=((fixed != prev) & (own == prev)).sum(),
               same_score_flip=(equal & (own != prev)).sum())
    assert row["threshold_flip"] == row["threshold_only"] + row["canceled"]
    for key, alarm in (("fixed",fixed),("own",own)):
        up, down = alarm & ~prev, prev & ~alarm
        row[key+"_alarm"] = alarm.sum()
        row[key+"_up"], row[key+"_down"] = up.sum(), down.sum()
        if meta["size"] != "calibration":
            rescue, loss = (down,up) if meta["size"] == "normal" else (up,down)
            row[key+"_rescued"], row[key+"_lost"] = rescue.sum(), loss.sum()
    return row


def failures(score, cuts, area):
    # Nonempty defect masks only. All gates here are retrospective.
    calls = score > cuts
    x, y = calls[:,R], calls[:,S]
    b, t = calls[:,B], calls[:,T]
    total, res, shift = area.T
    more = res > shift
    half = (2*res >= total) & (2*shift < total)
    clean = half & (shift == 0)
    miss = more & ~x
    # Strict loss under each arm's cutoff, either side's common cutoff and both blur controls.
    low = cuts.min(axis=1)
    high = cuts.max(axis=1)
    return dict(more=more, more_missed=miss, more_lost=miss & y, more_rescued=more & x & ~y,
                more_missed_both=miss & ~y, more_blur_loss=miss & b,
                more_score_not_up=more & (score[:,R] <= score[:,S]),
                half_only=half, half_only_miss=half & ~x, half_only_loss=half & ~x & y,
                complete_no_shift=(res == total) & (shift == 0),
                complete_no_shift_miss=(res == total) & (shift == 0) & ~x,
                clean=clean, clean_miss=clean & ~x, clean_loss=clean & ~x & y,
                all_cut_miss=clean & (score[:,R] <= low),
                all_cut_loss=clean & (score[:,R] <= low) & (score[:,S] > high),
                clean_all_miss=clean & ~x & ~y & ~b & ~t)


def summarize(data, names, scorecard, product_reports):
    assert tuple(names[:4]) == NAMES
    reports = _unique(product_reports,lambda r:(r["dataset"],r["product"]))
    groups = defaultdict(list)
    for i, r in enumerate(data):
        groups[r["ds"],r["product"],r["role"]].append(i)
    assert set(groups) == {(d,b,k) for d,b in reports for k in ("A","calibration")}
    score = np.asarray([r["scores"] for r in data], dtype=np.float64)
    assert score.shape == (len(data),len(names)) and np.isfinite(score).all()
    cuts = np.full_like(score,np.nan)
    y = np.asarray([r["label"] for r in data],bool)
    tiny = np.asarray([r["tiny"] for r in data],bool)
    area = np.asarray([r["area"] for r in data],np.int64)
    active = np.asarray([r["active"] for r in data])
    pos = np.asarray([r["position"] for r in data])
    gid = np.asarray([r["group"] for r in data])
    tables = {k:[] for k in TABLES}
    cases = []
    nchecks = 0
    for (ds,b), report in reports.items():
        ci = groups[ds,b,"calibration"]
        ai = groups[ds,b,"A"]
        v = threshold(score[ci])
        cuts[ci+ai] = v
        assert not y[ci].any() and len(ci) == report["calibration"]
        assert len(set(gid[ci])) == report["calibration_groups"]
        for j,a in enumerate(names):
            assert v[j] == report["thresholds"][a]["point"]
            tables["cuts"].append(dict(dataset=ds,product=b,arm=a,calibration=len(ci),
                        threshold=v[j],above=(score[ci,j] > v[j]).sum(),equal=(score[ci,j] == v[j]).sum()))
    assert np.isfinite(cuts).all()
    for ds in sorted({k[0] for k in reports}):
        items = sorted(b for d,b in reports if d == ds)
        for b in [*items,"ALL"]:
            keep = items if b == "ALL" else [b]
            ai = np.array([i for p in keep for i in groups[ds,p,"A"]])
            ci = np.array([i for p in keep for i in groups[ds,p,"calibration"]])
            pids = np.array([data[i]["product"] for i in ai])
            if b == "ALL":
                report = {key:[r for r in scorecard[key] if r["dataset"] == ds]
                          for key in ("quality","pairs","effects")}
            else:
                report = reports[ds,b]
            nchecks += verify_score(report,names,score[ai],cuts[ai],y[ai],tiny[ai],[pids == p for p in keep])
            def describe(index,size,event="all",cell="all"):
                meta = dict(dataset=ds,product=b,size=size,event=event,cell=cell,
                            n=len(index),groups=len(set(gid[index])))
                z = score[index,:4]
                v = cuts[index,:4]
                if size != "calibration":
                    tables["interaction"].append(interaction(meta,z,v))
                for i,j in PAIRS:
                    tables["pairs"].append(changes(meta,z,v,active[index],pos[index],i,j))
            describe(ci,"calibration")
            for size, event, cell, mask in strata(y[ai],tiny[ai],area[ai]):
                ix = ai[mask]
                describe(ix,size,event,cell)
                if event != "all" or size == "normal":
                    continue
                flags = failures(score[ix,:4],cuts[ix,:4],area[ix])
                totals = {k:int(v.sum()) for k,v in flags.items()}
                assert totals["more_missed"] == totals["more_lost"] + totals["more_missed_both"]
                assert totals["clean_loss"] >= totals["all_cut_loss"]
                assert totals["all_cut_miss"] >= totals["all_cut_loss"]
                tables["counterexamples"].append(dict(dataset=ds,product=b,size=size,n=len(ix),
                                                        groups=len(set(gid[ix])),**totals))
                if size == "anomaly" and b != "ALL":
                    for k in np.flatnonzero(flags["more_missed"]):
                        i = ix[k]
                        cases.append(dict(id=data[i]["id"],group_id=data[i]["group"],dataset=ds,product=b,
                                          size="tiny" if tiny[i] else "other",area144=area[i].tolist(),
                                          scores=score[i,:4].tolist(),cuts=cuts[i,:4].tolist(),
                                          flags=[name for name,a in flags.items() if a[k]]))
    check_tables(tables,cases)
    return tables,cases,nchecks



def check_tables(tables, cases):
    def key(r):
        return r["dataset"],r["product"],r["size"],r["event"],r["cell"]
    p = _unique(tables["pairs"],lambda r:(key(r),r["candidate"],r["reference"]))
    interaction_rows = _unique(tables["interaction"],key)
    for k,row in interaction_rows.items():
        d,b,size,event,cell = k
        def diff(i,j,mode):
            q = p[k,NAMES[i],NAMES[j]]
            assert q["n"] == row["n"]
            return q.get(mode+"_up",0)-q.get(mode+"_down",0)
        assert row.get("own_net",0) == diff(R,S,"own")-diff(B,T,"own")
        assert row.get("matched_net",0) == diff(R,B,"fixed")-diff(S,T,"fixed")
        if size != "normal" and event == "all":
            for field in ("n","own_net","matched_net","common_net","calibration_net"):
                for part in ("half","zero"):
                    assert row.get(field,0) == sum(interaction_rows[d,b,size,part,z].get(field,0)
                                                   for z in CELLS)
    assert len(set(r["id"] for r in cases)) == len(cases)
    for r in tables["counterexamples"]:
        d,b,size = r["dataset"],r["product"],r["size"]
        n = sum(x["dataset"] == d and (b == "ALL" or x["product"] == b)
                and (size == "anomaly" or x["size"] == size) for x in cases)
        assert n == r["more_missed"]
        assert r["half_only"] == interaction_rows[d,b,size,"half","res_only"]["n"]
        assert r["half_only_loss"] == p[(d,b,size,"half","res_only"),NAMES[R],NAMES[S]].get("own_lost",0)


def main(path):
    import study as st
    state = st.get(path)
    data,names,summary,products = load(state)
    assert len(products) == 27 and {r["dataset"] for r in products} == {"VisA","MVTec"}
    tables,cases,verified = summarize(data,names,summary,products)
    st.check_stop()
    out = path.parent/"out"
    out.mkdir()
    for name, table in tables.items():
        with (out/(name+".csv")).open("x",newline="") as f:
            cols = list(dict.fromkeys(k for row in table for k in row))
            writer = csv.DictWriter(f,cols,lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    with (out/"cases.jsonl").open("x") as f:
        for x in cases:
            f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+"\n")
    st.put(out/"summary.json",dict(phase="D97j",split="A",parents=state["receipts"],
           samples=state["samples"],images=sum(r["role"]=="A" for r in data),
           calibration=sum(r["role"]=="calibration" for r in data),products=len(products),
           case_order=list(NAMES),cases=len(cases),rows={k:len(v) for k,v in tables.items()},
           s97_arms=names,point_checks=verified,resamples=0),new=True)
    print("S97 point checks",verified,"products",len(products),"coverage-up misses",len(cases))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
