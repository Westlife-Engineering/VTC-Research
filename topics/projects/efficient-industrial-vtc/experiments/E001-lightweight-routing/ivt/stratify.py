"""Post-generation mask coverage and selection overlap without reading any pixel labels into inference."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from mmad import TASKS
from .endpoints import transitions
from .estimates import ci, cluster_counts, csv_write
from .spec import RUNS, read, sha

JOIN_SHA = "765865d797ad1d79dc22085b62a4ffcb7662b9f24307ea149ae7816457ddd204"


def selections(result, out):
    """Compare footprints, including the small set relative to the same selector's larger set."""
    arms = [method for col,method in result.names if col == "last" and method != "full"]
    kept = {}
    per_arm, overlap = [], []
    for method in arms:
        used = result.keep["last",method]
        assert used == result.keep["all",method]
        ids = np.array([used[i] for i in range(len(result.images))])
        assert np.all(np.diff(ids, axis=-1) > 0)
        marks = np.zeros((len(used), 576), dtype=bool)
        np.put_along_axis(marks, ids, True, axis=1)
        kept[method] = marks
        grid = marks.reshape(len(used),24,24)
        per_arm.append(dict(arm=method, k=ids.shape[1], images=len(marks),
                            occupied_rows=np.mean(grid.any(axis=2).sum(axis=1)),
                            occupied_cols=np.mean(grid.any(axis=1).sum(axis=1)),
                            repeated_cutoff=result.cut["last",method] if method.startswith("vs-") else None,
                            split_cutoff=result.tied["last",method] if method.startswith("vs-") else None))
    for a,b in combinations(arms,2):
        am, ad = a.rsplit("-",1)
        bm, bd = b.rsplit("-",1)
        if am != bm and ad != bd:
            continue
        x,y = kept[a],kept[b]
        both = (x & y).sum(axis=1)
        jaccard = both / (x | y).sum(axis=1)
        small = np.minimum(x.sum(axis=1),y.sum(axis=1))
        overlap.append(dict(left=a, right=b, images=len(x), same_or_nested=int((both == small).sum()),
                            common_mean=both.mean(), iou=jaccard.mean(), smaller_in_larger=(both / small).mean()))
    csv_write(out / "footprint.csv", per_arm)
    csv_write(out / "selection-overlap.csv", overlap)


def area_ratio(selection, record):
    if selection is None:
        return 1., 1.
    mask = set(selection)
    cover = [mass for i,mass in zip(record["cells"],record["mass"],strict=True) if i in mask]
    return sum(cover)/sum(record["mass"]), len(cover)/len(record["cells"])


def finite_interval(diff, denominator):
    """Use only draws where at least one sampled image has this question."""
    valid = denominator > 0
    return ci(100*diff[valid]/denominator[valid]) if valid.any() else (None, None)


def by_mask(result, out, repeats=2000):
    data = RUNS / "mmad/evaluation-regions.json"
    assert sha(data) == JOIN_SHA
    records = read(data)
    hits = result.hits
    meta = result.meta
    names = result.names
    task = np.maximum(0, meta["slot"]-1)
    outcomes, breakdown, coverage = [], [], []
    for source in ("VisA","MVTec-AD"):
        for micro in (True, False):
            rows = [(result.image_index[k],r) for k,r in records.items()
                    if r["source"]==source and r["micro"]==micro]
            rows.sort()
            images = [i for i, r in rows]
            strata = {}
            for i, r in rows:
                assert r["image"] == result.images[i]["sha256"]
                assert strata.setdefault(r["group"],r["category"]) == r["category"]
            groups = {key:i for i,key in enumerate(strata)}
            owners = np.array([groups[r["group"]] for i,r in rows])
            weights = cluster_counts(list(strata.values()), repeats)
            # Repeat all views in a sampled physical group with the same multiplicity.
            by_image = weights[:,owners].astype(np.float64)
            row_number = np.full(len(result.images), -1)
            row_number[images] = np.arange(len(images))
            qowner = row_number[meta["owner"]]
            meta_row = dict(source=source, area="micro" if micro else "other",
                            images=len(images), groups=len(groups))
            shares = {}
            for j,(projection,method) in enumerate(names):
                if method in shares:
                    assert result.keep["last",method] == result.keep[projection,method]
                    continue
                portions = np.array([area_ratio(result.keep[projection,method][i],r) for i,r in rows])
                mass, cells = portions.T
                shares[method] = mass
                coverage.append(dict(**meta_row, arm=method, any_hit=int((mass>0).sum()),
                                     any_hit_pct=100*(mass>0).mean(), area_pct=100*mass.mean(),
                                     cells_pct=100*cells.mean(), full_coverage=int((mass==1).sum())))
            for t, label in enumerate(TASKS):
                ok = (qowner >= 0) & (task == t)
                if not ok.any():
                    continue
                ids = qowner[ok]
                local = hits[ok]
                den = by_image @ np.bincount(ids, minlength=len(rows))
                arr = np.zeros((len(rows), len(names)), dtype=np.float64)
                np.add.at(arr, ids, local)
                num = by_image @ arr
                for j, (projection, method) in enumerate(names):
                    ref = names.index((projection,"full"))
                    combined = dict(**meta_row, projection=projection, arm=method, task=label)
                    delta = 100*(local[:,j].mean()-local[:,ref].mean())
                    lo, hi = finite_interval(num[:,j]-num[:,ref], den)
                    outcomes.append(dict(**combined, **transitions(local[:,ref],local[:,j]),
                                         accuracy=100*local[:,j].mean(), delta_pp=delta, lo_pp=lo, hi_pp=hi,
                                         draws=int((den>0).sum()), empty_draws=int((den==0).sum())))
                    if t not in (0,2) or projection != "last":
                        continue
                    for match in (False,True):
                        part = (shares[method][ids]>0) == match
                        breakdown.append(dict(**combined, intersects=int(match),
                                              **transitions(local[part,ref], local[part,j])))
    csv_write(out / "region-coverage.csv", coverage)
    csv_write(out / "region-answers.csv", outcomes)
    csv_write(out / "region-conditioned.csv", breakdown)
