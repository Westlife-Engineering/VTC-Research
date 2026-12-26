"""Synthetic only. No reference archives, GT manifests, models or device jobs."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from expansion import bank_sensitivity as bs
from signalops.provenance import digest, sha, write
from signalops.windows import cpu_select


def _grid(h, w, area):
    side = min(int(np.sqrt(w*h*area/200)), w, h, max(w,h)//2)

    def starts(size):
        return sorted(set(range(0, size-side+1, max(1, side//8))) | {size-side})

    return side, [(x, y) for y, x in product(starts(h), starts(w))]


@pytest.mark.parametrize("area", [5, 10, 20])
@pytest.mark.parametrize("flat", [False, True])
def test_all_greedy_ties_against_brute_force_per_pixel_counts(area, flat):
    uid = "b"*64
    h, w = 7, 10
    number = np.arange(h*w).reshape(h,w)
    image = np.ones((h,w)) if flat else (number % 11).astype(float)
    target = (number % 5 == 2) | (number % 7 == 0)
    s, cells = _grid(h,w,area)
    above, equal = image > image.max(), image == image.max()
    counts = np.array([[test[y:y+s,x:x+s].sum() for test in (above,equal)]
                       for x,y in cells], dtype=np.int32)
    header = [0, equal.sum(), int(flat), 0]
    selected, options = bs.tie_options(w,h,area,counts,header,uid)
    assert selected == cpu_select(image, uid, ((area,10),))[0]
    assert options[:,5].sum() == 1
    assert options[options[:,5] == 1, :5][0].tolist() == selected[2:7]

    def score(i):
        return counts[i,1]

    # Maximize the ordered pair lexicographically only at step one.
    # Step two is conditional on each *individual* tied first rectangle.
    legal = {i: [j for j,(x2,y2) in enumerate(cells) if max(abs(x-x2),abs(y-y2)) >= s]
             for i,(x,y) in enumerate(cells)}
    highest = max(score(i) for i in legal if legal[i])
    expected = set()
    for i, js in legal.items():
        if js and score(i) == highest:
            best = max(map(score, js))
            expected.update((*cells[i], *cells[j]) for j in js if score(j) == best)
    assert len(options) == len(expected)
    assert set(map(tuple, options[:,:4])) == expected
    totals = bs.measure_options(options, *np.nonzero(target))
    expected = [target[y:y+s,x:x+s].sum()+target[v:v+s,u:u+s].sum() for x,y,u,v in options[:,:4]]
    np.testing.assert_array_equal(totals, expected)


@pytest.mark.parametrize("area", [5, 10, 20])
def test_both_strict_and_fractional_mass_in_a_tie(area):
    h, w = 11, 19
    image = np.zeros((h, w), dtype=np.float32)
    image.ravel()[::9] = 1.
    image[2, 4] = 2.
    image[8, 14] = 3.
    s, cells = _grid(h, w, area)
    # The target mass is 2.09 pixels. Two pixels are strictly above the
    # boundary. All pixels scored one share the remaining 0.09.
    strict, equal = image > 1, image == 1
    counts = np.array([[mask[y:y+s, x:x+s].sum() for mask in (strict, equal)]
                       for x, y in cells], dtype=np.int32)
    selected, options = bs.tie_options(w, h, area, counts, [2, equal.sum(), 0, 0], "a"*64)
    assert selected == cpu_select(image, "a"*64, ((area,10),))[0]
    weights = strict.astype(float) + equal * (.09 / equal.sum())
    for x, y, u, v, side, *_ in options:
        assert side == s
        assert weights[y:y+s, x:x+s].mean() == pytest.approx(selected[7])
        scores = [weights[j:j+s, i:i+s].mean() for i, j in cells if max(abs(i-x), abs(j-y)) >= s]
        assert weights[v:v+s, u:u+s].mean() == pytest.approx(max(scores))


def test_bad_grid_packet_rejected():
    w, h = 10, 7
    side, cells = _grid(h, w, 10)
    counts = np.zeros((len(cells), 2), np.int32)
    for header in ([1,0,0,0], [0,71,1,0], [0,70,1,1]):
        with pytest.raises(ValueError):
            bs.tie_options(w,h,10,counts,header,"a"*64)
    counts[:,1] = side**2 + 1
    with pytest.raises(ValueError):
        bs.tie_options(w,h,10,counts,[0,70,1,0],"a"*64)


def test_intersection_is_order_independent_and_rejects_overlap():
    names = ["x1","y1","x2","y2","side"]
    a = pd.DataFrame([[0,0,4,0,2]]*3, columns=names)
    b = pd.DataFrame([[4,0,0,0,2],[1,0,4,0,2],[0,2,4,2,2]], columns=names)
    np.testing.assert_allclose(bs.overlap(a,b), [1.,.75,0.])
    b.loc[0,"x1"] = 1
    with pytest.raises(ValueError):
        bs.overlap(a,b)


def test_group_hierarchy_and_weak_class_contribution():
    rows = []
    for db, categories in (("a2",["vial","b","c","d"]),("real",["e","f","g"])):
        for cat in categories:
            vial = cat == "vial"
            for group in range(1 if vial else 8):
                for light in range(7 if vial else 1):
                    row = dict(db=db, category=cat, group=f"{db}/{cat}/{group}", stratum="tiny",
                               kind="tiny", tied=vial, drop=vial, overlap=.25)
                    for field in ("coverage","continuous","weighted","miss","first","gated","opened"):
                        row[field+"_4"] = int(vial)
                        row[field+"_16"] = 0
                    rows.append(row)
    x = pd.DataFrame(rows)
    out = bs.summarize(x)
    assert out["paired_groups"] == 49 and out["group_decreased"] == 1
    assert out["coverage_delta"] == -.125
    assert out["decreased_without_ties"] == 0 and out["decreased_frames"] == 7
    assert np.isnan(out["ci_low"]) and out["status"] == "too-few-change-groups"
    assert bs.summarize(x[x.category != "vial"])["coverage_delta"] == 0


def test_matched_holdout_tracks_uid_instead_of_row_order():
    folds = pd.DataFrame([dict(category="test", arm="M", solver="Std", k=k, rank=i,
                               uid=str(i), mean=1, top=3 if k == 4 else 1)
                          for k in (4,16) for i in range(1,k+1)])
    summary, detail = bs.fold_summary(folds.iloc[::-1])
    assert len(detail) == 4 and summary.iloc[0].top_median_4_over_16 == 3
    folds.loc[0,"uid"] = "wrong"
    with pytest.raises(ValueError):
        bs.fold_summary(folds)


def test_sensitive_frame_count_uses_extremes_without_reweighting_many_ties():
    options = pd.DataFrame([dict(arm="M", area=10, method="K4Cov", uid=uid, ratio=ratio,
                                 half=int(ratio>=.5), chosen=int(i==0), covered=int(100*ratio))
                            for uid, values in (("a",[.5,.25,.9,.95]), ("b",[.1]))
                            for i,ratio in enumerate(values)])
    result = bs.tie_summary(options).iloc[0]
    assert result.sensitive_images == 1 and result.selected_hits == 1 and result.touched == 2
    assert result.min_hits == 0 and result.max_hits == 1 and result.pairs == 5
    assert result.min_ratio == pytest.approx(.175) and result.max_ratio == pytest.approx(.525)


@pytest.mark.parametrize("tamper", ["output","receipt","source"])
def test_receipt_covers_software_and_output_bytes(tmp_path, monkeypatch, tamper):
    monkeypatch.setattr(bs, "ROOT", tmp_path)
    src, dst = tmp_path/"source"/"snapshot", tmp_path/"result"
    src.mkdir(parents=True)
    dst.mkdir()
    (src/"module.py").write_text("pass")
    (dst/"test.csv").write_text("count\n5\n")
    files = {"module.py":sha(src/"module.py")}
    write(src/"fingerprints.json", files)
    write(dst/"receipt.json", dict(files={"test.csv":sha(dst/"test.csv")},
          source=dict(id="snapshot", files=files, source=digest(files))))
    (dst/"receipt.sha256").write_text(sha(dst/"receipt.json"))
    assert bs.verify(dst)["source"]["files"] == files
    path = {"source":src/"module.py","output":dst/"test.csv","receipt":dst/"receipt.json"}[tamper]
    Path(path).write_bytes(b"changed")
    with pytest.raises(ValueError):
        bs.verify(dst)
