"""DINO35b. Measure boundary artifacts, donor-matched transitions and shape sensitivity."""
import numpy as np
import pandas as pd
from common import OUT, parent_file, save
from scorecard import read, parents
from contrast.score import P
from intervention.audit import score, segments



def detail(frame):
    output = []
    for segment, condition in segments(frame):
        for scope, q in frame[condition].groupby("scope"):
            r = dict(segment=segment, scope=scope, n=len(q), donors=q.b.nunique(), others=q.c.nunique(),
                     both_original_above=(q.alarm & ~q.base_open).sum(), marker=q.hit.sum(),
                     hit_half=((q.hit * 2 >= q["size"]) & q.positive).sum(),
                     high_clear=(q.clear & q.high).sum(), low_clear=(q.clear & ~q.high).sum(),
                     low_only=(q.clear & q.clear_x & ~q.clear_y).sum(),
                     high_only=(q.clear & q.clear_y & ~q.clear_x).sum(),
                     neither=(q.clear & ~q.clear_y & ~q.clear_x).sum(),
                     both=(q.clear & q.clear_y & q.clear_x).sum(),
                     clear_but_call=(q.clear & q.call_up).sum())
            for side in ("ab", "ba", "bc", "cb"):
                jump = q[side + "_after"] - q[side + "_before"]
                r[side + "_before"] = q[side + "_before"].mean()
                r[side + "_after"] = q[side + "_after"].mean()
                r[side + "_jump"] = jump.mean()
                r[side + "_median"] = jump.median()
                r[side + "_rms"] = np.sqrt(q[side + "_power"].sum() / max(1, 3 * q.area.sum()))
            output.append(r)
    pd.DataFrame(output).to_csv(OUT / "artifact.csv", index=False)


def compare(frame):
    stats = []
    base = frame[frame.scope == "circle"].set_index("id")
    for seg, keep in segments(base):
        y = base[keep].sort_index()
        if not len(y):
            continue
        for scope in ("axis", "normal", "circle_soft", "axis_soft", "normal_soft", "random", "random_soft", "zero"):
            x = frame[frame.scope == scope].set_index("id").loc[y.index]
            active = x.base_open & y.base_open
            similar = active & x.source_clean & y.source_clean
            row = dict(segment=seg, scope=scope, n=len(y), joint_open=active.sum(), strict_den=similar.sum(),
                       same_b=(x.b == y.b).sum(),
                       mx=(x.hit > y.hit).sum(), my=(x.hit < y.hit).sum(),
                       half_x=((x.hit * 2 >= y["size"]) & y.positive).sum(),
                       half_y=((y.hit * 2 >= y["size"]) & y.positive).sum())
            for col in ("add", "sham", "strict", "clear"):
                take = active if col != "clear" else y.alarm
                row[col + "_x"] = (x[col] & take).sum()
                row[col + "_y"] = (y[col] & take).sum()
                row[col + "_win"] = (x[col] & ~y[col] & take).sum()
                row[col + "_loss"] = (~x[col] & y[col] & take).sum()
            for name in ("fall", "transfer", "drop", "gain"):
                delta = x[name] - y[name]
                row[name] = delta.mean()
                row[name + "_median"] = delta.median()
                row[name + "_pos"] = (delta > 0).sum()
                row[name + "_neg"] = (delta < 0).sum()
            for tag, sub in (("x", x.hit > y.hit), ("y", x.hit < y.hit), ("z", x.hit == y.hit)):
                row[tag + "_n"] = sub.sum()
                row[tag + "_clear_x"] = (x.clear & sub).sum()
                row[tag + "_clear_y"] = (y.clear & sub).sum()
                row[tag + "_transfer"] = (x.transfer - y.transfer)[sub].mean()
                row[tag + "_drop"] = (x.fall - y.fall)[sub].mean()
            stats.append(row)
    pd.DataFrame(stats).to_csv(OUT / "common.csv", index=False)


def main():
    jobs = parents()[:6]
    assert {read(j)["product"] for j in jobs} == set(P)
    df = pd.concat([pd.read_csv(parent_file(j, "exchange.csv"), float_precision="round_trip") for j in jobs],
                   ignore_index=True)
    pairs = [(k, "circle") for k in ("axis", "normal", "circle_soft", "zero", "random", "inside", "context")]
    pairs += [(k + "_soft", "circle_soft") for k in ("axis", "normal", "inside", "context", "random")]
    pairs += [("axis", "normal"), ("random_soft", "random"), ("axis_soft", "axis")]
    result = score(df, pairs)
    v = result[(result.scope == "circle") & result.positive]
    assert len(v) == 221 and v.far.sum() == 69 and v.high.sum() == 60
    old = pd.read_csv(parent_file(parents()[6], "summary.csv"))
    ref = old[(old.segment == "tp") & (old.donor == "dev") & (old.scope == "circle")].iloc[0]
    random = result[(result.scope == "random") & result.positive]
    for k in ("clear", "strict", "sham", "add"):
        assert random[k].sum() == ref[k]
    detail(result)
    compare(result)
    profiles = pd.concat([pd.read_csv(parent_file(j, "subjects.csv")) for j in jobs], ignore_index=True)
    profiles["translated"] = (profiles.by != 0) | (profiles.bx != 0)
    profiles["offset"] = np.hypot(profiles.by, profiles.bx)
    cols = ["translated", "offset", "ring_b", "ring_c", "zero_b", "zero_c", "random_b", "random_c"]
    pos = profiles[profiles.positive]
    by = pos.groupby("product")[cols].mean()
    by.loc["all"] = pos[cols].mean()
    by.to_csv(OUT / "matching.csv")
    save("summary.json", dict(jobs=jobs, rows=len(result), cases=df.id.nunique(), count=len(profiles),
        translated=int(pos.translated.sum()), m=sum(read(j)["calls"] for j in jobs),
        originals=sum(read(j)["checked"] for j in jobs)))


if __name__ == "__main__":
    main()
