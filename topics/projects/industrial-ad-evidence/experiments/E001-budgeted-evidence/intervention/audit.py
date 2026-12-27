"""Pairwise outcomes on frozen alarms. The exchange table contains all original endpoints."""
import sys
import numpy as np
import pandas as pd
from common import OUT, parent_file, save
from scorecard import parents, read
from contrast.score import P

METRICS = ("clear", "add", "sham", "strict", "rescue", "plus", "minus", "call_up", "call_down",
           "clear_x", "clear_y", "over", "rise", "decline", "source_clean", "unilateral",
           "deactivated", "resistant", "joint", "new_both", "ab_replaced_x", "ab_replaced_y")
CONT = ("fall", "gain", "transfer", "drop", "differential", "effect_x", "effect_y", "direct_x", "direct_y",
        "ab_power", "bc_power", "ab_changed", "bc_changed")


def combine(x, y):
    return np.clip((x + y) / 2, x - 1.5, x + 1.5)


def events(df):
    a, b = df.alarm, df.b_score > df.cut
    ab = df.ab_score > df.cut
    ba = df.ba_score > df.cut
    bc = df.bc_score > df.cut
    call = (df.ab_x - 1.5 <= df.cut) & (df.ab_x + 1.5 > df.cut)
    df["base_open"] = ~b
    df["clear"] = a & ~ab
    df["rescue"] = ~a & ab
    df["add"] = ~b & ba
    df["sham"] = ~b & bc
    df["strict"] = a & ~ab & ~b & ba & ~bc
    df["plus"] = ~b & ba & ~bc
    df["minus"] = ~b & ~ba & bc
    df["source_clean"] = ~b & ~bc
    df["deactivated"] = ~b & ~bc & ~ab & ~ba
    df["unilateral"] = ~b & ~bc & ab & ba
    df["resistant"] = ~b & ~bc & ab & ~ba
    df["joint"] = ~b & ~ab & ba
    df["new_both"] = ~b & ba & bc
    df["call_up"] = ~df.high & call
    df["call_down"] = df.high & ~call
    df["fall"] = df.a_score - df.ab_score
    df["gain"] = df.ba_score - df.b_score
    df["transfer"] = df.ba_score - df.bc_score
    df["drop"] = df.fall - (df.c_score - df.cb_score)
    df["differential"] = (df["drop"] + df.transfer) / 2
    df["effect_x"] = df.a_x - df.ab_x
    df["effect_y"] = df.a_y - df.ab_y
    df["rise"] = df.fall < 0
    df["decline"] = df.fall > 0
    df["over"] = df.hit > 0
    for k, u, v in (("x", df.ab_x, df.a_y), ("y", df.a_x, df.ab_y)):
        direct = combine(u, v)
        df["clear_" + k] = a & (direct <= df.cut)
        df["direct_" + k] = df.a_score - direct
        change = np.ones(len(df), dtype=bool)
        for i in (1, 2):
            for j in (1, 2):
                change &= df[f"a_{k}{i}"] != df[f"ab_{k}{j}"]
        df["ab_replaced_" + k] = change
    assert np.all(df.alarm == (df.a_score > df.cut))
    assert np.all(df.high == ((df.a_x - 1.5 <= df.cut) & (df.a_x + 1.5 > df.cut)))
    assert not df.duplicated(["id", "donor", "scope"]).any()
    assert np.all(df.loc[df.alarm, "source_clean"] == df.loc[
        df.alarm, ["strict", "deactivated", "unilateral", "resistant"]].sum(axis=1))
    return df


def segments(z):
    v = z.positive & z.alarm
    yield "tp", v
    yield "fn", z.positive & ~z.alarm
    yield "fp", ~z.positive & z.alarm
    yield "tiny", v & z.tiny
    yield "high", v & z.high
    yield "low", v & ~z.high
    yield "tiny_high", v & z.tiny & z.high
    yield "tiny_low", v & z.tiny & ~z.high
    yield "close", v & (z.gap >= 0) & (z.gap <= 300)
    yield "far", v & z.far
    yield "near", v & ~z.far
    yield "half", v & (z.inside * 2 >= z["size"])
    yield "less", v & (z.inside * 2 < z["size"]) & (z.inside > 0)
    yield "zero", v & (z.inside == 0)
    for p in P:
        yield p, v & (z["product"] == p)


def summarize(z):
    return dict(n=len(z), open=z.base_open.sum(), nonempty=(z.area > 0).sum(), area=z.area.sum(),
                hit=z.hit.sum(), **z[list(METRICS)].sum(axis=0).to_dict(),
                **z[list(CONT)].mean(axis=0).to_dict())


def compare(x, y):
    assert x.index.equals(y.index) and x.index.is_unique
    out = dict(n=len(x), open=x.base_open.sum(), area_delta=(x.area - y.area).sum())
    for k in ("clear", "add", "sham", "plus", "strict", "clear_x", "clear_y"):
        out[k + "_up"] = (x[k] & ~y[k]).sum()
        out[k + "_down"] = (~x[k] & y[k]).sum()
    for k in ("fall", "gain", "drop", "transfer", "differential"):
        delta = x[k] - y[k]
        out[k] = delta.mean()
        out[k + "_wins"] = (delta > 0).sum()
        out[k + "_losses"] = (delta < 0).sum()
    return out


def score(df, pairs):
    df = events(df)
    agg, contrasts = [], []
    for donor, w in df.groupby("donor"):
        by_id = {k: z.set_index("id").sort_index() for k, z in w.groupby("scope")}
        for segment, flag in segments(w):
            if not flag.any():
                continue
            v = w[flag]
            for scope, z in v.groupby("scope"):
                agg.append(dict(donor=donor, segment=segment, scope=scope, **summarize(z)))
            ids = set(v.id)
            for a, b in pairs:
                if a not in by_id or b not in by_id:
                    continue
                sub = sorted(ids.intersection(by_id[a].index, by_id[b].index))
                if not sub:
                    continue
                contrasts.append(dict(donor=donor, segment=segment, first=a, second=b,
                                      **compare(by_id[a].loc[sub], by_id[b].loc[sub])))
    pd.DataFrame(agg).to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(contrasts).to_csv(OUT / "paired.csv", index=False)
    return df


def main():
    pilot = "--pilot" in sys.argv
    jobs = parents()[:3 if pilot else 6]
    assert {read(j)["product"] for j in jobs} == set(P[:3] if pilot else P)
    df = pd.concat([pd.read_csv(parent_file(j, "exchange.csv")) for j in jobs], ignore_index=True)
    pairs = [(k, k + "_shift") for k in ("mask", "circle", "inside", "missed", "context", "axis", "normal")]
    pairs += [("axis", "circle"), ("normal", "circle"), ("inside", "missed"),
              ("mask", "circle"), ("inside", "circle"), ("context", "inside")]
    df = score(df, pairs)
    v = df[(df.donor == "dev") & (df.scope == "circle")]
    if pilot:
        save("summary.json", dict(jobs=jobs, rows=len(df), cases=df.id.nunique(), checked=len(v), pilot=True))
        return
    assert len(v) == 237 and v.positive.sum() == 221 and v.high.sum() == 69
    assert (v.tiny & v.positive & v.high).sum() == 52 and v.far[v.positive].sum() == 69
    assert len(df[(df.donor == "dev") & (df.scope == "mask")]) == 275
    assert len(df[(df.donor == "G02") & (df.scope == "mask")]) == 172
    assert len(df[(df.donor == "G02") & (df.scope == "mask") & (df.gap <= 300)]) == 163
    save("summary.json", dict(jobs=jobs, rows=len(df), cases=df.id.nunique(), checked=237,
        m=sum(read(j)["calls"] for j in jobs), originals=sum(read(j)["checked"] for j in jobs)))


if __name__ == "__main__":
    main()
