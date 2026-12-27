"""PU00 and PU02. Grade original reports, optionally also scoring forced openings."""
import sys
from itertools import combinations
from statistics import mean

from common import parent_file, read_jsonl, save, sha
from latecost.service import ARMS, PLAN, lock_plan
from pointqa.boxrules import evaluate
from reportbank.audit import clean
from reportbank.score import score
from scorecard import dump_metrics, metric, parents, read, table
from unprompted.rubric import classify


def main():
    lock_plan()
    ids = parents()
    run, lock, labels = ids[:3]
    h = read(run)
    assert h["plan"] == PLAN and h["native"] and h["recomputed"]
    assert read(lock)["inputs"] == [h["inputs"][1], labels]
    path = parent_file(run, "reports.jsonl")
    assert sha(path.read_bytes()) == h["digest"]
    entries = [r for r in read_jsonl(parent_file(labels, "labels.jsonl")) if r["order"] == 0]
    ref = {r["ticket"]:r for r in entries}
    data = read_jsonl(path)
    assert len(entries) == len(ref) == len(data) == len({g["ticket"] for g in data}) == 24
    forced = sys.argv[1:] == ["opening"]
    names = list(ARMS)
    if forced:
        extra = read(ids[3])
        assert extra["plan"] == PLAN and extra["inputs"][0] == run and extra["lock"] == h["lock"]
        tokens = {"array":58, "fence":73594}
        assert extra["forced"] == tokens
        alt = parent_file(ids[3], "opening.jsonl")
        assert sha(alt.read_bytes()) == extra["digest"]
        names += [a+"_"+k for a in ARMS for k in tokens]
        for g, new in zip(data, read_jsonl(alt), strict=True):
            assert g["ticket"] == new["ticket"] and g["image"] == new["image"]
            for a in ARMS:
                ref_item = g["arms"][a]
                for key, value in tokens.items():
                    ans = new["arms"][a+"_"+key]
                    assert ans["tokens"][0] == value
                    if value == ref_item["tokens"][0]:
                        assert ans == ref_item
            g["arms"].update(new["arms"])
    rows = {a:[] for a in names}
    for g, r in zip(data, read_jsonl(parent_file(lock, "locked.jsonl")), strict=True):
        k = ref[r["ticket"]]
        assert r["ticket"] == g["ticket"] and r["sha256"] == g["image"] == k["image"]
        assert tuple(g["arms"]) == tuple(names) and r["category"] == k["category"]
        for a, item in g["arms"].items():
            d = score(dict(item, trigger=None, swaps=[], work=[]), r["truth"])
            hit, _, iou, _, half = evaluate(d["box"] if d["valid"] else None, [r["truth"]])
            assert hit == d["hit"]
            label = d["label"] or ""
            kind = classify(k["category"], "kind", label, broad=True)
            d.update(field=int('"bbox_2d"' in item["raw"]),
                     entire=int(d["valid"] and d["box"] == (0., 0., 1., 1.)), first=item["tokens"][0], iou=iou, half=half, name=int(kind == k["defect"]),
                     plain=int(d["valid"] and clean(label) and 3 <= len(label.split()) <= 8))
            rows[a].append(d)
    stats = []
    for a, s in rows.items():
        source = a.split("_")[0]
        lengths = [x["tokens"] for x in s]
        stats.append(dict(arm=a, n=len(s), **{key:sum(x[key] for x in s) for key in
            ("valid","hit","repair","loose","eos","tokens","half","plain","name","field","entire")},
            name_hit=sum(x["name"]*x["hit"] for x in s), iou=mean(x["iou"] for x in s),
            phrases=len({x["label"] for x in s if x["label"]}),
            array_first=sum(x["first"] == 58 for x in s),
            array_hit=sum(x["first"] == 58 and x["hit"] for x in s),
            first_ids=" ".join(map(str, sorted({x["first"] for x in s}))),
            tok_mean=mean(lengths), tok_min=min(lengths), tok_max=max(lengths),
            row_ratio=((175 if source!="late" else 0)*24+sum(lengths)-24)*ARMS[source]/((174*24+sum(lengths))*196)))
    pairs = []
    for a, b in combinations(names, 2):
        if forced and a.split("_")[0] != b.split("_")[0] and a.split("_")[-1] != b.split("_")[-1]:
            continue
        ss = list(zip(rows[a], rows[b], strict=True))
        both = [(x, y) for x, y in ss if x["valid"] and y["valid"]]
        pairs.append(dict(source=a, target=b, n=len(ss),
            added_valid=sum(x["valid"] < y["valid"] for x,y in ss),
            lost_valid=sum(x["valid"] > y["valid"] for x,y in ss),
            same_label=sum(x["label"] is not None and x["label"] == y["label"] for x,y in ss),
            gain=sum(x["hit"] < y["hit"] for x,y in ss), loss=sum(x["hit"] > y["hit"] for x,y in ss),
            loose_gain=sum(x["loose"] < y["loose"] for x,y in ss), loose_loss=sum(x["loose"] > y["loose"] for x,y in ss),
            valid_both=len(both), valid_gain=sum(x["hit"] < y["hit"] for x,y in both),
            valid_loss=sum(x["hit"] > y["hit"] for x,y in both),
            valid_source_tok=sum(x["tokens"] for x,y in both),
            valid_target_tok=sum(y["tokens"] for x,y in both),
            same_length=sum(x["tokens"] == y["tokens"] for x,y in ss)))
    table("quality.csv", stats)
    table("swaps.csv", pairs)
    save("summary.json", dict(inputs=ids, plan=PLAN, quality=stats, swaps=pairs))
    dump_metrics([metric("PU02-opening" if forced else "PU00-location","development24",r["arm"],"strict_center_hit",
                         r["hit"],"images","quality.csv") for r in stats])


if __name__ == "__main__":
    main()
