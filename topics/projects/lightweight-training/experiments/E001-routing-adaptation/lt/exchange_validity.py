"""V7b. Post-hoc audit of first-symbol validity and candidate scores, no model calls."""
import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import sys

from . import decay_exchange as v7
from . import tune_path_eval as v4
from .locks import ROOT, digest
from .records import labels, new, read
from .score_compare import tie_sensitivity
from .score_io import FIELDS, load_predictions, check

SOURCE = ROOT/"scores/v7-20261228T093707Z-158a2923-0966-4576-acea-24814a631749/summary.json"
LOCK = "0592eb984b52cc7a38ad236d3e9ca3a54d5cb5fe54bad4fe5b46dabc23dd9f87"
BASE = ("visible","normal","invisible")
COLS = ("valid","vis_valid","type_valid","loc_valid","vis_alarm","menu_alarm",
        "actual","menu","strict_attrs")


def measure(row, arm, tokens):
    """Use all three fields. Invalid is never counted as no defect."""
    actual, menu, valid, specific = [], [], [], []
    for f in FIELDS[:3]:
        q = row["questions"][f]
        p = arm[q["question_id"]]
        logits = p["logits"]
        letter = p["pred"]
        forced = q["letters"][max(range(len(logits)), key=logits.__getitem__)]
        valid.append(letter in q["letters"])
        if valid[-1]:
            check(logits[q["letters"].index(letter)] == max(logits), "nonmaximal answer")
        else:
            tokens[f, p["first_id"], letter] += 1
        if f == "vis":
            alarm = q["option_ids"].get(letter) == "Yes"
            menu_alarm = q["option_ids"][forced] == "Yes"
        elif row["visibility"] == "visible":
            specific.append(tie_sensitivity(q, [logits])["strict_top1"][0])
        actual.append(letter == q["answer"])
        menu.append(forced == q["answer"])
    values = [all(valid), *valid, alarm, menu_alarm, all(actual), all(menu),
              all(specific) if specific else None]
    return dict(zip(COLS, values, strict=True))


def summarize(base, other, indices):
    out = dict(n=len(indices))
    for col in COLS:
        counts = Counter((bool(base[i][col]), bool(other[i][col]))
                         for i in indices if base[i][col] is not None)
        check(sum(counts.values()) in (0, len(indices)), "undefined metric")
        out[col] = counts[True,True]+counts[False,True] if counts else ""
        if col in ("actual","menu","strict_attrs","vis_alarm","menu_alarm","valid"):
            out[col+"_gain"] = counts[False,True] if counts else ""
            out[col+"_loss"] = counts[True,False] if counts else ""
    return out


def panel(rows, arms, anchor, tables, **meta):
    values = {}
    for arm, predictions in arms.items():
        tokens = Counter()
        values[arm] = [measure(row, predictions, tokens) for row in rows]
        for (field, tid, token), n in sorted(tokens.items()):
            tables["invalid"].append(dict(**meta, arm=arm, field=field, first_id=tid,
                                          token=repr(token), n=n))
    baseline = values[anchor]
    for state in BASE:
        ids = [i for i, r in enumerate(rows) if r["visibility"] == state]
        for stratum, indices in (("all",ids),("valid",[i for i in ids if baseline[i]["valid"]]),
                                 ("invalid",[i for i in ids if not baseline[i]["valid"]])):
            if not indices or (stratum == "valid" and len(ids) == len(indices)):
                continue
            for arm, other in values.items():
                tables[meta["section"]].append(dict(**meta, arm=arm, base=anchor, state=state,
                    baseline_three=stratum, **summarize(baseline, other, indices)))


def audit(out):
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and __debug__, "CPU only")
    check(out.resolve() == out and out.parent == ROOT/"scores" and out.name.startswith("v7b-"),
          "dedicated output")
    check(digest(SOURCE) == LOCK and digest(Path(v7.__file__)) == read(SOURCE)["code"],
          "changed V7 receipt")
    results = read(SOURCE)["results"]
    check(v7.audit(True) == results, "V7 receipt mismatch")
    tables = dict(exchange=[], history=[], invalid=[])
    panels, history = {}, {}
    for dev in v4.DEV:
        _, rows, qs, _ = v4.ta.datasets(ROOT, dev)
        panels[dev], history[dev] = (rows,qs), {}
    check(len({r["group_id"] for rows, _ in panels.values() for r in rows}) == 384, "overlap")
    routes = {k:v for k,v in v4.design().items() if any(t[0]=="V3-mixed" for t in v)}
    states = v4.train_states()
    records = [v4.load_eval(d,name,keys,states,panels,history)
               for (name, keys),d in zip(routes.items(),labels(*routes),strict=True)]
    check(len(records) == 8, "V3-mixed history")
    for dev, (rows, qs) in panels.items():
        for feature in v4.FEATURES:
            trajectory = {str(s):history[dev]["V3-mixed",feature,s] for s in (48,96,144,192)}
            panel(rows, trajectory, "144", tables, section="history", dev=dev, feature=feature,
                  other="KK")
            for pair in v7.PAIRS:
                records_v7 = results[feature+"_"+pair]["runs"]
                arms = {}
                for source in records_v7.values():
                    run = source["run"]
                    path = ROOT/"runs"/run/("panel-"+dev+".jsonl")
                    data = load_predictions([path],qs,[])
                    key = source["adapter"],"quad"
                    check(set(data) == {key} and list(data[key]) == list(qs), "V7 arm/QID")
                    for i,(qid, (_,_,q)) in enumerate(qs.items()):
                        p = data[key][qid]
                        v4.expect(p, run_id=run, kq=64, kr=[16], kextra=0,
                                  option_order=[q["option_ids"][k] for k in q["letters"]],
                                  layout_id=i//4+192*v4.DEV.index(dev))
                    cell = source["weights"]["cell"]
                    check(cell not in arms, "duplicate cell")
                    arms[cell] = data[key]
                check(set(arms)=={"EE","LE","EL","LL"}, "V7 cells")
                check(all(arms["EE"][q][k]==trajectory["192"][q][k]
                          for q in qs for k in ("pred","first_id","logits")), "KK reproduction")
                panel(rows, arms, "EE", tables, section="exchange", dev=dev, feature=feature,
                      other=pair)
    out.mkdir()
    hashes = {}
    for name, data in tables.items():
        path = out/(name+".csv")
        with path.open("x") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)
        hashes[path.name] = digest(path)
    new(out/"summary.json",dict(command=sys.argv, code=digest(Path(__file__)), v7=LOCK,
        v4=digest(Path(v4.__file__)), history=records, outputs=hashes,
        manifest={d:v4.ta.LOCKS[d] for d in v4.DEV}))
    print(out, digest(out/"summary.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    audit(p.parse_args().out)
