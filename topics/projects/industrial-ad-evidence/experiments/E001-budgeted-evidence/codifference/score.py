"""PR01. Audit token paths and measure both changed and unchanged answers."""
from collections import defaultdict
from pathlib import Path
import runpy

import numpy as np
from transformers import AutoTokenizer

from codifference.design import ARMS, CONTEXTS
from codifference.edges import contrasts, locations, visual_edges
from common import expired, parent_file, read_jsonl, save
from contrast.assets import directory
from scorecard import parents, read, table, dump_metrics, metric
from specqa.design import QUESTIONS, targets
from specqa.score import evaluate


def verify_choice(row):
    choices = row["picks"]
    scores = np.asarray(row["score"])
    assert scores.shape == (49, 4) and np.isfinite(scores).all()
    assert tuple(choices) == ARMS[2:] and choices["C"] == [[0]*49]*2
    assert choices["P"] == [scores.argmax(1).tolist()]*2
    assert choices["X"] == [np.roll(scores.argmax(1), 14).tolist()]*2
    assert choices["A"][0] == choices["A"][1]
    assert all(len(v) == 2 and all(len(x) == 49 and set(x) <= set(range(4)) for x in v)
               for v in choices.values())


def aggregate(pairs, edges, positions):
    summaries = []
    for c in CONTEXTS:
        for arm in ARMS:
            def get(rows):
                return [r for r in rows if r["context"] == c and r["arm"] == arm]
            pp, ee, ll = map(get, (pairs, edges, positions))
            assert (len(pp), len(ee), len(ll)) == (24, 48, 12)
            rec = dict(context=c, arm=arm, n=24)
            for key in ("all4", "direct", "invert", "copy4", "external", "pass4", "readable_miss", "correct",
                        "legal", "score4", "false_same", "miss_diff"):
                rec[key] = sum(p[key] for p in pp)
            for j in range(3):
                rec[f"all4_d{j}"] = sum(p["all4"] for p in pp if p["changed"] == j)
            for rev, suffix in enumerate(("", "_rev")):
                one = [e for e in ee if e["reverse"] == rev]
                assert len(one) == 24
                for key in ("right", "wrong", "false_flip", "isolated", "four", "up"):
                    rec[key+suffix] = sum(e[key] for e in one)
                for key in ("dd", "located"):
                    rec[key+suffix] = sum(e[key] for e in ll if e["reverse"] == rev)
                for key in ("shift", "spill"):
                    rec[key+suffix] = round(sum(e[key] for e in one)/24, 4)
                if not rev:
                    for key in ("eight", "copy8", "external8", "copy_active", "ref_changes",
                                "ref_target", "ref_other", "ref_copy_change"):
                        rec[key] = sum(e[key] for e in one)
            summaries.append(rec)
    return summaries


def changes(pairs, edges):
    for c in CONTEXTS:
        for key in ("all4", "copy4", "external", "isolated", "false_flip", "four", "eight"):
            source = pairs if key in ("all4", "copy4", "external") else edges
            rows = [x for x in source if x["context"] == c and not x.get("reverse")]
            def values(arm):
                return {(x["product"], x["j"], x.get("k")):x[key] for x in rows if x["arm"] == arm}
            new = values("P")
            for arm in ARMS[:-1]:
                old = values(arm)
                assert len(new) == len(old) == 24 and list(new) == list(old)
                delta = [new[k]-old[k] for k in old]
                per = np.array(delta).reshape(6, 4).sum(1).tolist()
                yield dict(context=c, metric=key, before=arm, after="P", n=24,
                           gain=delta.count(1), loss=delta.count(-1), net=sum(delta),
                           pos=sum(x > 0 for x in per), neg=sum(x < 0 for x in per),
                           min_loo=sum(delta)-max(per), max_loo=sum(delta)-min(per))


def main():
    tests = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_codifference.py"))
    for name, fn in tests.items():
        if name.startswith("test_"):
            fn()
    run = parents()[0]
    h = read(run)
    assert tuple(h["arms"]) == ARMS and tuple(h["prompts"]) == QUESTIONS
    assert h["n"] == h["encodes"] == 72 and h["calls"] == 433
    assert all(x["err"] < .2 for x in h["checks"]) and len(h["checks"]) == 14
    tokenizer = AutoTokenizer.from_pretrained(directory(h["model"]), local_files_only=True)
    panel = read_jsonl(parent_file(h["inputs"][0], "panel.jsonl"))
    anchor = {(x["id"], *x["case"]):x for x in read_jsonl(parent_file(h["inputs"][2], "qa.jsonl"))}
    raw = read_jsonl(parent_file(run, "qa.jsonl"))
    assert len(raw) == 72 and len(set(x["sha"] for x in raw)) == 72
    pairs, edges, locations_all, checks, replay = [], [], [], [], []
    distances = []
    n = cap = 0
    for d in panel:
        grouped = defaultdict(dict)
        stable = {}
        for card in d["cards"]:
            expired()
            x = raw[n]
            n += 1
            assert all(x[k] == card[k] for k in card)
            assert all(d[k] == x[k] for k in ("ref", "product", "i"))
            assert tuple(x["arms"]) == tuple(x["hashes"]) == ARMS
            verify_choice(x)
            i, j, c = x["i"], x["j"], x["context"]
            truth = targets(i, j, d["template"])
            for arm, answers in x["arms"].items():
                meta = dict(product=x["product"], i=i, arm=arm, context=c)
                assert len(answers) == 8
                for y in answers:
                    assert tokenizer.decode(y["tokens"], skip_special_tokens=True) == y["raw"]
                    assert (y["tokens"][-1] in (151643, 151645)) == (y["stop"] == "eos")
                    assert len(y["tokens"]) <= h["cap"] and len(y["scores"]) == len(h["tokens"])
                    cap += y["stop"] == "cap"
                if arm in ("F", "M", "C", "I"):
                    assert x["hashes"][arm][0] == stable.setdefault(arm, x["hashes"][arm][0])
                if c == "same" and arm in ("F", "M"):
                    old = anchor[x["ref"], i, j]
                    assert x["hashes"][arm] == [img["hashes"][arm]["content"] for img in old["images"]]
                    for q, (y, z) in enumerate(zip(answers, old["arms"][arm*2], strict=True)):
                        replay.append(dict(**meta, j=j, q=q, tokens=int(y["tokens"] == z["tokens"]),
                                           err=max(abs(a-b) for a,b in zip(y["scores"], z["scores"], strict=True))))
                if c == "same" and i == j:
                    assert x["hashes"][arm][0] == x["hashes"][arm][1]
                rec = dict(**meta, j=j, changed=(i ^ j).bit_count(), gold_codes=truth[4:])
                result = evaluate(rec, answers, truth, h["tokens"])
                p, qq, _ = result
                p.update(correct=sum(z["correct"] for z in qq), legal=sum(z["legal"] for z in qq),
                         false_same=sum(z["output"] == "Yes" and z["gold"] == "No" for z in qq[::2]),
                         miss_diff=sum(z["output"] == "No" and z["gold"] == "Yes" for z in qq[::2]))
                pairs.append(p)
                checks.extend(qq)
                mask = x["picks"][arm][0] if arm in x["picks"] else [-1]*49
                grouped[c, arm][j] = result, mask
        distances.extend(visual_edges(raw[n-12:n], d["plates"]))
        for (c, arm), cases in grouped.items():
            meta = dict(product=d["product"], i=d["i"], arm=arm, context=c)
            edges.extend(contrasts(cases, meta, d["plates"]))
            locations_all.extend(locations(cases, meta))
    assert n == 72 and len(replay) == 384
    summary = aggregate(pairs, edges, locations_all)
    assert len(distances) == 288
    for x in summary:
        selected = [r for r in distances if (x["arm"], x["context"]) == (r["arm"], r["context"])]
        if selected:
            for key in ("grows", "specific"):
                x[key] = sum(r[key] for r in selected)
    for name, data in (("distances", distances), ("pairs", pairs), ("checks", checks), ("edges", edges), ("location", locations_all),
                       ("replay", replay), ("groups", summary), ("effects", list(changes(pairs, edges)))):
        table(name+".csv", data)
    dump_metrics([metric("codifference_"+x["context"], "trainfit", x["arm"], k, x[k],
                         "pairs" if k in ("copy4", "all4") else "edges", "groups.csv")
                  for x in summary for k in ("copy4", "all4", "four", "eight", "false_flip")])
    save("summary.json", dict(inputs=parents(), n=n, arms=ARMS, contexts=CONTEXTS, tests=True, cap=cap,
          tokens=sum(v["check_tokens"]+v["digit_tokens"] for v in pairs), answers=8*len(pairs),
          replay={a:dict(match=sum(z["tokens"] for z in replay if z["arm"] == a),
                         err=max(z["err"] for z in replay if z["arm"] == a)) for a in ("F", "M")}))


if __name__ == "__main__":
    main()
