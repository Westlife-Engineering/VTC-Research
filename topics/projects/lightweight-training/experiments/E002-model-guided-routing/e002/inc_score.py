"""Post-hoc CPU audit of native shards, paired scores and proper out-of-category thresholds."""
from __future__ import annotations
from collections import defaultdict, Counter
import argparse
import csv
import hashlib
import json
from pathlib import Path
import math
from statistics import median
import numpy as np

from .config import YES, NO, digest, run_dir
from .cohort import read_lines
from .inc_parent import baseline_rows, emit, auc
from .questions import reordered
from .runlog import write_json
from .scoring import NONE, binary_reading, outcome, READINGS

FIELDS = ("pair_id", "view_id", "role", "product", "kind", "camera", "truth_letter", "truth_semantic", "area_bin")
NAMES = {"q16-global": "q16.pool", "qwen": "full.full", "full-576": "full.pool", "div": "div.pool",
         "q8": "q8.pool", "q24": "q24.pool", "q32": "q32.pool", "q-merger": "qmerger.pool",
         "full+q16-global": "q16.full", "full+div": "div.full"}


def load(path):
    return json.loads(Path(path).read_text())


def divide(a, b):
    return float(a/b) if b else None


def cutoff(normal, alpha):
    """At most floor(alpha*n) false positives with strict >. Never break a tie by sample ID."""
    n = len(normal)
    assert 0 < n and 0 <= alpha < 1
    k = int(math.floor(n*alpha+1e-10))
    return float(-np.partition(-np.asarray(normal), k)[k])


def folds(pos, neg, cats, alpha):
    t = {cat: cutoff(neg[cats != cat], alpha) for cat in sorted(set(cats))}
    thresholds = np.array([t[x] for x in cats])
    return pos > thresholds, neg > thresholds, t


def binary_stats(pos, neg, cats):
    D, C = pos-neg, .5*(pos+neg)
    groups = sorted(set(cats))
    x = dict(n=len(pos), mean_D=float(D.mean()), median_D=float(np.median(D)),
             mean_C=float(C.mean()), median_C=float(np.median(C)),
             pair_wins=int((D > 0).sum()), pair_ties=int((D == 0).sum()), auc=auc(pos, neg),
             within_auc=float(np.mean([auc(pos[cats == g], neg[cats == g]) for g in groups])))
    decision = {}
    for target in (10, 5):
        a = target / 100
        t = cutoff(neg, a)
        x[f"pool_hit{target}"] = int((pos > t).sum())
        x[f"pool_fp{target}"] = int((neg > t).sum())
        if len(groups) > 1:
            ph, nf, thresholds = folds(pos, neg, cats, a)
            x[f"hit{target}"], x[f"fp{target}"] = int(ph.sum()), int(nf.sum())
            decision[target] = (ph, nf, thresholds)
    return x, decision


def join(row, q):
    q = reordered(q) if row["variant"] == "shift" else q
    assert all(row[k] == q[k] for k in FIELDS)
    assert row["status"] == "passed" and row["body_sha256"] == hashlib.sha256(q["body"].encode()).hexdigest()
    a, s = row["answer"], row["scores"]
    assert a["decode_ok"] and a["first_token"] == a["ids"][0] and len(a["ids"]) == a["steps"] <= q["max_new_tokens"]
    assert set(s) == ({"Yes", "No"} if q["kind"] == "binary" else set(q["options"]))
    assert all(math.isfinite(v) for v in s.values())
    outcome1 = outcome(q, a, "first-token")
    z = dict(correct=outcome1["correct"], invalid=not outcome1["valid"], state=outcome1["state"], pred=outcome1["parsed"],
             library=a["library_token"], tie=a["bf16_tie"], first=a["first_token"],
             letter=q["truth_letter"], scores=s, changed_tie=a["library_token"] != a["first_token"],
             menu=q["menu"], steps=a["steps"], role=q["role"], kind=q["kind"], view=q["view_id"],
             product=q["product"], pair=q["pair_id"], rid=row["question_id"])
    if q["kind"] == "binary":
        z.update(m=s["Yes"]-s["No"], **{rule: binary_reading(a, rule) for rule in READINGS})
        assert abs(z["m"]-row["margin"]) < 1e-6
    else:
        none, = [k for k, v in q["menu"].items() if v == NONE]
        z.update(gate=max(v for k, v in s.items() if k != none)-s[none], none=none)
    return z


def verify_rows(root, source, waves, questions, pairs, parent=False, include_order=False):
    preds, geo = defaultdict(dict), defaultdict(dict)
    attest, cache_files, keyed = {}, {}, {}
    if parent:
        for a, row in baseline_rows(source):
            arm = NAMES.get(a, a)
            qid = row["question_id"]
            q = questions[qid]
            assert qid not in preds[arm]
            preds[arm][qid] = join(row, q)
            if row["kind"] == "binary":
                geo[arm][q["view_id"]] = row["selection"].get("query_cells", list(range(576)))
    resumed = {Path(j["cmd"][j["cmd"].index("--previous")+1])
               for wave in waves for j in load(root/f"config/{wave}.queue.json")["jobs"]
               if j["cmd"][0] == "e002.inc_weight_retry"}
    completed_retry = {Path(j["cmd"][j["cmd"].index("--previous")+1])
                       for wave in waves for j in load(root/f"config/{wave}.queue.json")["jobs"]
                       if j["cmd"][0]=="e002.inc_weight_retry" and load(Path(j["run"])/"logs/latest.json")["passed"]}
    assert resumed == completed_retry
    for stage_name in waves:
        queue = load(root/f"config/{stage_name}.queue.json")
        assert queue["run"] == str(root) and queue["stage"] == stage_name
        snap = root/f"provenance/{stage_name}/source.json"
        assert digest(snap) == queue["source_hash"]
        source_files = load(snap)["files"]
        for job in queue["jobs"]:
            command = job["cmd"]
            is_order = command[0] == "e002.inc_order"
            extensions = {"e002.inc_context":"e002/inc_context.py", "e002.inc_search":"e002/inc_search.py",
                          "e002.inc_mid":"e002/inc_mid.py", "e002.inc_kv":"e002/inc_kv.py",
                          "e002.inc_global":"e002/inc_global.py", "e002.inc_blind":"e002/inc_blind.py",
                          "e002.inc_shrink":"e002/inc_shrink.py"}
            is_extension = command[0] in extensions
            is_weight = command[0] in ("e002.inc_weight", "e002.inc_weight_retry")
            if command[0] != "e002.inc_native" and not is_weight and not is_extension and not (is_order and include_order):
                continue
            if Path(command[command.index("--source")+1]).resolve() != source:
                continue
            shard = Path(job["run"])
            assert shard.resolve().is_relative_to(root/"work"/stage_name)
            if shard in resumed:
                assert command[0]=="e002.inc_weight" and not load(shard/"logs/latest.json")["passed"]
                continue
            if command[0]=="e002.inc_weight_retry":
                previous = Path(command[command.index("--previous")+1])
                if not load(shard/"logs/latest.json")["passed"]:
                    assert previous in completed_retry
                    continue
                prefix = previous/"answers/native.jsonl"
                proof = load(shard/"provenance/precision.json")
                assert previous.is_relative_to(root/"work") and str(previous)==proof["previous"]
                assert digest(prefix)==proof["sha256"] and sum(1 for _ in prefix.open())==proof["rows"]
                assert digest(previous/"provenance/native.json")==digest(shard/"provenance/native.json")
                with (shard/"answers/native.jsonl").open("rb") as stream:
                    assert prefix.read_bytes()==stream.read(prefix.stat().st_size)
                for failed in proof["checks"]:
                    z = failed.get("centered",failed)
                    assert z["ideal_check"]<1e-10 and z["observed"]<2e-5
                    if z!=failed:
                        assert "--stabilize" in command and failed["observed"]>=2e-5 and z["residual"]<2e-5
            assert load(shard/"logs/latest.json")["passed"] and digest(shard/"pairs.json") == job["pairs_sha256"]
            attempt = load(shard/"logs/latest.json")
            assert attempt["argv"][-len(command):] == command
            assert attempt["name"] == job["name"] and attempt["stage"] == stage_name
            assert Path(attempt["log"]).resolve().parent == shard/"logs" and Path(attempt["log"]).exists()
            pids = set(load(shard/"pairs.json"))
            assert pids <= pairs.keys() and len(pids) == job["n"]
            if is_order:
                selector = command[command.index("--selector")+1]
                arms = [selector + ".pool." + x for x in ("raster", "top-first", "top-last", "random-first", "random-last")]
                kinds = command[command.index("--kinds")+1:] if "--kinds" in command else ["binary"]
                var = "base"
                filename = shard/"answers/order.jsonl"
            else:
                meta_file = shard/"provenance/native.json"
                meta, sig = load(meta_file), digest(meta_file)
                assert meta["manifest"] == job["data_sha256"] == digest(source/"data/MANIFEST.sha256")
                assert meta["module"] == source_files["e002/inc_native.py"] and meta["routes"] == source_files[extensions.get(command[0],"e002/inc_routes.py")]
                assert meta["pairs_sha"] == job["pairs_sha256"] and meta["source"] == str(source)
                assert ("--shift" in command) == meta["shift"]
                assert meta["support"] == (command[command.index("--support")+1] if "--support" in command else "R1")
                if is_weight:
                    from .inc_weight import check as weight_check
                    assert meta["weight"] == source_files["e002/inc_weight.py"]
                    assert meta["kinds"] == ["binary"]
                if "--witness" in command or is_weight:
                    assert load(shard/"acceptance/replay.json")["passed"]
                arms, kinds = meta["arms"], meta["kinds"]
                idx = command.index("--arms")+1
                limit = next((j for j in range(idx,len(command)) if command[j].startswith("--")),len(command))
                assert command[idx:limit] == arms and len(set(arms))==len(arms)
                if not is_weight:
                    if "--kinds" in command:
                        idx = command.index("--kinds")+1
                        limit = next((j for j in range(idx,len(command)) if command[j].startswith("--")),len(command))
                        assert command[idx:limit] == kinds
                    else:
                        assert kinds == ["binary","type","location"]
                var = "shift" if meta["shift"] else "base" if meta["support"] == "R1" else "r2"
                filename = shard/"answers/native.jsonl"
            expected = {(a, var, qid) for a in arms for qid, q in questions.items() if q["pair_id"] in pids and q["kind"] in kinds}
            ordered = {pid: i for i, pid in enumerate(load(shard/"pairs.json"))}
            prev = -1
            count = 0
            for line in filename.open():
                row = json.loads(line)
                a, v, qid = row["arm"], row["variant"], row["question_id"]
                assert tuple(row["key"]) == (a, v, qid)
                assert ordered[row["pair_id"]] >= prev
                prev = ordered[row["pair_id"]]
                expected.remove((a, v, qid))
                q = questions[qid]
                arm = a + ("" if v == "base" else "." + v)
                assert qid not in preds[arm], (arm, qid)
                preds[arm][qid] = join(row, q)
                count += 1
                raw, sel = row["input"], row["selection"]
                if not is_order:
                    assert sig == row["fingerprint"]
                    if command[0]=="e002.inc_kv":
                        from .inc_kv import check as kv_check
                        kv_check(row)
                    if command[0]=="e002.inc_global":
                        from .inc_reverse import path_for
                        full=path_for(source,q["view_id"],meta["support"])
                        if full not in cache_files:
                            cache_files[full]=digest(full)
                        assert cache_files[full]==sel["file_sha"] and len(sel["full_search_sha"])==64
                    if is_weight:
                        weight_check(row)
                    assert row["support"] == sel["support"] == meta["support"]
                    assert pairs[q["pair_id"]]["support"][row["support"]] == sel["support_view_id"]
                    path = Path(sel["source"])
                    if path not in cache_files:
                        cache_files[path] = digest(path)
                    assert cache_files[path] == sel["source_hash"]
                    assert raw["rows_ref"] == len(sel["ref_anchors"]) and raw["rows_query"] == len(sel["query_cells"])
                    assert raw["length"] == raw["rows_ref"]+raw["rows_query"]+raw["text_tokens"]
                    assert all(cells == sorted(set(cells)) and 0 <= cells[0] <= cells[-1] < 576
                               for cells in [sel["ref_anchors"], sel["query_cells"]])
                    if raw["query_index"] != "all":
                        assert len(raw["query_index"]) == len(sel["query_cells"])
                        assert len({j-i for i,j in zip(sel["query_cells"],raw["query_index"])}) == 1
                    assert len(sel["row_hashes"]) == 4
                    assert keyed.setdefault((arm,q["view_id"]),sel["row_hashes"]) == sel["row_hashes"]
                    if a.startswith("q16.") and parent and v == "base" and a.split(".")[0] == "q16":
                        assert sel["query_cells"] == geo["q16.pool"][q["view_id"]]
                    z = preds[arm][qid]
                    z["ref_stats"], z["q_stats"] = sel["reference_stats"], sel["query_stats"]
                    z["budget"] = (raw["rows_ref"],raw["rows_query"])
                if row["kind"] == "binary" and "query_cells" in sel:
                    geo[arm][q["view_id"]] = sel["query_cells"]
            assert not expected, f"missing {len(expected)} {filename}"
            attest[str(filename)] = dict(rows=count, sha256=digest(filename), pairs=len(pids))
    return preds, geo, attest


def counts(sub, tag):
    return {tag+"_n":len(sub), tag:sum(z["correct"] for z in sub), tag+"_invalid":sum(z["invalid"] for z in sub),
            tag+"_tie":sum(z["tie"] for z in sub), tag+"_lib_changes":sum(z["changed_tie"] for z in sub)}


def forced(z, truth):
    return z["scores"][truth] - max(v for k, v in z["scores"].items() if k not in (z["none"],truth))


def metrics(arm, by_q, pairs, items, geo):
    rows = [z for z in by_q.values() if z["pair"] in pairs]
    if not rows:
        return None
    report, cases, products = {"arm":arm}, {}, []
    groups = defaultdict(list)
    for x in rows:
        groups[x["role"], x["kind"]].append(x)
    budgets = Counter(x.get("budget") for x in rows)
    if None not in budgets:
        report["budget"] = ",".join(f"{i}+{j}" for i,j in sorted(budgets))
    for side, prefix in [("normal","N"),("visible","V")]:
        for kind in ["binary","type","location"]:
            values = groups[side,kind]
            if not values:
                continue
            tag = prefix + "_" + kind
            report.update(counts(values,tag))
            if kind == "binary":
                for rule in (*READINGS, "library"):
                    letters = [x[rule] if rule != "library" else {YES:"Yes",NO:"No"}.get(x["library"]) for x in values]
                    report[tag+"_"+rule+"_yes"] = letters.count("Yes")
                    report[tag+"_"+rule+"_invalid"] = letters.count(None)
                if "ref_stats" in values[0]:
                    for k in ("norm", "mean_max_cos", "near_duplicates"):
                        report[tag+"_ref_"+k] = float(np.mean([r["ref_stats"][k] for r in values]))
            else:
                report[tag+"_gate"] = sum(x["gate"] > 0 for x in values)
                # First token sensitivity only. The suffix is not decoded anew.
                for field in ("first","library"):
                    letter = lambda tok: chr(int(tok)+33) if 32<=tok<=40 else None
                    report[tag+"_"+field+"_valid"] = sum(letter(x[field]) in x["menu"] for x in values)
                    report[tag+"_"+field+"_correct"] = sum(letter(x[field]) == x["letter"] for x in values)
    pids = list(pairs)
    for pid, pair in pairs.items():
        d = dict(arm=arm, pair_id=pid, product=pair["product"], camera=pair["camera"],
                 bin=pair["visible"]["area_bin"], code=items[pair["visible"]["view_id"]]["defect_code"])
        for k in ("binary", "type", "location"):
            nn, vv = [by_q.get(pair[s]["view_id"]+"::"+k) for s in ("normal", "visible")]
            for tag, x in (("N",nn),("V",vv)):
                if x:
                    d[tag+"_"+k] = int(x["correct"])
                    d[tag+"_"+k+"_pred"] = x["pred"]
                    d[tag+"_"+k+"_truth"] = x["letter"]
                    d[tag+"_"+k+"_tie"] = int(x["tie"])
                    d[tag+"_"+k+"_library_changed"] = int(x["changed_tie"])
                    if k != "binary":
                        d[tag+"_"+k+"_gate"] = float(x["gate"])
            if k == "binary" and vv and nn:
                d.update(v=vv["m"], n=nn["m"], D=vv["m"]-nn["m"], C=(vv["m"]+nn["m"])*.5,
                         rank=int(vv["m"] > nn["m"]), both_binary=int(vv["correct"] and nn["correct"]))
                if vv["view"] in geo:
                    cov = np.asarray(items[vv["view"]]["coverage"],float).ravel()
                    d["coverage"] = float(cov[geo[vv["view"]]].sum()/cov.sum())
            elif k != "binary" and vv and nn:
                assert vv["menu"] == nn["menu"]
                E = forced(vv, vv["letter"])
                d[k+"_E"] = E
                d[k+"_E_control"] = forced(nn, vv["letter"])
                d[k+"_rank1"] = int(E>0)
                d[k+"_beats_normal"] = int(E > d[k+"_E_control"])
        for side in ("N","V"):
            if side+"_type" in d and side+"_location" in d:
                d[side+"_joint"] = d[side+"_type"]*d[side+"_location"]
        cases[pid] = d
    for col in ("N_joint","V_joint","type_rank1","location_rank1","type_beats_normal","location_beats_normal","both_binary"):
        vals = [d[col] for d in cases.values() if col in d]
        if vals:
            report[col],report[col+"_n"] = sum(vals),len(vals)
    if any("v" in d for d in cases.values()):
        assert all("v" in d for d in cases.values()), "unpaired/subset binary responses"
        pos, neg, cats = [np.array([d[k] for d in cases.values()]) for k in ("v","n","product")]
        x, dec = binary_stats(pos,neg,cats)
        report.update(x)
        report["hits"],report["fp"] = report["V_binary_first-token_yes"], report["N_binary_first-token_yes"]
        covs = [z["coverage"] for z in cases.values() if "coverage" in z]
        if covs:
            report["mean_coverage"] = float(np.mean(covs))
            report["coverage90"] = sum(c>.9 for c in covs)
        for i,pid in enumerate(pids):
            for target, (ph,nf,t) in dec.items():
                cases[pid].update({f"hit{target}":int(ph[i]),f"fp{target}":int(nf[i]),f"t{target}":t[cats[i]]})
        for g in sorted(set(cats)):
            w = cats==g
            y = dict(arm=arm,product=g,n=int(w.sum()),auc=auc(pos[w],neg[w]),mean_D=float((pos-neg)[w].mean()),
                     mean_C=float((.5*(pos+neg))[w].mean()))
            observed = [d["C"] for d in cases.values() if d["product"]==g]
            assert y["mean_C"]==float(np.mean(observed))
            for key in ("N_binary","V_binary","N_type","V_type","N_location","V_location","V_joint","N_joint","rank",
                        "hit10","fp10","hit5","fp5","type_rank1","location_rank1","both_binary"):
                a = [d[key] for d in cases.values() if d["product"]==g and key in d]
                if a:
                    y[key],y[key+"_n"]=sum(a),len(a)
            for target, (ph,nf,t) in dec.items():
                y[f"t{target}"]=t[g]
            products.append(y)
    return report, cases, products


def compare(base, alt):
    rows = []
    for col in ("N_binary","V_binary","N_type","V_type","N_location","V_location","N_joint","V_joint","both_binary","rank",
                "hit10","fp10","hit5","fp5","type_rank1","location_rank1"):
        common = [(r[col], alt[k][col]) for k,r in base.items() if k in alt and col in r and col in alt[k]]
        if common:
            freq = Counter(common)
            rows.append(dict(measure=col, n=len(common), zero_to_one=freq[0,1], one_to_zero=freq[1,0],
                             both_zero=freq[0,0], both_one=freq[1,1]))
    return rows


def score(root, source, waves, cohort, folder, parent=True, references=("q16.pool","div.pool","q24.pool"), include_order=False, complete_only=False):
    source = source.resolve()
    questions = {q["question_id"]: q for q in read_lines(source/"data/questions.jsonl")}
    items = {i["view_id"]:i for i in read_lines(source/"data/items.jsonl")}
    pool = {p["pair_id"]:p for p in read_lines(source/"data/pairs.jsonl")}
    pairs = {pid:pool[pid] for pid in cohort}
    assert len(pairs) == len(cohort)
    preds, geo, attest = verify_rows(root, source, waves, questions, pool, parent, include_order)
    reports, products, results, flips = [], [], {}, []
    excluded = {}
    for arm in sorted(preds):
        if complete_only:
            nb = sum(z["kind"] == "binary" and z["pair"] in pairs for z in preds[arm].values())
            if nb != 2*len(pairs):
                excluded[arm] = nb
                continue
        pieces = metrics(arm,preds[arm],pairs,items,geo[arm])
        if pieces:
            row, results[arm], goods = pieces
            reports.append(row)
            products.extend(goods)
    assert reports and all(a in results for a in references)
    for ref in references:
        for arm, alt in results.items():
            if arm == ref:
                continue
            for row in compare(results[ref], alt):
                flips.append(dict(reference=ref, arm=arm, **row))
    for name, rows in (("main",reports),("product",products),("flips",flips),("cases",[x for r in results.values() for x in r.values()])):
        emit(folder/(name+".csv"),rows)
    write_json(folder/"audit.json", dict(source=str(source),manifest=digest(source/"data/MANIFEST.sha256"),
               waves=waves, shards=attest, referenced_parent=parent, references=references, n=len(cohort), arms=sorted(results),
               complete_only=complete_only, excluded_binary_rows=excluded, scorer=digest(__file__), sha={k.name:digest(k) for k in folder.glob("*.csv")}))
    print(folder.name, len(reports), "arms", len(cohort), "pairs", sum(x["rows"] for x in attest.values()), "incremental rows")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--waves", nargs="*", default=[])
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--no-parent", action="store_true")
    p.add_argument("--order", action="store_true")
    p.add_argument("--refs", nargs="*", default=["q16.pool","div.pool","q24.pool"])
    p.add_argument("--complete-only", action="store_true", help="exclude arms with incomplete cohort-wide binary coverage")
    args = p.parse_args()
    root = run_dir()
    assert Path(args.tag).name == args.tag and args.tag not in (".","..")
    score(root,args.source,args.waves,load(args.cohort),root/"summary"/args.tag,not args.no_parent,args.refs,args.order,args.complete_only)


if __name__ == "__main__":
    main()
