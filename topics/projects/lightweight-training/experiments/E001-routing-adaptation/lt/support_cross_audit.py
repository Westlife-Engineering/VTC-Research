"""U2. Replay the reference factorial and estimate paired effects at locked operating points."""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from . import control_score as cs, field_order as fo, paired_reference_audit as u1
from .control_score import digest, read, stable
from .score import bootstrap, interval
from .score_compare import auc_replicates
from .score_io import check, unique_keys

EXP = Path(__file__).resolve().parents[1]
PLAN = EXP / "configs/u2.json"
PLAN_SHA = "c73bf931b5e47b1c6e1314384ed0aa65a8ae3d5ea437cacf88377321e71134ba"
CROSS_SHA = "bcdaff7d5136dca8a171c25881978911f2e222d2304885150e892c9f87e2eba9"
DEVS = ("dev1", "dev2")
BASES = ("ref_pool", "ref_grid", "ref_match", "ref_aligned", "ref_ring")
MM, GG = "ref_match", "ref_grid"
MG, GM, SH = "cross_match_grid", "cross_grid_match", "cross_match_shuffle"
ROUTES = (*BASES, MG, GM, SH)
# Each two-arm contrast uses target minus reference. First letter denotes values.
CHANGES = dict(value_grid=(MG, GG), value_match=(MM, GM), coord_grid=(GM, GG),
               coord_match=(MM, MG), match_grid=(MM, GG), match_pool=(MM, "ref_pool"),
               match_aligned=(MM, "ref_aligned"), match_ring=(MM, "ref_ring"),
               match_shuffle=(MM, SH))


def replay(q, ref, query, slots):
    """Check stored anchors, donors and BF16 hashes against the original frozen cache."""
    from .host import tensor_hash
    ids, m = query["idx"], query["meta"]
    vals = m["selected_wide"]
    check(m["name"] == "wide" and m["control"] == "aligned" and m["evidence"] == "map"
          and m["k"] == len(vals) == len(ids) == 16 and ids == sorted(set(ids))
          and np.isfinite(vals).all() and query["sources"] == [[i] for i in ids]
          and tensor_hash(q["z"][ids]) == query["feature_sha256"]
          and all(len(bytes.fromhex(query[k])) == 32 for k in ("extra_sha256", "adapted_sha256")),
          "wide query or map drift")
    order = [i for i, v in sorted(zip(ids, vals), key=lambda iv: (-iv[1], iv[0]))]
    scores = u1.affinities(q["h16"], ref["h16"], order)
    audit = {}
    for name in ROUTES:
        s = slots[name]
        meta = s["meta"]
        check(meta["name"] == ("pool" if name == "ref_pool" else name) and meta["k"] == 16
              and meta["hw"] == [16,16] and meta.get("diagnostic", False) == (name not in BASES)
              and "adapted_sha256" not in s and "extra_sha256" not in s, "support role")
        if name in BASES:
            policy = name[4:]
            if policy in ("aligned", "match", "ring"):
                check(order == meta["ordered_query"], "query priority")
                if policy == "aligned":
                    check(order == meta["ordered_support"], "alignment")
                else:
                    status = u1.assignment(scores[policy], meta)
                    audit.update({policy+"_"+k: v for k, v in status.items()})
            idx, src = u1.expected(policy, order, meta.get("ordered_support"))
        else:
            values, anchors = (GG if name == GM else MM), (GG if name == MG else MM)
            perm = [i ^ 8 if name == SH else i for i in range(16)]
            donors = slots[values]["idx"]
            idx, src = slots[anchors]["idx"], [[donors[i]] for i in perm]
            check((meta["values"], meta["anchors"], meta["source_idx"], meta["permutation"])
                  == (values[4:], anchors[4:], donors, perm), "cross assignment")
            if name != SH:
                check(s["feature_sha256"] == slots[values]["feature_sha256"], "cross value drift")
        check(idx == s["idx"] and src == s["sources"], "wrong support anchors or donors")
        z = ref["z"][torch.tensor(src)].float().mean(1).to(ref["z"].dtype)
        check(tensor_hash(z) == s["feature_sha256"], "support hash")
    return dict(shared_cells=len(set(slots[MM]["idx"]) & set(slots[GG]["idx"])),
                same_rank=sum(x == y for x,y in zip(slots[MM]["idx"], slots[GG]["idx"])), **audit)


def registered(d):
    card = EXP/"results/runs"/(d.name+".json")
    rec = read(card)
    check(rec["status"] == read(d/"exit.json")["status"] == "passed"
          and rec["config_hash"] == digest(d/"config.json")
          and rec["evidence"][0]["sha256"] == digest(d/"evidence.json"), "unregistered run")
    c = read(d/"config.json")
    check(c["label"] == rec["label"] and c["parents"] == rec["parent_run_ids"], "run identity")
    return c, dict(card=digest(card), evidence=digest(d/"evidence.json"))


def ledger_order(root, names, manifests):
    # dispatch.new sorts JSON keys, then worker iterates the saved manifests mapping.
    check(list(manifests) == sorted(str(root/"manifests"/(p+".jsonl")) for p in names),
          "unexpected manifest paths or order")
    return [Path(path).stem for path in manifests]


def collect(root, paths):
    from tokenizers import Tokenizer
    check(digest(PLAN) == PLAN_SHA and len(paths) == 8, "expected U2 jobs")
    plan = read(PLAN)
    names = plan["common"]["panels"]
    jobs = {job["label"]: {**plan["common"], **job} for job in plan["jobs"]}
    files, runs, seen = [], [], set()
    panels = cs.load_panels(root/"manifests", names, 1, files)
    base = [r for name in (*DEVS, "cal") for r in panels[name]]
    check(len({r["group_id"] for r in base}) == len({r["view_id"] for r in base}) == 864,
          "cal/dev group reuse")
    token_sha = digest(fo.TOKENIZER)
    check(token_sha == read(root/"provenance/model.json")["files"][str(fo.TOKENIZER)][0], "tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    locks, pred = defaultdict(dict), defaultdict(lambda: defaultdict(dict))
    for d in paths:
        check(d.parent == root/"runs", "run path")
        c, rec = registered(d)
        label = c["label"]
        job = jobs[label]
        check(label not in seen and all(c[k] == v for k,v in job.items() if k != "parents")
              and c["parents"] == job["parents"] + [Path(c["init"]).parent.name]
              and c["side"] == 448 and c["slots"] == [0] and c["ref_k"] == c["taps"] == [16]
              and (c["start"], c["stop"], c["stride"]) == (0,None,1)
              and not any(c.get(k) for k in ("mass_base", "spatial", "bridge", "prefix_distance",
                                              "content_control", "pixel_mirror", "project", "pool")),
              "unexpected U2 protocol")
        seen.add(label)
        route, = c["routes"]
        arm = "u2_map/"+route
        run = cs.run_predictions(d, panels, 1, {arm}, locks, pred, files)
        runs.append(dict(label=label, **rec, **run))
        stable(locks["shared"], "protocol", run["protocol"], "weights or B1 protocol")
        src = Path(c["source_dir"])
        archive = read(src/"sha256.json")
        for module in ("host", "learn", "evidence", "routes", "routes_map", "routes_geometry",
                       "paired_reference", "support_cross"):
            f = "lt/"+module+".py"
            check(digest(src/f) == archive[f], "worker archive")
            stable(locks["code"], module, archive[f], "worker implementation")
        check(locks["code"]["support_cross"] == CROSS_SHA and
              locks["code"]["paired_reference"] == u1.SOURCE, "selector implementation")
        with gzip.open(d/"layouts.jsonl.gz") as stream:
            for name in ledger_order(root,names,c["manifests"]):
                for row in panels[name]:
                    t = json.loads(next(stream), object_pairs_hook=unique_keys)
                    r, q = t["slots"]
                    vid, question = row["view_id"], row["questions"]["vis"]
                    p = pred[arm][name][question["question_id"]]
                    check(p["layout_id"] == t["id"] and vid == t["view_id"]
                          and tok.decode([p["first_id"]], skip_special_tokens=False) == p["pred"],
                          "prediction order or token")
                    stable(locks["query"], vid, q, "query or map input/output")
                    stable(locks["slot"], (vid,route), r, "reference input across prompts")
                    offsets = fo.tokens(tok, question["prompt"], 1)
                    check(fo.positions(offsets, [r,q], 16) == (t["positions"][0], p["length"])
                          and len(t["positions"]) == 1, "full M-RoPE")
                    stable(locks["offsets"], vid, offsets, "text offsets")
                    # Same B1 request can occur under a second, matched-pair question ID.
                    stable(locks["repeats"], (route,vid,question["prompt"]),
                           (p["first_id"], p["logits"]), "same-input B1 outputs")
    check(seen == jobs.keys(), "missing U2 job")
    answers = {route: pred["u2_map/"+route] for route in ROUTES}
    return panels, locks, answers, dict(runs=runs, files=files, worker=locks["code"], tokenizer=token_sha)


def historical(root, panels, locks, answers):
    """Compare only U1's five shared map/K16 layouts. B4 and B1 predictions may differ."""
    out = []
    for parent in read(PLAN)["jobs"][0]["parents"]:
        d = root/"runs"/parent
        c, rec = registered(d)
        info = cs.run_predictions(d, panels, 1, set(), defaultdict(dict), {}, [])
        check(c["adapter"] == "u1q16_e1_map" and c["panels"] == list(DEVS)
              and info["batches"] == [4] and info["protocol"] == locks["shared"]["protocol"],
              "historical map protocol")
        old, new = defaultdict(dict), defaultdict(dict)
        with gzip.open(d/"layouts.jsonl.gz") as stream, (d/"pred.jsonl").open() as records:
            for panel in DEVS:
                for row in panels[panel]:
                    vid, qid = row["view_id"], row["questions"]["vis"]["question_id"]
                    for route in c["routes"]:
                        t = json.loads(next(stream))
                        p = {f: json.loads(next(records)) for f in c["fields"]}["vis"]
                        if route not in BASES:
                            continue
                        check(t["slots"] == [locks["slot"][vid, route], locks["query"][vid]]
                              and p["question_id"] == qid and p["route"] == route
                              and t["positions"][c["fields"].index("vis")] ==
                              fo.positions(locks["offsets"][vid], t["slots"], 16)[0],
                              "U1 reference, query, order or positions")
                        old[route][qid] = p
                        new[route][qid] = answers[route][panel][qid]
        out.extend(dict(run=parent, route=s, **rec, **u1.comparison(old[s],new[s])) for s in old)
    check(sorted(r["route"] for r in out) == sorted(BASES) and all(r["n"] == 384 for r in out),
          "U1 overlap")
    return out


def inputs(panels, locks):
    from .routes_map_extract import load
    support = lru_cache(maxsize=32)(load)
    for panel in (*DEVS, "cal"):
        for row in panels[panel]:
            vid = row["view_id"]
            q, qid, qsha = load(vid, row["image_sha256"])
            ref, rid, rsha = support(row["support_view_ids"][0], row["support_sha256s"][0])
            query = locks["query"][vid]
            slots = {s: locks["slot"][vid,s] for s in ROUTES}
            yield dict(panel=panel, group=row["group_id"], query=qid, query_sha256=qsha,
                       reference=rid, reference_sha256=rsha, feature=query["feature_sha256"],
                       extra=query["extra_sha256"], adapted=query["adapted_sha256"],
                       **replay(q, ref, query, slots))


def contrasts():
    eye = dict(zip(ROUTES, np.eye(len(ROUTES))))
    diff = {k: eye[t]-eye[b] for k,(t,b) in CHANGES.items()}
    interaction = diff["value_match"] - diff["value_grid"]
    return {**eye, **diff, "interaction": interaction}


def summarize(panel, mode, subset, metric, products, data, draws, seed, *, positive=None):
    data = np.asarray(data, dtype=float)
    if positive is None:
        means, reps = data.mean(0), bootstrap(data, products, draws, seed)
    else:
        means, reps = auc_replicates(data, positive, products, draws, seed)
    for name,w in contrasts().items():
        value = means @ w
        up = down = count = None
        if metric in ("actual_yes", "zero", "5%", "10%", "both_ok", "four_ok"):
            if name in ROUTES:
                count = int((data @ w).sum())
            if name in CHANGES:
                delta = data @ w
                up, down = int(sum(delta > 0)), int(sum(delta < 0))
        yield dict(panel=panel, mode=mode, subset=subset, metric=metric, effect=name,
                   n=len(products), products=len(set(products)), n_pos=None if positive is None else sum(positive),
                   estimate=value, count=count, up=up, down=down,
                   **interval(None if reps is None else reps @ w))


def organize(panels, answers):
    def aligned(s, name):
        return cs.aligned(panels[name], panels[name+"_rev"], answers[s][name], answers[s][name+"_rev"])
    by, pairs, cuts = {}, {}, []
    for s in ROUTES:
        by[s] = {r["view_id"]:r for dev in DEVS for r in aligned(s, dev)}
        pairs[s] = {r["view_id"]:r for dev in DEVS for r in aligned(s, dev+"_pair")}
        cal = aligned(s, "cal")
        for cut in cs.threshold_table(list(by[s].values()), cal, 0, 0):
            cuts.append(dict(route=s, **{k:cut[k] for k in (
                "mode","target","threshold","cal_n","cal_alarms","cal_fpr")}))
    return by, pairs, cuts


def outcomes(panels, by, pairs, cuts, draws, seed):
    thresholds = {(c["route"],c["mode"],c["target"]): c["threshold"] for c in cuts}
    for panel in (*DEVS, "pooled"):
        devs = DEVS if panel == "pooled" else [panel]
        items = [r for p in devs for r in panels[p]]
        matched = defaultdict(list)
        for dev in devs:
            for r in panels[dev+"_pair"]:
                matched[dev,r["pair_id"]].append(r)
        parts = []
        for pair in matched.values():
            check(len(pair) == 2, "missing matched image")
            a,b = sorted(pair, key=lambda r: r["visibility"] != "visible")
            check(a["visibility"] == "visible" and b["visibility"] != "visible"
                  and a["mate_view_id"] == b["view_id"] and b["mate_view_id"] == a["view_id"]
                  and (a["category"],a["camera"],a["support_view_ids"],a["questions"]["vis"]["prompt"])
                  == (b["category"],b["camera"],b["support_view_ids"],b["questions"]["vis"]["prompt"]),
                  "matched-pair identity")
            parts.append((a["view_id"], b["view_id"], a["category"]))
        for mode in cs.ORDERS:
            key = mode+"_margin"
            def table(rows, field):
                return np.asarray([[by[s][r["view_id"]][field] for s in ROUTES] for r in rows])
            for subset in ("normal","invisible","visible","tiny"):
                rows = [r for r in items if r["visibility"] == subset or
                        (subset == "tiny" and by[MM][r["view_id"]]["tiny"])]
                if not rows:
                    continue
                products = [r["category"] for r in rows]
                margin = table(rows, key)
                measures = {"margin":margin}
                if mode != "mean":
                    measures["actual_yes"] = table(rows,mode) == "Yes"
                for target in ("zero","5%","10%"):
                    measures[target] = margin > [thresholds[s,mode,target] for s in ROUTES]
                for metric,data in measures.items():
                    yield from summarize(panel,mode,subset,metric,products,data,draws,seed)
            for neg in ("normal","invisible","both"):
                rows = [r for r in items if neg == "both" or r["visibility"] in ("visible",neg)]
                yield from summarize(panel,mode,neg,"auroc",[r["category"] for r in rows],
                                     table(rows,key),draws,seed,
                                     positive=[r["visibility"] == "visible" for r in rows])
            gap = np.asarray([[pairs[s][x][key]-pairs[s][y][key] for s in ROUTES] for x,y,_ in parts])
            modes = cs.ORDERS[:2] if mode == "mean" else (mode,)
            ok = [[all(pairs[s][vid][o+"_ok"] for vid in (x,y) for o in modes) for s in ROUTES]
                  for x,y,_ in parts]
            for metric,data in (("margin_gap",gap), ("rank",(gap > 0)+.5*(gap == 0)),
                                ("four_ok" if mode == "mean" else "both_ok",ok)):
                yield from summarize(panel,mode,"matched",metric,[p for _,_,p in parts],data,draws,seed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs=8, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args(argv)
    root = Path(os.environ["LT_ROOT"]).resolve()
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and len(os.sched_getaffinity(0)) <= 4
          and args.seed >= 0 and args.bootstrap >= 0, "use CPU only with up to four cores")
    check(args.out.parent.resolve() == root/"scores" and args.out.name.startswith("support-cross-audit-")
          and not args.out.exists(), "expected new support-cross-audit-* directory")
    torch.set_num_threads(2)
    panels, locks, answers, meta = collect(root, args.runs)
    history = historical(root, panels, locks, answers)
    audit = list(inputs(panels, locks))
    by, pairs, cuts = organize(panels, answers)
    stats = list(outcomes(panels, by, pairs, cuts, args.bootstrap, args.seed))
    args.out.mkdir()
    outputs = {}
    for key,table in (("inputs",audit), ("cutoffs",cuts), ("effects",stats)):
        path = args.out/(key+".csv")
        with path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        outputs[path.name] = digest(path)
    modules = ("support_cross_audit","paired_reference_audit","routes_map_extract","field_order",
               "host","score_compare","control_score","score","score_io")
    summary = dict(**meta, plan=PLAN_SHA, history=history, outputs=outputs,
                   scenarios={p:len(rows) for p,rows in panels.items()}, routes=ROUTES,
                   contrasts={k:w.tolist() for k,w in contrasts().items()}, bootstrap=args.bootstrap,
                   seed=args.seed, scorer={m:digest(EXP/"lt"/(m+".py")) for m in modules},
                   command=[sys.executable,"-m","lt.support_cross_audit",*(sys.argv[1:] if argv is None else argv)],
                   python=sys.version, numpy=np.__version__, torch=torch.__version__)
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps(dict(output=str(args.out), rows=len(stats), history=history)))


if __name__ == "__main__":
    main()
