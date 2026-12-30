"""F5 CPU readout of frozen J2 type answers. No model or paired query as input.

Supply the inc_score --parent audit.json of P R1. To evaluate another discovery
cohort, pass its inc_score --target audit.json file(s) covering all three arms
and --support R1 or R2. The normal-score control always stays fixed to P R1.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .config import digest
from .questions import DEFECT_LABELS, NONE, TYPE_OPTIONS, body
from .scoring import parse

BASE, MATCH, BLIND = "late24.pool", "late24.pool.refvalue", "blind24.pool.refvalue"
ARMS = (BASE, MATCH, BLIND)
CODES = tuple(DEFECT_LABELS)
METHODS = ("scores", "matched", "blind", "normal17", "QS_plus1")
LETTERS = "ABCDEFGHI"
P_AUDIT = "920a3fd28db5354c7a17d31c0fc9449a3b3d17202974969f23dc55e5c958cdd3"
SEED, REPS = 20261229, 4000


def check(ok, message):
    if not ok:
        raise ValueError(message)


def visible_menu(text):
    """Derive score order only from the visible English options."""
    names = {name: code for code, name in TYPE_OPTIONS.items()}
    options = text.splitlines()[1:-1]
    check(len(options) == len(LETTERS), "option count")
    menu = {k: names.get(line.removeprefix(k + ". ")) for k, line in zip(LETTERS, options)}
    check(set(menu.values()) == TYPE_OPTIONS.keys() and body("type", menu) == text, "type menu")
    return menu


def semantic(menu, scores):
    check(scores.keys() == menu.keys() and all(math.isfinite(x) for x in scores.values()), "scores")
    return {menu[k]: scores[k] for k in LETTERS if menu[k] != NONE}


def readout(actual, original, matched, blind, prior):
    """Eight-way argmax, with ties resolved in the current prompt's letter order."""
    check(actual in (*CODES, NONE, "invalid") and
          all(s.keys() == DEFECT_LABELS.keys() and all(math.isfinite(x) for x in s.values())
              for s in (original, matched, blind, prior)), "semantic scores")
    scores = dict(scores=original, matched={k: v - matched[k] for k, v in original.items()},
                  blind={k: v - blind[k] for k, v in original.items()},
                  normal17={k: v - prior[k] for k, v in original.items()},
                  QS_plus1={k: v + int(k == "QS") for k, v in original.items()})
    results = {"actual": actual}
    for method, s in scores.items():
        winner = max(s, key=s.get)
        results[method] = winner if actual in CODES else actual
        results["forced_" + method] = winner
        results["tie_" + method] = int(list(s.values()).count(s[winner]) > 1)
    return results


def normal_priors(normals):
    """Each calibration record is (P product, P R1 normal original scores)."""
    products = Counter(p for p, _ in normals)
    check(len(products) == 18 and set(products.values()) == {10}, "P normal coverage")
    return {p: {k: math.fsum(s[k] for product, s in normals if product != p) / 170
                for k in CODES} for p in sorted(products)}


def load_json(path):
    return json.loads(path.read_bytes())


def record(path, evidence, expected=None):
    sha = digest(path)
    check(evidence.setdefault(str(path), sha) == sha and (expected is None or sha == expected),
          f"hash mismatch {path}")
    return sha


def questions(audit, evidence):
    folder = Path(audit["source"]) / "data"
    manifest = folder / "MANIFEST.sha256"
    record(manifest, evidence, audit["manifest"])
    expected = {name: h for h, name in (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}
    for name in ("questions.jsonl", "pairs.jsonl"):
        record(folder / name, evidence, expected[name])
    pairs, qs = {}, {}
    with (folder / "pairs.jsonl").open() as stream:
        for p in map(json.loads, stream):
            pid = p["pair_id"]
            check(pid not in pairs, "duplicate pair")
            pairs[pid] = p
    with (folder / "questions.jsonl").open() as stream:
        for q in map(json.loads, stream):
            if q["kind"] != "type":
                continue
            qid, role = q["question_id"], q["role"]
            pair = pairs[q["pair_id"]]
            menu = visible_menu(q["body"])
            check(qid not in qs and qid == q["view_id"] + "::type" and role in ("visible", "normal")
                  and q["view_id"] == pair[role]["view_id"] and q["camera"] == pair["camera"]
                  and q["product"] == pair["product"] and menu == q["menu"]
                  and q["prompt"] == q["prefix"] + "\n" + q["body"]
                  and q["options"] == {k: TYPE_OPTIONS[v] for k, v in menu.items()}
                  and menu[q["truth_letter"]] == q["truth_semantic"]
                  and (q["truth_semantic"] == NONE) == (role == "normal"), "identity or label")
            qs[qid] = q
    roles = Counter((q["pair_id"], q["role"]) for q in qs.values())
    check(len(pairs) == audit["n"] and roles == Counter((pid, role) for pid in pairs
          for role in ("normal", "visible")), "question coverage")
    return pairs, qs


def validate(row, q, pair, support, signature):
    sel, inp, answer = row["selection"], row["input"], row["answer"]
    fields = ("pair_id", "role", "product", "camera", "view_id", "kind", "truth_letter", "truth_semantic")
    variant = "base" if support == "R1" else "r2"
    check(row["status"] == "passed" and row["fingerprint"] == signature and row["variant"] == variant
          and row["key"] == [row["arm"], variant, q["question_id"]]
          and row["asked_id"] == row["question_id"] == q["question_id"]
          and all(row[k] == q[k] for k in fields)
          and row["body_sha256"] == hashlib.sha256(q["body"].encode()).hexdigest()
          and row["support"] == sel["support"] == support
          and sel["support_view_id"] == pair["support"][support], "row identity")
    check(answer["decode_ok"] and answer["ids"][0] == answer["first_token"]
          and len(answer["ids"]) == answer["steps"] <= q["max_new_tokens"], "bad generation")
    cells = sel["query_cells"]
    check((inp["rows_ref"], inp["rows_query"], inp["length"] - inp["text_tokens"]) == (16, 24, 40)
          and sel["ref_mode"] == "pool" and sel["ref_anchors"] == [144*y+6*x for y in range(4) for x in range(4)]
          and sel["query_mode"] == row["arm"].split(".")[0] and cells == sorted(set(cells))
          and len(cells) == 24 and 0 <= cells[0] <= cells[-1] < 576
          and inp["query_index"] == [c+593 for c in cells]
          and len(sel["row_hashes"]) == 4 and all(len(h) == 64 for h in sel["row_hashes"]), "input geometry")
    proxy = row["arm"] != BASE
    check(sel["expression"] == ("refvalue" if proxy else None)
          and (not proxy or (sel["row_hashes"][2] == sel["support_at_cells_sha"]
                             and 0 < sel["changed_rows"] <= 24)), "wrong query values")
    if row["arm"] == BLIND:
        donor = sel["blind"]
        check(donor["support"] == "R1" and donor["cells"] == cells and donor["donor_pair"] != q["pair_id"],
              "blind donor")


def align(rows):
    a, b, c = (rows[k]["selection"] for k in ARMS)
    common = ("source", "source_hash", "support_view_id", "template_sha256")
    check(a.get("blind") is None and b["blind"] is None
          and all(a[k] == b[k] == c[k] for k in common)
          and a["row_hashes"][:2] == b["row_hashes"][:2] == c["row_hashes"][:2]
          and a["query_cells"] == b["query_cells"] and a["pos_sha256"] == b["pos_sha256"]
          and a["row_hashes"][3] == b["row_hashes"][3] and a["row_hashes"][2] != b["row_hashes"][2]
          and b["support_z_sha"] == c["support_z_sha"]
          and (b["query_cells"] != c["query_cells"] or b["row_hashes"] == c["row_hashes"]),
          "different question context or support")


def accepted_cases(path, support):
    wanted = {arm + (".r2" if support == "R2" else "") for arm in ARMS}
    indexed = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["arm"] in wanted:
                key = row["arm"].removesuffix(".r2"), row["pair_id"]
                check(key not in indexed, "duplicate accepted case")
                indexed[key] = row
    return indexed


def collect(paths, support, evidence):
    """Join accepted native answers by exact arm, support, variant and question."""
    audits = []
    for path in paths:
        record(path, evidence)
        audits.append(load_json(path))
    audit = audits[0]
    pairs, qs = questions(audit, evidence)
    groups = defaultdict(dict)
    seen = set()
    for path, item in zip(paths, audits):
        check(all(item[k] == audit[k] for k in ("source", "manifest", "n")), "mixed datasets")
        record(path.with_name("cases.csv"), evidence, item["sha"]["cases.csv"])
        accepted = accepted_cases(path.with_name("cases.csv"), support)
        for filename, info in item["shards"].items():
            file = Path(filename)
            if file.name != "native.jsonl":
                continue
            folder = file.parent.parent
            check(folder.resolve().is_relative_to(path.parents[2] / "work") and
                  folder.parent.name in item["waves"], "outside audited run")
            meta = folder / "provenance/native.json"
            m = load_json(meta)
            arms = set(m["arms"]).intersection(ARMS)
            if not arms or m["support"] != support or m["shift"] or "type" not in m["kinds"]:
                continue
            check(file not in seen and m["manifest"] == audit["manifest"] and m["source"] == audit["source"],
                  "duplicate or foreign shard")
            seen.add(file)
            sig = record(meta, evidence)
            record(file, evidence, info["sha256"])
            record(folder / "pairs.json", evidence, m["pairs_sha"])
            ids = load_json(folder / "pairs.json")
            check(len(set(ids)) == len(ids) == info["pairs"] and set(ids) <= pairs.keys(), "shard pairs")
            wanted = {(a, pairs[pid][role]["view_id"] + "::type")
                      for a in arms for pid in ids for role in ("visible", "normal")}
            n = 0
            with file.open() as stream:
                for n, row in enumerate(map(json.loads, stream), 1):
                    arm, qid = row["arm"], row["question_id"]
                    if arm not in ARMS or row["kind"] != "type":
                        continue
                    check((arm, qid) in wanted and arm not in groups[qid], "duplicate or unexpected row")
                    wanted.remove((arm, qid))
                    validate(row, qs[qid], pairs[row["pair_id"]], support, sig)
                    original = accepted[arm, row["pair_id"]]
                    tag = "N_type" if row["role"] == "normal" else "V_type"
                    letter = parse("type", row["answer"]["text"], LETTERS)
                    check(original[tag+"_pred"] == (letter or "") and original[tag+"_truth"] == row["truth_letter"]
                          and original["product"] == row["product"] and original["camera"] == row["camera"],
                          "generation differs from accepted cases")
                    groups[qid][arm] = {**row, "locator": f"{filename}:{n}"}
            check(not wanted and n == info["rows"], "missing records")
    check(groups.keys() == qs.keys() and all(set(g) == set(ARMS) for g in groups.values()), "incomplete J2")
    for rows in groups.values():
        align(rows)
    return pairs, qs, groups


def cases(data, priors, support):
    pairs, qs, groups = data
    check({p["product"] for p in pairs.values()} == priors.keys(), "product coverage")
    for qid, q in sorted(qs.items()):
        rows = groups[qid]
        menu = visible_menu(q["body"])
        answer = rows[BASE]["answer"]
        actual = menu.get(parse("type", answer["text"], menu), "invalid")
        result = readout(actual, *(semantic(menu, rows[k]["scores"]) for k in ARMS), priors[q["product"]])
        yield dict(support=support, variant=rows[BASE]["variant"], pair_id=q["pair_id"], question_id=qid,
                   product=q["product"], camera=q["camera"], batch=pairs[q["pair_id"]].get("batch", "parent"),
                   role=q["role"], truth=q["truth_semantic"], text=answer["text"],
                   bf16_tie=int(answer["bf16_tie"]), library_changed=int(answer["first_token"] != answer["library_token"]),
                   **result, **{arm: rows[arm]["locator"] for arm in ARMS})


def paired(rows, method, ref):
    """Accuracy denominators include invalid and none responses. Forced N is distribution only."""
    valid = not method.startswith("forced_") or not rows or rows[0]["role"] == "visible"
    freq = Counter(r[method] for r in rows)
    changes = Counter((r[ref] == r["truth"], r[method] == r["truth"]) for r in rows)
    saved, lost = changes[False, True], changes[True, False]
    return dict(method=method, reference=ref, n=len(rows),
                correct=changes[True, True]+saved if valid else None,
                reference_correct=changes[True, True]+lost if valid else None,
                saved=saved if valid else None, lost=lost if valid else None, net=saved-lost if valid else None,
                switched=sum(r[ref] != r[method] for r in rows), none=freq[NONE], invalid=freq["invalid"],
                ties=sum(r["bf16_tie" if method == "actual" else "tie_"+method.removeprefix("forced_")]
                         for r in rows),
                **{k: freq[k] for k in CODES})


def comparisons():
    yield "actual", "actual"
    for method in METHODS:
        yield method, "actual"
        yield "forced_"+method, "forced_scores"
        if method != "matched":
            yield "matched", method
            if method != "scores":
                yield "forced_matched", "forced_"+method


def summary(rows, role):
    products = sorted({r["product"] for r in rows})
    groups = [[r for r in rows if r["product"] == p] for p in products]
    draw = np.random.default_rng(SEED).integers(0, len(groups), (REPS, len(groups)))
    for method, ref in comparisons():
        result = paired(rows, method, ref)
        info = dict(products_up=None, products_down=None, best_product=None, net_without_best=None,
                    pp=None, lo95_pp=None, hi95_pp=None)
        if result["net"] is not None:
            net = np.array([paired(g, method, ref)["net"] for g in groups])
            sizes = np.array(list(map(len, groups)))
            changes = 100 * net[draw].sum(axis=1) / sizes[draw].sum(axis=1)
            lo, hi = np.percentile(changes, (2.5, 97.5))
            info.update(products_up=int((net > 0).sum()), products_down=int((net < 0).sum()),
                        best_product=products[int(net.argmax())], net_without_best=int(net.sum()-net.max()),
                        pp=100*result["net"]/len(rows), lo95_pp=float(lo), hi95_pp=float(hi))
        yield dict(role=role, **result, **info)


def emit(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(parent, target, support, out):
    inputs = {}
    record(parent, inputs, P_AUDIT)
    source = collect([parent], "R1", inputs)
    _, qs, groups = source
    priors = normal_priors([(q["product"], semantic(visible_menu(q["body"]), groups[qid][BASE]["scores"]))
                            for qid, q in qs.items() if q["role"] == "normal"])
    check(target or support == "R1", "P uses R1 only")
    data = collect(target, support, inputs) if target else source
    if target:
        check(not source[0].keys() & data[0].keys() and not qs.keys() & data[1].keys(), "P overlap")
    details = list(cases(data, priors, support))
    main, classes, products = [], [], []
    for role in ("normal", "visible"):
        cohort = [r for r in details if r["role"] == role]
        main.extend(summary(cohort, role))
        for p in sorted(priors):
            items = [r for r in cohort if r["product"] == p]
            products.extend(dict(product=p, role=role, **paired(items, m, ref)) for m, ref in comparisons())
        if role == "visible":
            for k in CODES:
                items = [r for r in cohort if r["truth"] == k]
                classes.extend(dict(truth=k, **paired(items, m, ref)) for m, ref in comparisons())
    out.mkdir(parents=True, exist_ok=False)
    tables = dict(cases=details, main=main, by_truth=classes, product=products)
    for name, rows in tables.items():
        emit(out / (name + ".csv"), rows)
    report = dict(parent=str(parent), target=list(map(str, target)), support=support, arms=ARMS,
                  type_questions=len(details), inputs=inputs, normal17=priors, seed=SEED, replicates=REPS,
                  uncertainty="Paired bootstrap of products, percentile 95% intervals in pp, P priors frozen.",
                  readout="actual is generation. Others retain its none/invalid gate unless forced_. "
                          "Ties use first visible letter. Forced normal rows show only distributions.",
                  extra_visual_rows_per_rerank={"matched": 40, "blind": 40}, scorer=digest(__file__),
                  score_label_sources={name: digest(Path(__file__).with_name(name)) for name in
                                       ("questions.py", "scoring.py")},
                  sha={p.name: digest(p) for p in sorted(out.glob("*.csv"))})
    (out / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--target", nargs="+", type=Path, default=[])
    parser.add_argument("--support", choices=("R1", "R2"), default="R1")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    evaluate(args.parent.resolve(), [p.resolve() for p in args.target], args.support, args.out)
