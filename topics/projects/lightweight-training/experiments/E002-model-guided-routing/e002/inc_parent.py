"""Read-only parent audit and CPU reconstruction of discovery cohorts, hard cases, controls."""
import csv
import json
import math
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from .config import EXP, REALIAD_DATA, QWEN_DIR, AD_DIR, digest, load_pilot, run_dir
from .cohort import Sample, read_lines, view_key
from .deep_results import verify_main
from .features import Features, TAPS
from .scoring import binary_reading
from .runlog import write_json, now

G = "q16-global"
PARENT = "20261228T182916Z-gpu41-a7a93494cd9745afacc12c967dbe991c"


def emit(file, rows):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with file.open("w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def baseline_rows(source):
    for stem in ["main", "reference"]:
        with (source / "answers" / (stem + ".jsonl")).open() as f:
            for line in f:
                row = json.loads(line)
                if row["variant"] == "base":
                    yield (row["arm"] if stem == "main" else "full+" + row["arm"]), row


def m(r):
    return r["scores"]["Yes"] - r["scores"]["No"]


def yes(r):
    return binary_reading(r["answer"], "first-token") == "Yes"


def auc(p, n):
    diff = np.subtract.outer(p, n)
    return float(((diff > 0) + .5 * (diff == 0)).mean())


def checks(source, root):
    start = now()
    pilot = load_pilot()
    initial = json.loads((root / "provenance/initial.json").read_text())
    record = json.loads((EXP / f"results/runs/{PARENT}.json").read_text())
    assert record["status"] == "passed" and source == Path(initial["parent"]).resolve() != root
    ev = {}
    for row in record["evidence"]:
        path = Path(row["uri"].removeprefix("ssh://gpu41"))
        assert path.is_relative_to(source) and path.stat().st_size == row["size_bytes"]
        ev[str(path.relative_to(source))] = digest(path)
        assert ev[str(path.relative_to(source))] == row["sha256"], path
    sample = Sample(source)
    assert len(sample.by_question) == len(sample.questions) == 1063
    assert sample.manifest_sha256 == record["config_hash"]
    assert digest(root / "provenance/pip.freeze") == record["environment"]["pip_freeze_sha256"]
    assert digest(source / "acceptance/parse-rule.json") == record["evaluator_revision"]["parse_rule_sha256"]
    assert digest(EXP / "e002/scoring.py") == record["evaluator_revision"]["scoring_sha256"]
    for key in ["catalog", "lock"]:
        assert digest(REALIAD_DATA / (key + (".jsonl" if key == "catalog" else ".json"))) == pilot["data"][key + "_sha256"]
    close = json.loads((source / "provenance/closeout.json").read_text())
    assert digest(AD_DIR / "modeling_ad_copilot.py") == close["models"]["ad_copilot"]["modeling_sha256"]
    changed = [n for n, d in close["source_files"].items() if digest(EXP / n) != d]
    assert not [n for n in changed if n.startswith("e002/")], changed
    rows = read_lines(source / "answers/main.jsonl")
    keys = {tuple(r["key"]) for r in rows}
    assert len(keys) == len(rows)
    main = verify_main(sample, keys, rows)
    by_key = {(r["arm"], r["question_id"]): r for r in rows if r["variant"] == "base"}
    refrows = read_lines(source / "answers/reference.jsonl")
    assert len(refrows) == len(set(tuple(r["key"]) for r in refrows)) == 4 * 1063
    for r in refrows:
        old = by_key[r["arm"], r["question_id"]]
        assert r["variant"] == "base" and r["status"] == "passed" and r["answer"]["decode_ok"]
        assert (r["input"]["rows_ref"], r["input"]["rows_query"]) == (576, 72)
        assert all(old[k] == r[k] for k in ("body_sha256", "role", "support", "pair_id", "truth_letter", "kind"))
        assert old["selection"]["query_cells"] == r["selection"]["query_cells"]
        assert old["input"]["query_index"] == r["input"]["query_index"]
        by_key["full+" + r["arm"], r["question_id"]] = r
    cohorts = {k: set(v) for k, v in sample.manifest["cohorts"].items()}
    cohorts["unused108"] = cohorts["added"] - cohorts["deep_1"] - cohorts["deep_2"]
    cohorts["all"] = {r["pair_id"] for r in sample.pairs}
    cohorts["deep"] = cohorts["deep_1"] | cohorts["deep_2"]
    assert len(cohorts["deep"]) == 36 and len(cohorts["all"]) == 180
    assert len(cohorts["unused108"]) == 108 and not (cohorts["added"] & cohorts["pilot"])
    query_groups = {q["group_id"] for q in sample.items.values()}
    assert len(query_groups) == 360 and not query_groups & {s["group_id"] for s in sample.support_rows.values()}
    cache = {}
    controls = []
    for tag in ("R1", "R2"):
        feats = Features(source, tag)
        for model in ("ad", "qwen"):
            folder = feats.folders[model]
            idx = feats.index[model]
            expected = {x["view_id"] for x in sample.items.values() if tag == "R1" or x["small_batch"]}
            assert len(idx) == len(expected) and set(feats.by_view[model]) == expected
            ids = {p["pair_id"]: p["support"][tag] for p in sample.pairs}
            cache[str((folder / "index.json").relative_to(source))] = digest(folder / "index.json")
            for key, entry in idx.items():
                vid = entry["view_id"]
                path = folder / entry["file"]
                assert entry["file"] == key + ".pt" and key == view_key(vid)
                cache[str(path.relative_to(source))] = digest(path)
                d = feats.get(model, vid)
                assert d["view_id"] == vid and d["support_view_id"] == entry["support_view_id"] == ids[sample.items[vid]["pair_id"]]
                assert d["support"] == tag and tuple(d["taps"]) == TAPS
                assert d["dev"].shape == (8, 576) and torch.isfinite(d["dev"]).all()
                if model == "qwen":
                    assert d["z"].shape == (576, 3584) and d["z"].dtype == torch.bfloat16 and torch.isfinite(d["z"]).all()
                if tag == "R1":
                    for arm in (["div", "q8", G, "q24", "q32", "q-merger"] if model == "qwen" else
                                ["ad8", "ad16", "ad24", "ad32", "ad-merger", "ad-compare"]):
                        coord = feats.select(vid, arm)["cells"]
                        for q in sample.questions_of(vid):
                            assert by_key[arm, q["question_id"]]["selection"]["query_cells"] == coord
                feats.cache.clear()
    write_json(root / "provenance/parent-cache.json", cache)
    for arm in ["full-576", G, "qwen", "full+" + G, "ad-paired", "ad-self", "div", "q8", "q24", "q-attn"]:
        ab = [[by_key[arm, p[side]["view_id"] + "::binary"] for p in sample.pairs] for side in ("visible", "normal")]
        (pos, neg), (p, n) = ab, (np.array(list(map(m, side))) for side in ab)
        controls.append(dict(arm=arm, hits=sum(map(yes, pos)), fp=sum(map(yes, neg)), pairs=int((p > n).sum()),
                             pooled_auc=round(auc(p, n), 4), mean_D=float((p-n).mean()), mean_C=float((p+n).mean()/2)))
    assert [(x["hits"], x["fp"], x["pairs"], x["pooled_auc"]) for x in controls[:4]] == [
        (40, 2, 155, .7691), (105, 28, 146, .7848), (72, 4, 159, .8735), (107, 11, 159, .8697)]
    emit(root / "summary/parent_controls.csv", controls)
    cases, all14 = [], pilot["main"]["qwen_pooled_72"]
    for pair in sample.pairs:
        pid = pair["pair_id"]
        item = sample.items[pair["visible"]["view_id"]]
        qid = item["view_id"] + "::binary"
        cov = np.asarray(item["coverage"], float).reshape(576)
        assert cov.sum() > 0
        sel = {a: by_key[a, qid]["selection"]["query_cells"] for a in all14}
        overlap = {a: float(cov[cells].sum() / cov.sum()) for a, cells in sel.items()}
        miss14 = all(not yes(by_key[a, qid]) for a in all14)
        ad, g = yes(by_key["ad-paired", qid]), yes(by_key[G, qid])
        tag = ("ad_only14" if ad else "all_miss") if miss14 else ("reverse" if g and not ad else "other")
        shift = lambda s: max(map(abs, sample.items[pair[s]["view_id"]]["alignment"]["shift_cells"]))
        cases.append(dict(pair_id=pid, question_id=qid, product=pair["product"], camera=pair["camera"],
                          bin=item["area_bin"], code=item["defect_code"], tag=tag,
                          mask_cells=int((cov > 0).sum()), global_hit=int(g), ad_hit=int(ad),
                          ref_hit=int(yes(by_key["full+" + G, qid])), dense_hit=int(yes(by_key["qwen", qid])),
                          best_coverage=max(overlap.values()), best_arm=max(overlap, key=overlap.get),
                          offset_N=shift("normal"), offset_V=shift("visible"),
                          **{f"cov_{k}": v for k, v in overlap.items()}))
    emit(root / "summary/parent_cases.csv", cases)
    hard = [x for x in cases if x["tag"] == "ad_only14"]
    counts = dict(Counter(x["tag"] for x in cases), above90=sum(x["best_coverage"] > .9 for x in hard),
                  global90=sum(x["cov_q16-global"] > .9 for x in hard), ad1690=sum(x["cov_ad16"] > .9 for x in hard),
                  ref=sum(x["ref_hit"] for x in hard), dense=sum(x["dense_hit"] for x in hard))
    assert [counts[k] for k in ("ad_only14", "all_miss", "reverse", "above90", "ref", "dense")] == [34, 15, 5, 30, 9, 3]
    for tag in ("ad_only14", "all_miss", "reverse"):
        cohorts[tag] = {x["pair_id"] for x in cases if x["tag"] == tag}
    cohorts["sentinel"] = set(p["pair_id"] for p in sample.pairs if p["pair_id"] in cohorts["pilot"] and p["small_batch"])
    assert len(cohorts["sentinel"]) == 4
    for name, ids in cohorts.items():
        write_json(root / f"config/{name}.json", [x["pair_id"] for x in sample.pairs if x["pair_id"] in ids])
    out = dict(start=start, end=now(), main=main, controls=controls, cases=counts, source_differences=changed,
               cohorts={k: len(v) for k, v in cohorts.items()}, verified_evidence=ev,
               parent_cache=digest(root/"provenance/parent-cache.json"), parent_id=PARENT,
               models=close["models"], env=digest(root/"provenance/pip.freeze"), manifest=sample.manifest_sha256)
    write_json(root/"acceptance/parent.json", out)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    checks(p.parse_args().source.resolve(), run_dir())
