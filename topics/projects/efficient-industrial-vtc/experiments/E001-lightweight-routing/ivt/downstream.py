"""Paired downstream results. Requires all shards, and a fixed image and answer manifest."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mmad import TASKS
from mmad import score
from .audit import public_check, public_jobs
from .endpoints import (against_evaluator, alarm_pairs, assemble, bootstrap, code, contrast_rows, detection, question_metadata,
                        strata_for, transitions)
from .estimates import csv_write
from .quality import ARMS, COLUMNS, MANIFEST, MANIFEST_SHA, public_timing
from .spec import SEED, put, sha


def finite(x):
    return float(x) if np.isfinite(x) else None


class Outcomes:
    """The score file contains raw strings. Separately retain item margins and a timed subset join."""
    def __init__(self, names, images, timed_ids=()):
        self.images = images
        self.names = names
        self.meta = question_metadata(images)
        self.image_index = {r["id"]:i for i,r in enumerate(images)}
        self.question_index = {qid:i for i,qid in enumerate(self.meta["ids"])}
        self.timed_ids = set(timed_ids)
        self.text = {key:{} for key in names}
        shape = (len(self.question_index), len(names))
        self.pred = np.full(shape, -2, dtype=np.int8)
        self.margin = np.full(shape, np.nan)
        self.nt = np.zeros(shape, dtype=int)
        self.nt_capped = np.zeros(shape, dtype=bool)
        self.keep = {key:{} for key in names}
        self.tied, self.cut = defaultdict(int), defaultdict(int)
        self.timing = {}
        self.diff = defaultdict(Counter)
        self.logitmax = defaultdict(float)

    def add(self, key, row):
        col, method = key
        assert key == (row["projection"], row["arm"])
        j = self.names.index(key)
        qid = row["id"]
        i = self.question_index[qid]
        owner = self.meta["owner"][i]
        assert self.images[owner]["id"] == row["image_id"]
        assert self.pred[i,j] == -2
        raw = row["raw_response"]
        self.text[key][qid] = raw
        options = self.meta["questions"][i]["options"]
        parsed = score.parse_fixed(raw, options)
        self.pred[i,j] = ord(parsed)-65 if parsed else -1
        y, logits = int(self.meta["y"][i]), row["option_logits"]
        assert len(logits) == len(options) and 0 <= y < len(logits)
        self.margin[i,j] = logits[y] - max(logits[:y]+logits[y+1:])
        self.nt[i,j] = row["nt"]
        self.nt_capped[i,j] = row["stop"] == "limit"
        if owner not in self.keep[key]:
            self.keep[key][owner] = row["selected"]
            if "boundary_ties" in row["route"]:
                self.tied[key] += int(row["route"]["boundary_ties"] > row["route"]["boundary_selected"])
                self.cut[key] += int(row["route"]["boundary_ties"] > 1)
        else:
            assert self.keep[key][owner] == row["selected"]
        if qid in self.timed_ids:
            self.timing[col, method, qid] = fingerprint(row)

    def projections(self, method, left, right):
        assert left["id"] == right["id"] and left["arm"] == right["arm"] == method
        assert left["projection"] == "last" and right["projection"] == "all"
        changed = self.diff[method]
        changed["n"] += 1
        changed["first_logits"] += int(right["changed_logits"] > 0)
        self.logitmax[method] = max(self.logitmax[method], right["logit_max_abs"])
        for k in ("first_id", "generated_ids", "raw_response", "option_logits", "position_hash", "selected_sha"):
            changed[k] += int(left[k] != right[k])

    @property
    def hits(self):
        assert self.pred.min() >= -1 and np.isfinite(self.margin).all()
        return self.pred == self.meta["y"][:,None]

    def score(self, out, repeats=2000):
        hits = self.hits
        images, names, meta = self.images, self.names, self.meta
        raw = assemble(images, meta, hits)
        primary = bootstrap(images, raw, repeats)
        sensitivity = bootstrap(images, raw, repeats, grouped=True)
        estimates = contrast_rows(names, meta, hits, raw, primary, sensitivity)
        csv_write(out / "contrasts.csv", estimates)
        csv_write(out / "alarm-shifts.csv", alarm_pairs(images, names, self.pred, meta, repeats))
        reports, summary, details, groups, joint, margins = {}, [], [], [], [], []
        for col in COLUMNS:
            products = {name:self.text[col,name] for projection,name in names if projection == col}
            legacy = score.evaluate(images, strata_for(images), products, "full", repeats, SEED)
            against_evaluator(legacy, names, primary, col)
            reports[col] = legacy
            for method, r in legacy["metrics"].items():
                key = col, method
                j = names.index(key)
                assert len(products[method]) == len(meta["ids"])
                count = r["coverage"]
                assert count["correct"] == hits[:,j].sum() and not count["missing"]
                assert count["invalid"] == (self.pred[:,j] == -1).sum()
                result = r["fixed_denominator"]
                orig = r["pinned_helper_audit"]
                summary.append(dict(projection=col, arm=method, questions=hits.shape[0], **count,
                                    q_acc=100*hits[:,j].mean(), nt_mean=self.nt[:,j].mean(),
                                    capped=int(self.nt_capped[:,j].sum()),
                                    **code(result["official_source_macro"]),
                                    strict=r["strict_letter"]["official_source_macro"]["Average"],
                                    semantic=r["semantic_detection_strata"]["official_source_macro"]["Average"],
                                    helper=orig["scores_macro_available_sources"]["Average"],
                                    helper_removed=orig["invalid_records_removed_by_upstream"],
                                    helper_skipped=orig["following_records_skipped_due_to_mutation"],
                                    **detection(self.pred[:,j], hits[:,j], meta)))
                for src, box in result["by_source"].items():
                    details.append(dict(projection=col, arm=method, source=src, **code(box["metrics"]),
                                        **{k:v["n"] for k,v in box["counts"].items()}))
                    for category, cat in result["by_source_category"][src].items():
                        groups.append(dict(projection=col, arm=method, source=src, category=category,
                                           **code(cat["metrics"]), **{k:v["n"] for k,v in cat["counts"].items()}))
                mix = r["image_joint_correctness"]["pooled"]
                for t, endpoint in enumerate(score.JOINT_ENDPOINTS):
                    total, right = raw[:,len(score.SLOTS)+t,[0,j+1]].sum(axis=0)
                    obs = mix["all_questions"][("all","normal","abnormal")[t]] if t < 3 else mix["task_pairs"][endpoint]
                    assert total == obs["eligible_images"]
                    assert right == obs.get("all_correct",obs.get("both_correct"))
                    joint.append(dict(projection=col, arm=method, endpoint=endpoint, n=total, both=right,
                                      pct=finite(primary.pooled[t,j]), first_only=obs.get("first_only"),
                                      second_only=obs.get("second_only"), neither=obs.get("neither_correct")))
                task = np.maximum(0, meta["slot"]-1)
                base = names.index((col,"full"))
                for t,label in enumerate(TASKS):
                    ix = task == t
                    if not ix.any():
                        continue
                    diff = self.margin[ix,j]-self.margin[ix,base]
                    vals = self.margin[ix,j]
                    margins.append(dict(projection=col, arm=method, task=label, n=int(ix.sum()),
                                        mean=vals.mean(), median=np.median(vals), tie=int((vals == 0).sum()),
                                        mean_change=diff.mean(), median_change=np.median(diff),
                                        increases=int((diff>0).sum()), decreases=int((diff<0).sum()),
                                        **{k:v for k,v in transitions(hits[ix,base],hits[ix,j]).items() if k!="n"}))
        for name, data in (("quality",summary),("sources",details),("categories",groups),("joint",joint),
                           ("margins",margins)):
            csv_write(out / (name+".csv"), data)
        if self.diff:
            shifts = []
            for method, changes in self.diff.items():
                a, b = [names.index((col,method)) for col in COLUMNS]
                assert changes["n"] == len(meta["ids"])
                shifts.append(dict(arm=method, **changes, logit_max_abs=self.logitmax[method],
                                   changed_parsed=int((self.pred[:,a] != self.pred[:,b]).sum()),
                                   changed_correctness=int((hits[:,a] != hits[:,b]).sum()),
                                   changed_margin=int((self.margin[:,a] != self.margin[:,b]).sum())))
            csv_write(out / "readout.csv", shifts)
        return reports


def fingerprint(row):
    return {k:row[k] for k in ("input_hash", "visual_hash", "position_hash", "selected_sha",
                               "raw_response", "generated_ids", "first_id", "option_logits")}


def score_all(out):
    assert sha(MANIFEST) == MANIFEST_SHA
    paths = public_jobs()
    images, qids, strata = score.load_manifest(MANIFEST)
    assert len(images) == 8366 and len(qids) == 39670 and len(strata) == 38
    tested = [q["id"] for im in public_timing(images)[0] for q in im["questions"]]
    assert len(tested) == 736
    names = [(col,a.name) for col in COLUMNS for a in ARMS]
    result = Outcomes(names, images, tested)
    audit = []
    for i, path in enumerate(paths):
        proof = public_check(i, path, images)
        proof["exit_sha256"] = sha(path / "exit.json")
        audit.append(proof)
        for a in ARMS:
            streams = [score.jsonl(path / f"{col}-{a.name}.jsonl.gz") for col in COLUMNS]
            for left, right in zip(*streams, strict=True):
                result.add(("last",a.name), left)
                result.add(("all",a.name), right)
                result.projections(a.name,left,right)
        if i % 8 == 7:
            print("inputs verified", i+1, flush=True)
    assert sum(r["generations"] for r in audit) == 872740
    assert len(result.timing) == 736*22
    assert all(len(result.keep[k]) == len(images) for k in names)
    csv_write(out / "shards.csv", audit)
    print("All shards verified. Scoring.", flush=True)
    reports = result.score(out)
    for col in COLUMNS:
        put(out / ("evaluator-" + col + ".json"), reports[col])
    joined = [dict(projection=c, arm=m, id=q, **row) for (c,m,q),row in sorted(result.timing.items())]
    put(out / "timed-join.json", joined)
    from .stratify import by_mask, selections
    by_mask(result, out)
    selections(result, out)
    print("Scored and linked", len(joined), "requests", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    score_all(p.parse_args().out)
