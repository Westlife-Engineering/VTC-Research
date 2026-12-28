"""A10. Preserve the candidate CE values, redirect only the attribute gate gradient."""
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

import numpy as np
import torch

from . import fit_training as fit, learn, worker
from .exposure_audit import expect, read
from .locks import ROOT, digest
from .score_io import NONE, check, unique_keys
from .tune_prefix import state_hash

MODES = ("negative", "positive", "both", "matched_negative")
BASE = {"m512": "A2-original", "t320": "A6-original-t320"}
PANEL = ROOT/"manifests/a2_original_3072.jsonl"
TRAINING = ROOT/"scores/fit-training-20261228T062810Z-gpu41-cf67822d-9eab-45e4-87bd-04b204e41b47/summary.json"
LOCK = "93d07886a43068c2572cc02941b5ab058c55bcc3de75ba442f1ac98f871e251f"
STEPS = [96, 192, 288, 384]
TRACE = "null_gradient.jsonl.gz"


def precheck(c):
    arch, mode = c["arch"], c["null_gradient"]
    check(__debug__ and arch in BASE and mode in MODES, "unknown A10 experiment")
    check(digest(TRAINING) == LOCK, "A2/A6 training receipt")
    base = read(TRAINING)["runs"][BASE[arch]]
    rec, = base["runs"]
    parent = ROOT/"runs"/rec["run"]
    check(digest(parent/"evidence.json") == rec["evidence"] and
          digest(parent/"config.json") == rec["config"], "parent training")
    expected = dict(read(parent/"config.json"), label=f"A10-{mode}-{arch}",
                    null_gradient=mode, save_steps=STEPS, epochs=1, require_cache=True)
    dynamic = {"parents", "source_dir", "source_hash", "soft_limit", "resume", "resume_sha256"}
    fixed = lambda x: {k:v for k,v in x.items() if k not in dynamic}
    check(state_hash(fixed(expected)) == state_hash(fixed(dict({"epochs":1}, **c))), "A10 protocol")
    check(isinstance(c["parents"], list) and parent.name in c["parents"] and
          0 < c["soft_limit"] <= 1580 and c["timeout_seconds"] == 1740, "parent or time")
    check(PANEL.resolve() == PANEL and c["manifests"] == {str(PANEL):digest(PANEL)}, "manifest")
    check(("resume" in c) == ("resume_sha256" in c), "incomplete resume")
    if "resume" in c:
        path = Path(c["resume"])
        check(path.resolve() == path and path.parent.parent == ROOT/"runs"
              and path.parent.name in c["parents"] and digest(path) == c["resume_sha256"]
              and fit.protocol(read(path.parent/"config.json")) == fit.protocol(c), "resume source")
    return base


def correction(x, null, positive, matched):
    """Zero forward value. The detached coefficient is applied to the logit tangent."""
    rest = torch.cat((x[:null], x[null+1:]))
    q = rest.detach().softmax(0)
    prob = x.detach().softmax(0)
    gap = -prob[null] if positive else prob[:null].sum() + prob[null+1:].sum()
    u = 1 / len(q)
    scale = ((1 + q.square().sum()) / (1 + u)).sqrt() if matched else 1.
    delta = (rest - rest.detach()) @ (gap * (scale*u - q))
    if matched:
        delta = delta - (x[null] - x[null].detach()) * (gap * (scale-1))
    return delta


def surrogate(logits, examples, mode, trace):
    """Observe the full backward pass at host.logits, including both reduction factors."""
    check(mode in MODES and len(examples) == len(logits) == 3, "mode or fields")
    ce = worker.task_ce(logits, examples)
    positive = examples[0][1]["semantic_answer"] == "Yes"
    active = mode == "both" or (mode == "positive") == positive
    out, tokens, values, qids = [], [], [], []
    for i, (packed, question) in enumerate(examples):
        ids = [question["option_ids"][a] for a in question["letters"]]
        null = ids.index(NONE if i else "No")
        y = question["target"]
        check(len(ids) == len(set(ids)) == len(set(packed[2])) and
              ids[y] == question["semantic_answer"] and (y != null) == positive and
              (i or set(ids) == {"Yes", "No"}), "menu or visibility")
        x = logits[i, packed[2]]
        out.append(ce[i] + correction(x, null, positive, mode == "matched_negative")
                   if i and active else ce[i])
        tokens.append(packed[2])
        values.append(x.detach())
        qids.append(question["question_id"])

    def capture(grad):
        parts = [grad[i, t] for i,t in enumerate(tokens)]
        check(torch.count_nonzero(grad) == torch.count_nonzero(torch.cat(parts)), "non-menu gradient")
        worker.dump(trace, dict(qids=qids, tokens=tokens, logits=[v.tolist() for v in values],
                                gradients=[v.tolist() for v in parts]))

    logits.register_hook(capture)
    return torch.stack(out)


def replay(host, rows, c, out, start, trace):
    original = learn.task_ce
    check(original is worker.task_ce, "unexpected CE patch")

    def objective(logits, examples):
        return surrogate(logits, examples, c["null_gradient"], trace)

    try:
        with patch.object(learn, "task_ce", objective):
            return learn.train(host, rows, c, out, start)
    finally:
        check(learn.task_ce is original, "CE not restored")


def train(host, rows, c, out, start):
    base = precheck(c)
    check(out.resolve() == out and out.parent == ROOT/"runs" and out.name not in c["parents"]
          and rows == worker.load_rows(PANEL), "training rows or run directory")
    check(not host.model.training and all(not p.requires_grad for p in host.model.parameters()),
          "host not frozen")
    with gzip.open(out/TRACE, "xt", compresslevel=1) as trace:
        result = replay(host, rows, c, out, start, trace)
    count = 8*(result["step"]-result["initial_step"])
    check(result["stream"] == base["stream"] and host.hits == 2*count and not host.writes,
          "stream or cache mismatch")
    with gzip.open(out/TRACE) as h:
        check(sum(1 for _ in h) == count, "gradient coverage")
    return dict(result, null_gradient=c["null_gradient"], gradient_sha256=digest(out/TRACE),
                gradient_questions=3*count)


def measure(question, field, mode, logits, gradient, ce):
    """Independent float64 reconstruction from the saved candidate vectors."""
    ids = [question["option_ids"][a] for a in question["letters"]]
    y, null = question["target"], ids.index("No" if field == "vis" else NONE)
    x, actual = np.array(logits, dtype=float), 24*np.array(gradient, dtype=float)
    check(x.shape == actual.shape == (len(ids),) and np.isfinite(x).all() and
          np.isfinite(actual).all(), "candidate trace")
    shifted = x-x.max()
    weights = np.exp(shifted)
    loss = math.log(weights.sum())-shifted[y]
    check(abs(ce-loss) < 2e-5, "forward CE")
    plain = weights/weights.sum()
    plain[y] -= 1.
    changed = field != "vis" and mode in (("both","positive") if y != null else
                                         ("both","negative","matched_negative"))
    expected, scale = plain.copy(), 1.
    if changed:
        keep = np.arange(len(x)) != null
        q = np.exp(x[keep]-x[keep].max())
        q /= q.sum()
        expected[keep] = -plain[null] / len(q)
        if y != null:
            expected[keep] += q
            expected[y] -= 1.
        if mode == "matched_negative":
            scale = math.sqrt((1+q@q)/(1+1/len(q)))
            expected *= scale
    err = float(np.max(np.abs(expected-actual)))
    check(err < 1e-6, "wrong backward gradient")
    norm, reference = math.hypot(*actual), math.hypot(*plain)
    if not changed or mode == "matched_negative":
        check(abs(norm-reference) < 2e-6, "norm mismatch")
    cosine = float(actual@plain)/(norm*reference) if norm*reference else None
    return dict(changed=changed, error=err, norm=norm, reference=reference, scale=scale,
                shift=math.hypot(*(actual-plain)), cosine=cosine)


def gradients(path, rows, losses, mode, groups):
    with gzip.open(path, "rt") as h:
        for row, line, ce in zip(rows, h, losses, strict=True):
            item = json.loads(line, object_pairs_hook=unique_keys)
            for f, qid, tokens, x, g, loss in zip(worker.SINGLES, item["qids"], item["tokens"],
                                                 item["logits"], item["gradients"], ce, strict=True):
                q = row["questions"][f]
                check(q["question_id"] == qid and tokens == [ord(a)-33 for a in q["letters"]],
                      "wrong question or candidate order")
                groups[f+"_"+row["visibility"]].append(measure(q,f,mode,x,g,loss))


def summarize(group):
    cos = [x["cosine"] for x in group if x["cosine"] is not None]
    return dict(n=len(group), treated=sum(x["changed"] for x in group),
                max_error=max(x["error"] for x in group), cosine_n=len(cos),
                cosine=fmean(cos) if cos else None,
                **{k:fmean(x[k] for x in group) for k in ("norm","reference","scale","shift")})


def audit(job):
    """Check complete worker evidence, including prefixes if the worker resumed."""
    d = ROOT/"runs"/job
    check(d.resolve() == d and d.parent == ROOT/"runs", "training run path")
    cfg = read(d/"config.json")
    base = precheck(cfg)
    arch, mode = cfg["arch"], cfg["null_gradient"]
    rows = fit.training()[PANEL.stem]
    raw, losses, updates, runs, saved, groups = [], [], [], [], {}, defaultdict(list)
    for part in fit.chain(d):
        c = read(part/"config.json")
        check(fit.protocol(c) == fit.protocol(cfg), "protocol drift")
        info, ledger, log = fit.receipt(part, c, part == d)
        src = Path(c["source_dir"])
        key = "lt/null_gradient.py"
        check(read(src/"sha256.json")[key] == digest(src/key) == digest(__file__), "gradient source")
        check(ledger[TRACE]["sha256"] == digest(part/TRACE), "gradient receipt")
        info["files"][TRACE] = ledger[TRACE]["sha256"]
        result = read(part/"result.json")
        start, end = len(updates), result["step"]
        n = (end-start)*8
        check(start < end <= 384 and (end == 384) == (part == d), "step range")
        expect(result, initial_step=start, arch=arch, total_steps=384, trainable=fit.PARAMS[arch],
               complete=part == d, items=3072, stream=base["stream"], teacher_calls=0,
               cache_hits=2*n, cache_writes=0, null_gradient=mode, gradient_questions=3*n,
               gradient_sha256=ledger[TRACE]["sha256"])
        if start:
            resume = read(part/"continuation.json")
            expect(resume, parent=runs[-1]["run"], step=start, model=saved[start]["weights"],
                   checkpoint=saved[start]["file"])
            check(len(resume["checks"]) == 7 and all(resume["checks"].values()), "resume state")
        check(digest(part/"stream.json") == base["stream"], "training order")
        counts, _ = fit.events(part, rows, read(part/"stream.json"), start, end, raw, losses, updates)
        gradients(part/TRACE, rows[start*8:end*8], losses[start*8:end*8], mode, groups)
        expect(result, training_routes=dict(counts))
        check(math.isclose(result["mean_ce"], fmean(u["ce"] for u in updates[start:])), "mean CE")
        saved.update(fit.checkpoints(part, arch, start, end, base["stream"], ledger, log))
        expect(saved[end], weights=result["model_hash"])
        initial, = [json.loads(line) for line in log if line.startswith('{"arch":')]
        expect(initial, arch=arch, trainable=fit.PARAMS[arch], stream=base["stream"], lr=fit.LR,
               initial=saved[start]["weights"], initial_step=start, total=384)
        runs.append(dict(info, step=end, gpu_s=read(part/"exit.json")["seconds"],
                         peak_bytes=result["peak_bytes"]))
    check(state_hash(raw) == base["inputs"] and state_hash(losses[:8]) == base["first_ce"],
          "parent input or first batch CE")
    check(set([0,*STEPS]) <= saved.keys() and len({s["weights"] for s in saved.values()}) ==
          len(saved) and len(updates) == 384, "checkpoint coverage")
    for key in ("weights", "opt", "scheduler"):
        check(saved[0][key] == base["saved"]["0"][key], "initial "+key)
    for step, state in saved.items():
        state["relative_errors"] = fit.verify_norms(state["second"], updates[:step])
    return dict(label=cfg["label"], arch=arch, mode=mode, run=d.name, runs=runs, saved=saved,
                baseline=BASE[arch], training=LOCK, stream=base["stream"], inputs=base["inputs"],
                first_ce=base["first_ce"], steps=len(updates), model_hash=saved[384]["weights"],
                gradients={k:summarize(v) for k,v in groups.items()})
