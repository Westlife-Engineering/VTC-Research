"""DScale4. Four one-factor suffixes paired to the DScale3 replay, training only."""
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean
import time

import torch

from . import continuation, fit_training as fit, learn, scale_fork as sf, schedule_train as st
from . import supervision_ledger as sl, view_diversity as vd
from .host import slot_info
from .locks import ROOT, digest
from .score_io import check, unique_keys
from .worker import SINGLES, dump, note, optimizer, put, restore, snapshot, task_ce

FORK, END, N, SAVES = sf.FORK, sf.END, sf.N, sf.SAVES
PANEL = "scale_replay_2304"
REF_VIEWS, REF_OBJECTS = 120, 24
OPTION_COUNTS = (2264,2304,2304)
ARMS = ("route_plus", "route_minus", "support2", "options")
MENU = "976927cb66a3cf275bf9b13cd5b6c8a273f13e03a5efe5550406b3d45d211743"
SUPPORT = "e79251e002a5d3b1d61e4a25b754cbb56226bc40f7777033dd87431df3523b88"


def precheck(c):
    """Reject unapproved configurations before opening any worker-supplied file."""
    return _precheck(c, "DScale4", "view", ARMS, vd.settings)


def _precheck(c, batch, family, arms, settings):
    arm, arch = c.get(family+"_arm"), c.get("arch")
    check(__debug__ and arm in arms and arch in st.ORIGINAL and c.get("action") == "train",
          batch+" arm, architecture or action")
    parent, old, files = sf.locked_parent(arch)
    path = ROOT/"manifests"/(PANEL+".jsonl")
    expected = dict(old, label=f"{batch}-{arm}-{arch}", epochs=1, require_cache=True,
                    panels=[PANEL], manifests={str(path):vd.REPLAY}, save_steps=SAVES,
                    **settings(arm))
    expected.update({family+"_arm":arm, family+"_fork":str(parent/"step-00384.pt"),
                     family+"_fork_sha256":files["step-00384.pt"]["sha256"]})
    for key in ("commit", "source_hash", "source_dir", "parents", "soft_limit"):
        expected[key] = c[key]
    check(isinstance(c["parents"],list) and parent.name in c["parents"] and
          0 < c["soft_limit"] <= 1580 and c["timeout_seconds"] == 1740, "parent or limits")
    if "resume" in c:
        p = Path(c["resume"])
        check(p.resolve() == p and p.parent.parent == ROOT/"runs" and p.parent.name in c["parents"]
              and p.parent != parent and p.name.startswith("step-") and p.suffix == ".pt", "resume path")
        expected.update(resume=str(p), resume_sha256=c["resume_sha256"])
    check(st.identical(c, expected), batch+" training protocol")
    check(path.resolve() == path and digest(path) == sf.SUFFIX[PANEL] == vd.REPLAY, "replay lock")
    return parent, old, files


def prepare(c, rows):
    locks = {arm:MENU if arm == "options" else vd.REPLAY for arm in ARMS}
    return _prepare(c, rows, precheck(c), c["view_arm"], vd.transform, locks, vd.settings, vd.presentation)


def _prepare(c, rows, parent_info, arm, transform, locks, settings, presentation):
    parent, old, files = parent_info
    # Both inputs are locked train files. Every suffix row must be its exact parent row.
    locked = vd.paired_train(ROOT)
    check(st.identical(rows,locked) and sf.alignment(rows) == sf.ALIGNMENT, "worker rows or alignment")
    prefix = sf.manifest(ROOT/"manifests"/(sf.PREFIX+".jsonl"), vd.PREFIX, FORK*N)
    check(vd.rows_hash(vd.minimal_support(rows)) == SUPPORT, "support mapping")
    suffix = transform(rows, arm)
    content = vd.rows_hash(suffix)
    check(content == locks[arm], "transformed row lock")
    state, order, origin = sf.ancestor(parent, old, files, prefix)
    extra = learn.stream(suffix,c)
    check(extra == [presentation(r,i,arm) for i,r in enumerate(suffix)], "suffix order")
    identity = dict(prefix=vd.PREFIX, suffix=vd.REPLAY, alignment=sf.ALIGNMENT, transformed=content,
                    shared_objects=len(rows), support_map=SUPPORT, arm=arm, **settings(arm))
    return state, order+extra, dict(origin=origin, identity=identity, panel=PANEL), suffix


def parent_inputs(parent):
    with gzip.open(parent/"inputs.jsonl.gz","rt") as f:
        records = {e["view_id"]: e for e in (json.loads(line,object_pairs_hook=unique_keys) for line in f)}
    check(len(records) == FORK*N, "parent input coverage")
    return records


def compare_views(arm, event, prior):
    """Check actual routed slots against this photograph's own pre-fork observation."""
    route = event["route"]
    ref, query = event["slots"]
    ref0, query0 = prior["slots"]
    moved = query["feature_sha256"] != query0["feature_sha256"]
    shifted = arm in ("route_plus", "route_minus")
    support = arm == "support2"
    check(event["qids"] == prior["qids"] and event["view_id"] == prior["view_id"]
          and prior["route"] == vd.ROUTES[event["i"]%3] and (route != prior["route"]) == shifted
          and (event["supports"] != prior["supports"]) == support, "parent pairing")
    check((ref["feature_sha256"] != ref0["feature_sha256"]) == support and
          (support or ref == ref0), "reference input drift")
    if shifted:
        check(moved, "unchanged query after route shift")
    elif not support or route != "global":
        check(query == query0, "unexpected query drift")
    if arm != "options":
        check(event["lengths"] == prior["lengths"], "unchanged question lengths")
    return dict(changed_queries=int(moved), changed_refs=int(support), changed_routes=int(shifted),
                changed_global_queries=int(route == "global" and moved))


def selected(row, item):
    """SL1 Exposure expects the active support at position zero. Only project its audit input."""
    idx = row["support_view_ids"].index(item["supports"][0])
    return dict(row, **{k:[row[k][idx]] for k in
                        ("supports","support_view_ids","support_group_ids","support_sha256s")})


@dataclass(frozen=True)
class Replay:
    """Only the two locked replay protocols supply these hooks. No worker config selects them."""
    family: str
    precheck: Callable
    prepare: Callable
    presentation: Callable
    candidate_record: Callable
    compare_views: Callable
    targets: Callable
    ledger: Callable
    complete: Callable
    sources: tuple = ()


def _targets(changes, arm, source, record):
    for f,q in zip(SINGLES,record["candidates"],strict=True):
        old = source["questions"][f]
        changed = q["target"] != old["target"]
        check(q["options"][q["target"]] == old["semantic_answer"] and
              changed == (q["prompt_sha256"] != sha256(old["prompt"].encode()).hexdigest())
              and (not changed or arm == "options"), "target drift")
        changes["changed_"+f] += int(changed)


def _complete(arm, rows, changes, book, own):
    banks = 2 if arm=="support2" else 1
    fit.expect(own.summary(), events=len(rows), questions=3*len(rows), refs=REF_VIEWS,
               ref_objects=REF_OBJECTS, ref_files=REF_VIEWS, query_tokens=3*64*len(rows),
               ref_tokens=3*16*len(rows))
    fit.expect(book.summary(), refs=banks*REF_VIEWS, ref_objects=banks*REF_OBJECTS,
               ref_files=banks*REF_VIEWS, images=FORK*N, qids=3*FORK*N)
    check(tuple(changes["changed_"+f] for f in SINGLES) ==
          (OPTION_COUNTS if arm=="options" else (0,0,0)), "changed targets")


def _view():
    return Replay("view", precheck, prepare, vd.presentation, sf.candidate_record,
                  compare_views, _targets, sl.Exposure, _complete)


def exposure(*args, **kwargs):
    return _exposure(_view(), *args, **kwargs)


def _exposure(spec, d, source, rows, order, lo, hi, ids, arm, prior, *, total=None, own=None, history=None):
    """Reconstruct all consumed targets, support identities and changes against the prefix."""
    book = spec.ledger()
    changes, routes = Counter(), Counter()
    with gzip.open(d/"inputs.jsonl.gz","rt") as data, gzip.open(d/"candidates.jsonl.gz","rt") as menu, \
            (d/"updates.jsonl").open() as updates:
        for step in range(lo+1,hi+1):
            losses = []
            for j in range((step-1)*N,step*N):
                i = j - FORK*N
                row = rows[i]
                item = json.loads(next(data),object_pairs_hook=unique_keys)
                expected = spec.presentation(row,i,arm)
                check(order[j] == expected, "absolute order")
                _, ce = fit.observed(item,expected,step-1)
                record = json.loads(next(menu),object_pairs_hook=unique_keys)
                check(record == spec.candidate_record(expected,row,ids), "candidate drift")
                changes.update(spec.compare_views(arm,item,prior[item["view_id"]]))
                spec.targets(changes,arm,source[i],record)
                active = selected(row,item)
                for ledger in (book,own,total):
                    if ledger is not None:
                        ledger.observe(active,item)
                routes[item["route"]] += 1
                losses.append(fmean(ce))
            u = json.loads(next(updates),object_pairs_hook=unique_keys)
            sl.update(u,step,fit.LR,losses,True)
            if history is not None:
                history.append(dict(run=d.name,**u))
            if step in SAVES or step == hi:
                for ledger in (own,total):
                    if ledger is not None:
                        ledger.prefixes[step] = ledger.summary()
        check(not data.readline() and not menu.readline() and not updates.readline(), "extra training evidence")
    return dict(book.summary(), routes_count=dict(routes), changes=dict(changes),
                candidates_sha256=digest(d/"candidates.jsonl.gz"))


# Keep the DScale3 update and save order. A distinct worker is required here because
# that worker binds both the exact replay stream and every original routed input.
def train(host, rows, c, out, start):
    return _train(_view(), host, rows, c, out, start)


def _train(spec, host, rows, c, out, start):
    check(__debug__ and out.parent == ROOT/"runs" and out.resolve() == out
          and out.name not in c["parents"] and not (out/"stream.json").exists(), "new worker only")
    check(not host.model.training and all(not p.requires_grad for p in host.model.parameters()),
          "frozen host required")
    source = rows
    state, order, fork, rows = spec.prepare(c, source)
    arm = c[spec.family+"_arm"]
    put(out, "stream.json", order)
    sid = digest(out/"stream.json")
    origin = state["weights"]
    ids = []
    for letter in "ABCDEFGHI":
        token, = host.text.tok.encode(letter, add_special_tokens=False)
        ids.append(token)
    check(len(set(ids)) == len(ids), "letter tokens")
    prior = parent_inputs(Path(c[spec.family+"_fork"]).parent)
    m = learn.frozen_init(c, host).train()
    check(all(p.dtype == torch.float32 and p.requires_grad for p in m.parameters()), "adapter precision")
    opt, sched = optimizer(m, c["lr"])
    if c.get("resume"):
        path = Path(c["resume"])
        previous = st.read(path.parent/"config.json")
        check(continuation.protocol(previous) == continuation.protocol(c)
              and digest(path) == c["resume_sha256"], "resume lock")
        fit.expect(st.read(path.parent/"fork.json"), **fork, token_ids=ids, stream=sid)
        state = torch.load(path, map_location="cpu", weights_only=False)
        check(FORK < state["step"] < END and state["stream"] == sid, "wrong continuation step")
        prev = st.read(path.parent/"result.json")
        segment = _exposure(spec, path.parent,source,rows,order,prev["initial_step"],state["step"],ids,arm,prior)
        fit.expect(st.read(path.parent/"fork_delta.json"),segment=segment)
    first = state["step"]
    restore(state, m, opt, sched)
    if c.get("resume"):
        continuation.verify(c, out, state, m, opt, sched, order, sid)
    # The historical checkpoint binds the parent stream. Only NEW saves bind the extension.
    loaded = snapshot(m, opt, sched, first, state["stream"])
    checks = {k:st.identical(loaded[k],v) for k,v in state.items()}
    check(set(loaded) == set(state) and all(checks.values()) and sched.last_epoch == first
          and opt.param_groups[0]["lr"] == sched.get_last_lr()[0] == fit.LR, "incomplete restore")
    initial = learn.model_hash(m)
    check(first != FORK or initial == fork["origin"]["weights"], "fork weights")
    del loaded, state
    trainable = sum(p.numel() for p in m.parameters())
    put(out, "fork.json", dict(**fork, stream=sid, checks=checks, initial_step=first,
                               initial=initial, token_ids=ids, candidates=SAVES, lr=fit.LR))
    note(arch=m.name, trainable=trainable, stream=sid, initial=initial, initial_step=first,
         total=END, lr=fit.LR, panel=fork["panel"], **{spec.family+"_arm":arm})
    versions = [p._version for p in host.model.parameters()]
    begin = time.monotonic()
    history, seen, saves = [], Counter(), []
    with (out/"updates.jsonl").open("x") as log, gzip.open(out/"inputs.jsonl.gz","xt",compresslevel=1) as audit, \
            gzip.open(out/"candidates.jsonl.gz","xt",compresslevel=1) as menus:
        for step in range(first+1, END+1):
            t0 = time.monotonic()
            opt.zero_grad(set_to_none=True)
            losses = []
            for item in order[(step-1)*N:step*N]:
                row = rows[item["i"]]
                routes = host.images(row, c["slots"], must_hit=True)
                slots = learn.inputs(routes, item["route"], item["k"], c, m)
                examples = [(host.pack(slots, q, m), q) for q in (row["questions"][f] for f in SINGLES)]
                menu = spec.candidate_record(item,row,ids)
                check([p[2] for p,q in examples] == [v["ids"] for v in menu["candidates"]], "packed options")
                logits = host.logits([p for p,q in examples])
                ce = task_ce(logits, examples)
                loss = ce.mean()
                (loss/N).backward()
                losses.append(float(ce.detach().mean()))
                seen[item["route"]] += 1
                event = dict(**item, step=step-1, lengths=[len(p[0]) for p,q in examples],
                             ce=ce.detach().tolist(), slots=slot_info(slots))
                spec.compare_views(arm,event,prior[item["view_id"]])
                dump(audit, event)
                dump(menus, menu)
                del loss, ce, logits, examples
            check(all(p.grad is None for p in host.model.parameters()), "host gradient")
            check(opt.param_groups[0]["lr"] == fit.LR, "rate drift")
            update = st.apply_update(m, opt, sched, step, fit.LR)
            torch.cuda.synchronize()
            stats = dict(step=step, ce=fmean(losses), **update, seconds=time.monotonic()-t0,
                         peak=torch.cuda.max_memory_allocated(), elapsed=time.monotonic()-start)
            dump(log, stats)
            history.append(stats)
            if step == first+1 or step%4 == 0:
                note(**stats)
                log.flush()
            stop = step == END or time.monotonic()-start >= c["soft_limit"]-30
            if stop or step in SAVES:
                st.save(out, m, opt, sched, step, sid)
                path = out/f"step-{step:05d}.pt"
                saves.append(dict(step=step, file=path.name, sha256=digest(path), model=learn.model_hash(m),
                                  candidate=step in SAVES, **sf.displacement(m,origin)))
            if stop:
                break
    optimizer_s = time.monotonic()-begin
    check(versions == [p._version for p in host.model.parameters()] and not host.writes
          and host.hits == 2*(step-first)*N, "frozen host or cache")
    check(all(torch.isfinite(p).all() for p in m.parameters()), "nonfinite weights")
    actual = continuation.inputs(out,c,order,first,step)
    segment = _exposure(spec, out, source, rows, order, first, step, ids, arm, prior)
    check(actual["routes"] == dict(seen) == segment["routes_count"], "route counts")
    put(out, "fork_delta.json", dict(checkpoint=c[spec.family+"_fork_sha256"], saved=saves,
                                     actual=actual, segment=segment))
    return dict(complete=step == END, step=step, initial_step=first, total_steps=END,
                trainable=trainable, arch=m.name, model_hash=learn.model_hash(m), stream=sid,
                optimizer_s=optimizer_s, training_routes=dict(seen), frozen=True,
                mean_ce=fmean(v["ce"] for v in history), teacher_calls=0,
                fork_step=FORK, suffix_events=actual["events"], **{spec.family+"_arm":arm}, changes=segment["changes"])


def audit(job):
    """CPU after registration. Same five outputs as SL1 audit, restricted to this training chain."""
    return _audit(_view(), job)


def _audit(spec, job):
    segments, models, history, parts = [], {}, [], []
    d = Path(job)
    while True:
        check(d.resolve() == d and d.parent == ROOT/"runs" and d not in parts, "invalid continuation")
        c = st.read(d/"config.json")
        parent, old, _ = spec.precheck(c)
        parts.append(d)
        if not c.get("resume"):
            break
        d = Path(c["resume"]).parent
    panel, = c["panels"]
    arm = c[spec.family+"_arm"]
    original = sf.manifest(Path(next(iter(c["manifests"]))), vd.REPLAY, (END-FORK)*N)
    state, order, fork, rows = spec.prepare(c,original)
    records = parent_inputs(parent)
    changes = Counter()
    book, own = spec.ledger(), spec.ledger()
    rates = [fit.LR]*END
    sl.process(parent,old,order,0,FORK,rates,history,book,None)
    prior = fork["origin"]["weights"]
    protocol = continuation.protocol(c)
    ids = None
    for d in reversed(parts):
        c = st.read(d/"config.json")
        r = st.read(d/"result.json")
        lo,hi = r["initial_step"],r["step"]
        check(continuation.protocol(c) == protocol and len(history) == lo < hi <= END
              and (d == parts[0]) == r["complete"] == (hi == END), "inconsistent chain")
        info, files, log = fit.receipt(d,c,r["complete"])
        src = Path(c["source_dir"])
        source = st.read(src/"sha256.json")
        for name in ("lt/view_fork.py", "lt/view_diversity.py", "lt/scale_fork.py", "lt/schedule_train.py",
                     "lt/continuation.py", "lt/supervision_ledger.py", "lt/data_build.py", *spec.sources):
            check(source[name] == digest(src/name), "source hash "+name)
        for name in ("fork.json","fork_delta.json","candidates.jsonl.gz"):
            check(files[name]["sha256"] == digest(d/name), "evidence "+name)
            info["files"][name] = files[name]["sha256"]
        sid = files["stream.json"]["sha256"]
        fit.expect(r, stream=sid, teacher_calls=0, frozen=True, items=len(rows), fork_step=FORK,
                   total_steps=END, suffix_events=(hi-lo)*N, cache_hits=(hi-lo)*N*2, cache_writes=0,
                   trainable=fit.PARAMS[c["arch"]], arch=c["arch"], **{spec.family+"_arm":arm})
        check(st.read(d/"stream.json") == order, "extension stream")
        meta = st.read(d/"fork.json")
        ids = meta["token_ids"] if ids is None else ids
        check(len(ids) == len(set(ids)) == 9, "letter coverage")
        fit.expect(meta, **fork, initial=prior, initial_step=lo, stream=sid, candidates=SAVES, lr=fit.LR,
                   token_ids=ids, checks=dict.fromkeys(state,True))
        if segments:
            fit.expect(st.read(d/"continuation.json"), parent=segments[-1]["run"], model=prior,
                       step=lo, checkpoint=models[lo]["file"], checks={k:True for k in
                       ("weights","opt","scheduler","random","numpy","torch","gpu")})
            check(c["resume_sha256"] == models[lo]["file"] and
                  Path(c["resume"]).name == f"step-{lo:05d}.pt", "continuation checkpoint")
        actual = continuation.inputs(d,c,order,lo,hi)
        delta = st.read(d/"fork_delta.json")
        segment = _exposure(spec, d,original,rows,order,lo,hi,ids,arm,records,total=book,own=own,history=history)
        fit.expect(r,changes=segment["changes"])
        changes.update(segment["changes"])
        check(segment["routes_count"] == r["training_routes"] == actual["routes"], "training routes")
        fit.expect(delta, checkpoint=c[spec.family+"_fork_sha256"], actual=actual, segment=segment)
        saved = sl.saved(d,files,r,log,history,rates,None)
        check(set(saved) == {hi} | {step for step in SAVES if lo < step <= hi}, "save coverage")
        for record,step in zip(delta["saved"],sorted(saved),strict=True):
            name = f"step-{step:05d}.pt"
            fit.expect(record,step=step,file=name,model=saved[step]["model"],sha256=saved[step]["file"],
                       candidate=step in SAVES)
            weights = torch.load(d/name,map_location="cpu",weights_only=False)["weights"]
            for k,p in weights.items():
                distance = float((p.double()-state["weights"][k].double()).norm())
                check(math.isclose(distance,record["displacement"][k]), "checkpoint displacement")
            check(math.isclose(record["norm"],math.hypot(*record["displacement"].values())),
                  "total displacement")
            saved[step].update(norm=record["norm"], candidate=record["candidate"], run=d.name)
        models.update(saved)
        prior = r["model_hash"]
        gpu_s = st.read(d/"exit.json")["seconds"]
        check(0 < sum(u["seconds"] for u in history[lo:]) <= r["optimizer_s"] < r["wall_s"] < gpu_s < 1740,
              "time boundary")
        info.update(first=lo+1,last=hi,gpu_s=gpu_s,cache_misses=0,**{k:r[k] for k in
                    ("optimizer_s","wall_s","cache_hits","cache_writes","peak_bytes")})
        segments.append(info)
    fresh = history[FORK:]
    sums = {k:sum(r[k] for r in segments) for k in
            ("optimizer_s","wall_s","gpu_s","cache_hits","cache_misses","cache_writes")}
    if hi == END:
        spec.complete(arm, rows, changes, book, own)
    summary = dict(label=c["label"], panel=panel, arch=c["arch"], trainable=r["trainable"],
                   **{spec.family+"_arm":arm}, **changes,
                   lr=fit.LR, schedule="constant", **own.summary(), steps=len(fresh),
                   nonzero_lr=sum(v["lr"]>0 for v in fresh), measured_changes=sum(v["update_norm"]>0 for v in fresh),
                   step_s=sum(v["seconds"] for v in fresh), **sums, peak_bytes=max(v["peak_bytes"] for v in segments),
                   full_steps=len(history), full_nonzero_lr=sum(v["lr"]>0 for v in history),
                   full_step_s=sum(v["seconds"] for v in history), full_gpu_s=None)
    evidence = dict(segments=segments, checkpoints=models, prefix=fork["origin"], identity=fork["identity"],
                    full_exposure=book.summary(), prefixes=book.prefixes, manifest=vd.REPLAY, stream=sid)
    return summary,evidence,history,book,own
