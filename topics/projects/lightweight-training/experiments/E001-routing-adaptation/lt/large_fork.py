"""DScale5. Continue an audited DScale3-new chain with one locked training suffix."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean
import time

import torch

from . import continuation, fit_training as fit, learn, scale_fork as sf, schedule_train as st
from . import supervision_ledger as sl
from .host import slot_info
from .locks import ROOT, digest
from .score_io import check, unique_keys
from .worker import SINGLES, dump, note, optimizer, put, restore, snapshot, task_ce

FORK, END, N = 672, 1152, 8
SAVES = [768, 864, 960, 1056, 1152]
SUFFIX = {
    "large_replay_3840": "6d532da5e18536667175959ad88f6ff7eb2b3da4bdcdff8473f33eede46cdc70",
    "large_camera_3840": "03b7be413f7c700911e67907a13ab27770c8e0021985f977006ba0768824664b",
    "large_newnormal_3840": "9603b4dd4b6a7912ff22dda2cd33da0d3b88f5b9ecb80d413831569417ce28b9",
}
ARMS = tuple(k.split("_")[1] for k in SUFFIX)
NORMAL = "20c250c64f3dbcdfc6c75caa3218c06cd4375069495899b2cf0862109a8212ed"
ALIGNMENT = "5ad84b166b3ed9bef990d408385275d2ffb9289451a4887490335771a2ab9eae"
PAIRED = "8ff71cdc9bc70c24b4dff0a031873e8b193a34b1bb14083366d5fa86f55af0ec"
PARENT = "scale_new_2304"


def registered_parent(arch):
    check(arch in st.ORIGINAL, "architecture")
    label = "DScale3-new-"+arch
    parent, = fit.registered([label])
    check(parent.resolve() == parent and parent.parent == ROOT/"runs", "parent path")
    old = st.read(parent/"config.json")
    fit.expect(old, label=label, panels=[PARENT], arch=arch, action="train")
    sf.precheck(old)
    info, files, _ = fit.receipt(parent, old, True)
    fit.expect(st.read(parent/"result.json"), step=FORK, total_steps=FORK, complete=True, arch=arch)
    point = parent/"step-00672.pt"
    check(point.resolve() == point and digest(point) == files[point.name]["sha256"], "parent snapshot")
    return parent, dict(large_fork=str(point), large_fork_sha256=files[point.name]["sha256"],
                        large_evidence_sha256=info["evidence"], large_register_sha256=info["register"])


def cache_parents(arm):
    requirements = []
    if arm in ("camera", "newnormal"):
        requirements.append(("camera", 8, "large_camera_3840", SUFFIX["large_camera_3840"]))
    if arm == "newnormal":
        requirements.append(("normals", 2, "large_cache_normal960", NORMAL))
    parents = []
    for kind, count, panel, lock in requirements:
        labels = [f"DScale5-cache-{kind}-{i}" for i in range(count)]
        for i, d in enumerate(fit.registered(labels)):
            c = st.read(d/"config.json")
            fit.expect(c, action="prepare", label=labels[i], start=i, stride=count, stop=None,
                       slots=[0], panels=[panel], manifests={str(ROOT/"manifests"/(panel+".jsonl")): lock},
                       model_revision=fit.REVISION, dataset_revision=fit.REAL, taps=[16], side=448)
            fit.expect(st.read(fit.REGISTER/(d.name+".json")), action="prepare", artifact_uri=str(d),
                       config_hash=digest(d/"config.json"), status="passed")
            fit.expect(st.read(d/"exit.json"), status="passed", rc=0)
            fit.expect(st.read(d/"result.json"), complete=True, processed=480, items=480)
            parents.append(d.name)
    return parents


def protocol(arch, arm, locks):
    return dict(action="train", label=f"DScale5-{arm}-{arch}", arch=arch,
                panels=[f"large_{arm}_3840"], epochs=1, deterministic=True, seed=42, k=64,
                fields=list(SINGLES), objects_per_step=N, lr=fit.LR, routes=list(fit.ROUTES),
                require_cache=True, save_steps=list(SAVES), **locks)


def precheck(c):
    check(__debug__ and c.get("action") == "train" and len(c["panels"]) == 1, "DScale5 training")
    arch, panel = c["arch"], c["panels"][0]
    check(panel in SUFFIX and arch in st.ORIGINAL, "DScale5 architecture or suffix")
    arm = panel.split("_")[1]
    parent, locks = registered_parent(arch)
    path = ROOT/"manifests"/(panel+".jsonl")
    expected = dict(protocol(arch, arm, locks), model_revision=fit.REVISION, dataset_revision=fit.REAL,
                    env_hash=fit.ENV, precision="BF16 host / FP32 adapter", attention="sdpa", side=448,
                    taps=[16], slots=[0], ref_k=[16], start=0, stop=None, stride=1, timeout_seconds=1740,
                    manifests={str(path): SUFFIX[panel]})
    for k in ("commit", "source_dir", "source_hash", "parents", "soft_limit"):
        expected[k] = c[k]
    required = {parent.name, *cache_parents(arm)}
    check(isinstance(c["parents"], list) and required <= set(c["parents"])
          and 0 < c["soft_limit"] <= 1580, "missing parent or soft limit")
    if "resume" in c:
        p = Path(c["resume"])
        check(p.resolve() == p and p.parent.parent == ROOT/"runs" and p.parent.name in c["parents"]
              and p.parent != parent and p.name.startswith("step-") and p.suffix == ".pt", "resume path")
        expected.update(resume=str(p), resume_sha256=digest(p))
    check(st.identical(c, expected), "DScale5 protocol drift")
    check(path.resolve() == path and digest(path) == SUFFIX[panel], "suffix digest")
    return parent


def parent_audit(parent, arch, locks):
    summary, evidence, history, book, _ = sf.audit(parent)
    fit.expect(summary, label="DScale3-new-"+arch, panel=PARENT, arch=arch, steps=288,
               full_steps=FORK, events=2304, questions=6912, measured_changes=288, nonzero_lr=288)
    fit.expect(evidence["full_exposure"], events=5376, objects=5376, images=5376, semantic=16128,
               questions=16128, qids=16128, route_views=5376, refs=120, ref_objects=24)
    fit.expect(evidence["segments"][-1], run=parent.name, evidence=locks["large_evidence_sha256"],
               register=locks["large_register_sha256"])
    fit.expect(evidence["checkpoints"][FORK], candidate=True, run=parent.name,
               file=locks["large_fork_sha256"])
    check(len(history) == FORK and book.summary() == evidence["full_exposure"]
          and evidence["manifest"] == sf.SUFFIX[PARENT], "parent coverage")
    return evidence, history, book


def job(arch, arm, parents=(), resume=None, soft_limit=1580):
    """Unmaterialized dispatch job. Require a registered, fully audited 672-step parent."""
    check(arm in ARMS and 0 < soft_limit <= 1580, "arm or soft limit")
    parent, locks = registered_parent(arch)
    parent_audit(parent, arch, locks)
    ids = list(dict.fromkeys([parent.name, *cache_parents(arm), *parents]))
    c = dict(protocol(arch, arm, locks), parents=ids, soft_limit=soft_limit)
    if resume is not None:
        p = Path(resume)
        check(p.resolve() == p and p.parent.parent == ROOT/"runs", "resume path")
        prev = st.read(p.parent/"config.json")
        precheck(prev)
        fit.receipt(p.parent, prev, False)
        fit.expect(prev, **protocol(arch, arm, locks))
        check(p.name == f"step-{st.read(p.parent/'result.json')['step']:05d}.pt", "resume step")
        c["resume"] = str(p)
        if p.parent.name not in ids:
            ids.append(p.parent.name)
    return c


def alignment(rows, paired=False):
    h = sha256()
    for i, r in enumerate(rows):
        fields = ["category", "visibility", "code", "support_group_ids"]
        menu = ["prompt", "letters", "option_ids"]
        if paired:
            fields += ["camera", "loc", "support_view_ids", "support_sha256s", "supports"]
            menu += ["target", "answer", "semantic_answer"]
        keys = [r[k] for k in fields]
        if paired and r["visibility"] != "normal":
            keys += [r["view_id"], r["group_id"], r["image_sha256"], r["rgb_sha256"]]
        qs = [[r["questions"][f][k] for k in menu] for f in SINGLES]
        h.update(json.dumps([fit.ROUTES[i % 3], keys, qs], sort_keys=True).encode())
    return h.hexdigest()


def identities(panel, rows):
    check(panel in SUFFIX and len(rows) == (END-FORK)*N and alignment(rows) == ALIGNMENT,
          "paired status, product, type, route or menu")
    replay = panel == "large_replay_3840"
    check(replay or alignment(rows, True) == PAIRED, "camera/newnormal drift")
    prefix = sf.manifest(ROOT/"manifests"/(sf.PREFIX+".jsonl"), fit.LOCKS[sf.PREFIX], 3072)
    prefix += sf.manifest(ROOT/"manifests"/(PARENT+".jsonl"), sf.SUFFIX[PARENT], 2304)
    reserved = sf.scale_inventory.holdouts(ROOT/"manifests")
    old = {r["group_id"]: i for i, r in enumerate(prefix)}
    refs = {g for r in prefix for g in r["support_group_ids"]}
    support = {(r["category"], r["camera"]): [r[k] for k in
               ("support_group_ids", "support_view_ids", "support_sha256s", "supports")] for r in prefix}
    groups = {r["group_id"] for r in rows}
    check(len(groups) == len(rows) and len(old) == FORK*N and len(refs) == 48 and len(support) == 120
          and not (groups | old.keys()) & (refs | reserved), "group or support overlap")
    quota = dict(normal=2, visible=4, invisible=2)
    for i in range(0, len(rows), 24):
        for lane in range(3):
            check(Counter(r["visibility"] for r in rows[i+lane:i+24:3]) == quota, "route quota")
    for i, r in enumerate(rows):
        if i % N == 0:
            check(Counter(x["visibility"] for x in rows[i:i+N]) == quota, "update quota")
        check(support[r["category"], r["camera"]] == [r[k] for k in
              ("support_group_ids", "support_view_ids", "support_sha256s", "supports")], "support identity")
        if panel == "large_newnormal_3840" and r["visibility"] == "normal":
            check(r["group_id"] not in old, "new normal")
            continue
        j = old[r["group_id"]]
        source = prefix[j]
        check(i % 3 == j % 3 and all(r[k] == source[k] for k in
              ("category", "code", "visibility", "support_group_ids")), "parent route or status")
        check(r == source if replay else r["camera"] != source["camera"], "image relation")
    return dict(shared_objects=len(groups & old.keys()), supports=len(refs), excluded=len(reserved),
                suffix=SUFFIX[panel], prefix=[fit.LOCKS[sf.PREFIX], sf.SUFFIX[PARENT]],
                alignment=ALIGNMENT, paired=None if replay else PAIRED)


def prepare(c, rows):
    parent = precheck(c)
    panel, = c["panels"]
    locked = sf.manifest(Path(next(iter(c["manifests"]))), SUFFIX[panel], (END-FORK)*N)
    check(st.identical(rows, locked), "worker rows")
    identity = identities(panel, rows)
    evidence, history, book = parent_audit(parent, c["arch"], c)
    files = st.read(parent/"evidence.json")
    state = st.checkpoint(parent, files, FORK)
    with torch.device("meta"):
        shapes = {k: v.shape for k, v in learn.Adapter(c["arch"]).state_dict().items()}
    info = fit.snapshot(state, c["arch"], FORK, evidence["stream"], shapes)
    fit.verify_norms(info["second"], history)
    check(info["weights"] == evidence["checkpoints"][FORK]["model"], "parent weights")
    ids = st.read(parent/"fork.json")["token_ids"]
    origin = dict(parent=parent.name, step=FORK, checkpoint=c["large_fork_sha256"], token_ids=ids,
                  stream=state["stream"], segments=evidence["segments"], prefix=evidence["prefix"],
                  actual=book.summary(), **info)
    order = st.read(parent/"stream.json") + learn.stream(rows, c)
    check(len(order) == END*N, "extended stream")
    return state, order, dict(origin=origin, identity=identity, panel=panel), history, book


def replay_inputs(origin):
    seen = {}
    for name in [origin["prefix"]["parent"], *[s["run"] for s in origin["segments"]]]:
        seen.update(sf.replay_inputs(ROOT/"runs"/name))
    check(len(seen) == FORK*N, "incomplete replay input history")
    return seen


def exposure(d, rows, order, lo, hi, ids, *, total=None, own=None, history=None, reference=None):
    """Audit an absolute step interval with suffix-local row numbers and SL1 definitions."""
    part = sl.Exposure()
    routes = Counter()
    with gzip.open(d/"inputs.jsonl.gz","rt") as data, gzip.open(d/"candidates.jsonl.gz","rt") as menu, \
            (d/"updates.jsonl").open() as updates:
        for step in range(lo+1, hi+1):
            losses = []
            for j in range((step-1)*N,step*N):
                item = json.loads(next(data),object_pairs_hook=unique_keys)
                expected = order[j]
                row = rows[j-FORK*N]
                check(expected == fit.presentation(row, j-FORK*N, 0, fit.ROUTES[j%3]), "absolute order")
                value, ce = fit.observed(item,expected,step-1)
                if reference is not None:
                    check(value == reference[item["view_id"]], "historical routed input drift")
                check(json.loads(next(menu),object_pairs_hook=unique_keys) ==
                      sf.candidate_record(expected,row,ids), "candidate drift")
                part.observe(row,item)
                if own is not None:
                    own.observe(row,item)
                if total is not None:
                    total.observe(row,item)
                routes[item["route"]] += 1
                losses.append(fmean(ce))
            u = json.loads(next(updates),object_pairs_hook=unique_keys)
            sl.update(u, step, fit.LR, losses, True)
            if history is not None:
                history.append(dict(run=d.name, **u))
            if step in SAVES or step == hi:
                for book in (own,total):
                    if book is not None:
                        book.prefixes[step] = book.summary()
        check(not data.readline() and not menu.readline() and not updates.readline(), "extra training evidence")
    return dict(part.summary(), routes_count=dict(routes), candidates_sha256=digest(d/"candidates.jsonl.gz"))


def train(host, rows, c, out, start):
    check(__debug__ and out.parent == ROOT/"runs" and out.resolve() == out
          and out.name not in c["parents"] and not (out/"stream.json").exists(), "new worker only")
    check(not host.model.training and all(not p.requires_grad for p in host.model.parameters()),
          "frozen host required")
    state, order, fork, _, _ = prepare(c, rows)
    put(out, "stream.json", order)
    sid = digest(out/"stream.json")
    origin = state["weights"]
    ids = []
    for letter in "ABCDEFGHI":
        token, = host.text.tok.encode(letter, add_special_tokens=False)
        ids.append(token)
    check(ids == fork["origin"]["token_ids"] and len(set(ids)) == 9, "parent letter tokens")
    reference = (replay_inputs(fork["origin"])
                 if fork["panel"] == "large_replay_3840" else None)
    m = learn.frozen_init(c, host).train()
    check(all(p.dtype == torch.float32 and p.requires_grad for p in m.parameters()), "adapter precision")
    opt, sched = optimizer(m, c["lr"])
    if c.get("resume"):
        path = Path(c["resume"])
        previous = st.read(path.parent/"config.json")
        check(continuation.protocol(previous) == continuation.protocol(c)
              and digest(path) == c["resume_sha256"], "resume lock")
        fit.expect(st.read(path.parent/"fork.json"), **fork, token_ids=ids, stream=sid)
        _, ledger, _ = fit.receipt(path.parent, previous, False)
        for name in ("fork.json", "fork_delta.json", "candidates.jsonl.gz", path.name):
            check(ledger[name]["sha256"] == digest(path.parent/name), "resume evidence "+name)
        state = st.checkpoint(path.parent, ledger, st.read(path.parent/"result.json")["step"])
        check(path.name == f"step-{state['step']:05d}.pt", "resume name")
        lo = st.read(path.parent/"result.json")["initial_step"]
        segment = exposure(path.parent, rows, order, lo, state["step"], ids, reference=reference)
        fit.expect(st.read(path.parent/"fork_delta.json"), segment=segment)
        check(FORK < state["step"] < END and state["stream"] == sid, "wrong continuation step")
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
         total=END, lr=fit.LR, panel=fork["panel"])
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
                menu = sf.candidate_record(item,row,ids)
                check([p[2] for p,q in examples] == [v["ids"] for v in menu["candidates"]], "packed options")
                logits = host.logits([p for p,q in examples])
                ce = task_ce(logits, examples)
                loss = ce.mean()
                (loss/N).backward()
                losses.append(float(ce.detach().mean()))
                seen[item["route"]] += 1
                event = dict(**item, step=step-1, lengths=[len(p[0]) for p,q in examples],
                             ce=ce.detach().tolist(), slots=slot_info(slots))
                if reference is not None:
                    value, _ = fit.observed(event,item,step-1)
                    check(value == reference[item["view_id"]], "historical routed input drift")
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
    segment = exposure(out, rows, order, first, step, ids)
    check(actual["routes"] == dict(seen) == segment["routes_count"], "route counts")
    put(out, "fork_delta.json", dict(checkpoint=c["large_fork_sha256"], saved=saves,
                                     actual=actual, segment=segment))
    return dict(complete=step == END, step=step, initial_step=first, total_steps=END,
                trainable=trainable, arch=m.name, model_hash=learn.model_hash(m), stream=sid,
                optimizer_s=optimizer_s, training_routes=dict(seen), frozen=True,
                mean_ce=fmean(v["ce"] for v in history), teacher_calls=0,
                fork_step=FORK, suffix_events=actual["events"], replay_verified=reference is not None)


def verify_exposure(panel, book, own):
    for step in SAVES:
        n = (step-FORK)*N
        images = FORK*N if panel == "large_replay_3840" else step*N
        objects = FORK*N + (n//4 if panel == "large_newnormal_3840" else 0)
        for current, count, groups, photos in ((book, step*N, objects, images), (own, n, n, n)):
            fit.expect(current.prefixes[step], events=count, questions=3*count, objects=groups, images=photos,
                       rgb=photos, cameras=photos, pairs=photos, query_inputs=photos, visual_inputs=photos,
                       route_views=photos, routed_inputs=photos, qids=3*photos, semantic=3*photos,
                       query_tokens=3*64*count, ref_tokens=3*16*count,
                       routes=json.dumps({r+"@64":count//3 for r in fit.ROUTES}, sort_keys=True))
    fit.expect(book.summary(), refs=120, ref_files=120, ref_objects=24)
    check(book.prefixes[END] == book.summary() and own.prefixes[END] == own.summary(), "final ledger")


def audit(job):
    """CPU after registration. Same five outputs as SL1 audit, restricted to this training chain."""
    segments, models, history, parts = [], {}, [], []
    d = Path(job)
    while True:
        check(d.resolve() == d and d.parent == ROOT/"runs" and d not in parts, "invalid continuation")
        c = st.read(d/"config.json")
        precheck(c)
        parts.append(d)
        if not c.get("resume"):
            break
        d = Path(c["resume"]).parent
    panel, = c["panels"]
    rows = sf.manifest(Path(next(iter(c["manifests"]))), SUFFIX[panel], (END-FORK)*N)
    state, order, fork, history, book = prepare(c,rows)
    reference = replay_inputs(fork["origin"]) if panel == "large_replay_3840" else None
    own = sl.Exposure()
    rates = [fit.LR]*END
    prior = fork["origin"]["weights"]
    protocol = continuation.protocol(c)
    ids = fork["origin"]["token_ids"]
    for d in reversed(parts):
        c = st.read(d/"config.json")
        r = st.read(d/"result.json")
        lo,hi = r["initial_step"],r["step"]
        check(continuation.protocol(c) == protocol and len(history) == lo < hi <= END
              and (d == parts[0]) == r["complete"] == (hi == END), "inconsistent chain")
        info, files, log = fit.receipt(d,c,r["complete"])
        src = Path(c["source_dir"])
        source = st.read(src/"sha256.json")
        for name in ("lt/large_fork.py", "lt/scale_fork.py", "lt/schedule_train.py",
                     "lt/continuation.py", "lt/supervision_ledger.py", "lt/fit_training.py"):
            check(source[name] == digest(src/name), "source hash "+name)
        for name in ("fork.json","fork_delta.json","candidates.jsonl.gz"):
            check(files[name]["sha256"] == digest(d/name), "evidence "+name)
            info["files"][name] = files[name]["sha256"]
        sid = files["stream.json"]["sha256"]
        fit.expect(r, stream=sid, teacher_calls=0, frozen=True, items=len(rows), fork_step=FORK,
                   total_steps=END, suffix_events=(hi-lo)*N, cache_hits=(hi-lo)*N*2, cache_writes=0,
                   trainable=fit.PARAMS[c["arch"]], arch=c["arch"], replay_verified=panel=="large_replay_3840")
        check(st.read(d/"stream.json") == order, "extension stream")
        meta = st.read(d/"fork.json")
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
        segment = exposure(d,rows,order,lo,hi,ids,total=book,own=own,history=history,reference=reference)
        check(segment["routes_count"] == r["training_routes"] == actual["routes"], "training routes")
        fit.expect(delta, checkpoint=c["large_fork_sha256"], actual=actual, segment=segment)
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
    verify_exposure(panel, book, own)
    fresh = history[FORK:]
    sums = {k:sum(r[k] for r in segments) for k in
            ("optimizer_s","wall_s","gpu_s","cache_hits","cache_misses","cache_writes")}
    summary = dict(label=c["label"], panel=panel, arch=c["arch"], trainable=r["trainable"],
                   lr=fit.LR, schedule="constant", **own.summary(), steps=len(fresh),
                   nonzero_lr=sum(v["lr"]>0 for v in fresh), measured_changes=sum(v["update_norm"]>0 for v in fresh),
                   step_s=sum(v["seconds"] for v in fresh), **sums, peak_bytes=max(v["peak_bytes"] for v in segments),
                   full_steps=len(history), full_nonzero_lr=sum(v["lr"]>0 for v in history),
                   full_step_s=sum(v["seconds"] for v in history), full_gpu_s=None)
    evidence = dict(segments=segments, checkpoints=models, prefix=fork["origin"], identity=fork["identity"],
                    full_exposure=book.summary(), prefixes=book.prefixes, manifest=SUFFIX[panel], stream=sid)
    return summary,evidence,history,book,own


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--arch", choices=st.ORIGINAL)
    plan.add_argument("--arm", choices=ARMS)
    plan.add_argument("--parent", action="append", default=[])
    plan.add_argument("--resume")
    plan.add_argument("--soft-limit", type=int, default=1580)
    commands.add_parser("audit").add_argument("run", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        if args.resume and not (args.arch and args.arm):
            parser.error("--resume requires --arch and --arm")
        jobs = [job(a, mode, args.parent, args.resume, args.soft_limit)
                for a in ([args.arch] if args.arch else st.ORIGINAL)
                for mode in ([args.arm] if args.arm else ARMS)]
        result = dict(batch="DScale5", jobs=jobs)
    else:
        summary, evidence, *_ = audit(args.run)
        result = dict(summary=summary, evidence=evidence)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
