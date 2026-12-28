"""DScale3. Read-only A2/A6 step 384, then one locked 288-update training suffix."""
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean
import time

import torch

from . import continuation, fit_training as fit, learn, scale_inventory, schedule_train as st
from . import supervision_ledger as sl
from .host import slot_info
from .locks import ROOT, digest
from .score_io import check, load_manifest, unique_keys
from .worker import SINGLES, dump, note, optimizer, put, restore, snapshot, task_ce

PREFIX = "a2_original_3072"
SUFFIX = {
    "scale_new_2304": "d5696f8f64b635c4aff9b0178cff3c516cd607a665d2842abcbff7935dc595b1",
    "scale_replay_2304": "cd73ab2a6cc753b001183fc8e5f1e64d0c1a34961a7efea594ed2b0d2c092573",
    "scale_camera_2304": "d0e8b55427f6193e30f5d54b664ff322386a2dd48ef012a5cf38c6e5d73e0e67",
}
ALIGNMENT = "a5794e0fef470cd4984d592e48125ee96cf858f6bcd945068a484243af50583b"
FORK, END, N = 384, 672, 8
SAVES = [480, 576, 672]


def locked_parent(arch):
    name, index = st.ORIGINAL[arch]
    parent = ROOT/"runs"/name
    check(parent.resolve() == parent and digest(parent/"evidence.json") == index, "parent evidence")
    files = st.read(parent/"evidence.json")
    for f in ("config.json", "request.json", "result.json", "exit.json", "stream.json",
              "updates.jsonl", "inputs.jsonl.gz", "step-00384.pt"):
        path = parent/f
        check(not path.is_symlink() and digest(path) == files[f]["sha256"], "parent "+f)
    old = st.read(parent/"config.json")
    fit.config(old, "A2-original" if arch == "m512" else "A6-original-t320", arch, "original")
    fit.expect(st.read(parent/"request.json"), config_sha256=files["config.json"]["sha256"])
    fit.expect(st.read(parent/"exit.json"), status="passed", rc=0)
    fit.expect(st.read(parent/"result.json"), initial_step=0, step=FORK, total_steps=FORK,
               stream=files["stream.json"]["sha256"], complete=True, items=FORK*N,
               teacher_calls=0, arch=arch, trainable=fit.PARAMS[arch])
    return parent, old, files


def precheck(c):
    """Run before loading any worker manifest. Only the requested suffix can be passed."""
    check(__debug__ and c["action"] == "train" and c["arch"] in st.ORIGINAL, "DScale3 train")
    panel, = c["panels"]
    check(panel in SUFFIX, "unapproved suffix")
    path = ROOT/"manifests"/(panel+".jsonl")
    parent, old, files = locked_parent(c["arch"])
    expected = dict(old, label=f"DScale3-{panel.split('_')[1]}-{c['arch']}", epochs=1,
                    require_cache=True, save_steps=SAVES, panels=[panel], manifests={str(path):SUFFIX[panel]},
                    scale_fork=str(parent/"step-00384.pt"),
                    scale_fork_sha256=files["step-00384.pt"]["sha256"])
    for key in ("commit", "source_hash", "source_dir", "parents", "soft_limit"):
        expected[key] = c[key]
    check(parent.name in c["parents"] and isinstance(c["parents"], list)
          and 0 < c["soft_limit"] <= 1580 and c["timeout_seconds"] == 1740, "parent or limits")
    if "resume" in c:
        p = Path(c["resume"])
        check(p.resolve() == p and p.parent.parent == ROOT/"runs" and p.parent.name in c["parents"]
              and p.parent != parent and p.name.startswith("step-") and p.suffix == ".pt", "resume path")
        expected.update(resume=str(p), resume_sha256=c["resume_sha256"])
    check(st.identical(c, expected), "DScale3 config differs from locked training protocol")
    check(path.resolve() == path and digest(path) == SUFFIX[panel], "suffix digest")
    return parent, old, files


def manifest(path, lock, count):
    files = []
    check(path.resolve() == path and digest(path) == lock, "manifest lock")
    rows, _, meta = load_manifest(path, SINGLES, files, shot=2)
    fit.expect(files[0], sha256=lock, rows=count)
    fit.expect(meta, role="train", views=count, groups=count, objects=count, questions=3*count)
    check(all(r["version"] == "lt-real-v1" and r["support_role"] == "train"
              and r["object_id"] == r["group_id"] for r in rows), "train identity")
    return rows


def alignment(rows):
    """Same digest across all arms without loading another arm in a training process."""
    h = sha256()
    for i, row in enumerate(rows):
        menus = [[row["questions"][f][k] for k in ("prompt","letters","option_ids")] for f in SINGLES]
        item = [fit.ROUTES[i%3], row["visibility"], row["category"] if i < 1536 else None, menus]
        h.update(json.dumps(item, sort_keys=True).encode())
    return h.hexdigest()


def identities(panel, prefix, rows):
    check(len(prefix) == FORK*N and len(rows) == (END-FORK)*N and alignment(rows) == ALIGNMENT,
          "paired status, product, route or candidate list")
    reserved = scale_inventory.holdouts(ROOT/"manifests")
    old = {r["group_id"]:i for i,r in enumerate(prefix)}
    support = {}
    for row in prefix:
        key = (row["category"], row["camera"])
        support[key] = [row[k] for k in ("support_group_ids","support_view_ids","support_sha256s","supports")]
    groups = {r["group_id"] for r in rows}
    refs = {gid for row in prefix for gid in row["support_group_ids"]}
    check(len(groups) == len(rows) and len(old) == len(prefix) and len(refs) == 48
          and not (groups | old.keys()) & (refs | reserved) and not refs & reserved, "group overlap")
    if panel == "scale_new_2304":
        historical = set(old)
        for name in ("route", "pair_train", "tune_plus_1536"):
            path = ROOT/"manifests"/(name+".jsonl")
            check(path.resolve() == path and digest(path) == scale_inventory.selection.LOCKS[name],
                  "historical training lock")
            with path.open() as f:
                historical.update(json.loads(line)["group_id"] for line in f)
        check(len(historical) == 6144 and not groups & historical, "fresh group already trained")
    for i, r in enumerate(rows):
        check(support[r["category"],r["camera"]] ==
              [r[k] for k in ("support_group_ids","support_view_ids","support_sha256s","supports")],
              "normal support identity")
        if i%N == 0:
            check(Counter(v["visibility"] for v in rows[i:i+N]) == dict(normal=2,visible=4,invisible=2),
                  "training composition")
        if panel != "scale_new_2304":
            j = old[r["group_id"]]
            source = prefix[j]
            check(i%3 == j%3, "parent route")
            if panel == "scale_replay_2304":
                check(r == source, "different original row")
            else:
                check(panel == "scale_camera_2304" and r["camera"] != source["camera"]
                      and all(r[k] == source[k] for k in ("category","code","visibility","support_group_ids")),
                      "camera identity")
    return dict(shared_objects=len(groups & old.keys()), supports=len(refs), excluded=len(reserved),
                alignment=ALIGNMENT, suffix=SUFFIX[panel], prefix=fit.LOCKS[PREFIX])


def ancestor(parent, old, files, prefix):
    order = learn.stream(prefix, old)
    check(st.read(parent/"stream.json") == order, "parent stream")
    state = st.checkpoint(parent, files, FORK)
    with torch.device("meta"):
        shapes = {k:p.shape for k,p in learn.Adapter(old["arch"]).state_dict().items()}
    info = fit.snapshot(state, old["arch"], FORK, files["stream.json"]["sha256"], shapes)
    history = [json.loads(v) for v in (parent/"updates.jsonl").read_bytes().splitlines()]
    fit.verify_norms(info["second"], history)
    actual = continuation.inputs(parent, old, order, 0, FORK)
    fit.expect(st.read(parent/"result.json"), training_routes=actual["routes"], model_hash=info["weights"])
    check(actual["routes"] == dict.fromkeys(fit.ROUTES, 1024), "parent routes")
    return state, order, dict(parent=parent.name, evidence_sha256=st.ORIGINAL[old["arch"]][1],
                              checkpoint=files["step-00384.pt"]["sha256"], step=FORK,
                              stream=state["stream"], actual=actual, **info)


def prepare(c, rows):
    parent, old, files = precheck(c)
    panel, = c["panels"]
    locked = manifest(Path(next(iter(c["manifests"]))), SUFFIX[panel], (END-FORK)*N)
    check(st.identical(rows, locked), "worker rows differ from locked suffix")
    prefix = manifest(ROOT/"manifests"/(PREFIX+".jsonl"), fit.LOCKS[PREFIX], FORK*N)
    identity = identities(panel, prefix, rows)
    state, order, origin = ancestor(parent, old, files, prefix)
    return state, order + learn.stream(rows,c), dict(origin=origin, identity=identity, panel=panel)


def candidate_record(item, row, ids):
    return dict(i=item["i"], qids=item["qids"], candidates=[
        dict(ids=ids[:len(q["letters"])], options=[q["option_ids"][a] for a in q["letters"]],
             target=q["target"], prompt_sha256=sha256(q["prompt"].encode()).hexdigest())
        for q in (row["questions"][f] for f in SINGLES)])


def exposure(d, rows, order, lo, hi, ids, *, total=None, own=None, history=None):
    """Audit an absolute step interval with suffix-local row numbers and SL1 definitions."""
    own = sl.Exposure() if own is None else own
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
                _, ce = fit.observed(item,expected,step-1)
                check(json.loads(next(menu),object_pairs_hook=unique_keys) ==
                      candidate_record(expected,row,ids), "candidate drift")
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
    return dict(own.summary(), routes_count=dict(routes), candidates_sha256=digest(d/"candidates.jsonl.gz"))


def replay_inputs(parent):
    with gzip.open(parent/"inputs.jsonl.gz","rt") as data:
        return {r["view_id"]:fit.state_hash([r[k] for k in ("slots","lengths","qids","supports")])
                for r in map(json.loads,data)}


def displacement(m, origin):
    values = {k:float((p.detach().cpu().double()-origin[k].double()).norm())
              for k,p in m.named_parameters()}
    return dict(displacement=values, norm=math.hypot(*values.values()),
                parent_norm=math.hypot(*(float(v.double().norm()) for v in origin.values())))


def train(host, rows, c, out, start):
    check(__debug__ and out.parent == ROOT/"runs" and out.resolve() == out
          and out.name not in c["parents"] and not (out/"stream.json").exists(), "new worker only")
    check(not host.model.training and all(not p.requires_grad for p in host.model.parameters()),
          "frozen host required")
    state, order, fork = prepare(c, rows)
    put(out, "stream.json", order)
    sid = digest(out/"stream.json")
    origin = state["weights"]
    ids = []
    for letter in "ABCDEFGHI":
        token, = host.text.tok.encode(letter, add_special_tokens=False)
        ids.append(token)
    check(len(set(ids)) == len(ids), "letter tokens")
    reference = (replay_inputs(Path(c["scale_fork"]).parent)
                 if fork["panel"] == "scale_replay_2304" else None)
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
                menu = candidate_record(item,row,ids)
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
                                  candidate=step in SAVES, **displacement(m,origin)))
            if stop:
                break
    optimizer_s = time.monotonic()-begin
    check(versions == [p._version for p in host.model.parameters()] and not host.writes
          and host.hits == 2*(step-first)*N, "frozen host or cache")
    check(all(torch.isfinite(p).all() for p in m.parameters()), "nonfinite weights")
    actual = continuation.inputs(out,c,order,first,step)
    segment = exposure(out, rows, order, first, step, ids)
    check(actual["routes"] == dict(seen) == segment["routes_count"], "route counts")
    put(out, "fork_delta.json", dict(checkpoint=c["scale_fork_sha256"], saved=saves,
                                     actual=actual, segment=segment))
    return dict(complete=step == END, step=step, initial_step=first, total_steps=END,
                trainable=trainable, arch=m.name, model_hash=learn.model_hash(m), stream=sid,
                optimizer_s=optimizer_s, training_routes=dict(seen), frozen=True,
                mean_ce=fmean(v["ce"] for v in history), teacher_calls=0,
                fork_step=FORK, suffix_events=actual["events"], replay_verified=reference is not None)


def audit(job):
    """CPU after registration. Same five outputs as SL1 audit, restricted to this training chain."""
    segments, models, history, parts = [], {}, [], []
    d = Path(job)
    while True:
        check(d.resolve() == d and d.parent == ROOT/"runs" and d not in parts, "invalid continuation")
        c = st.read(d/"config.json")
        parent, old, _ = precheck(c)
        parts.append(d)
        if not c.get("resume"):
            break
        d = Path(c["resume"]).parent
    panel, = c["panels"]
    rows = manifest(Path(next(iter(c["manifests"]))), SUFFIX[panel], (END-FORK)*N)
    state, order, fork = prepare(c,rows)
    book, own = sl.Exposure(), sl.Exposure()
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
        for name in ("lt/scale_fork.py", "lt/schedule_train.py", "lt/continuation.py"):
            check(source[name] == digest(src/name), "source hash "+name)
        for name in ("fork.json","fork_delta.json","candidates.jsonl.gz"):
            check(files[name]["sha256"] == digest(d/name), "evidence "+name)
            info["files"][name] = files[name]["sha256"]
        sid = files["stream.json"]["sha256"]
        fit.expect(r, stream=sid, teacher_calls=0, frozen=True, items=len(rows), fork_step=FORK,
                   total_steps=END, suffix_events=(hi-lo)*N, cache_hits=(hi-lo)*N*2, cache_writes=0,
                   trainable=fit.PARAMS[c["arch"]], arch=c["arch"], replay_verified=panel=="scale_replay_2304")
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
        segment = exposure(d,rows,order,lo,hi,ids,total=book,own=own,history=history)
        check(segment["routes_count"] == r["training_routes"] == actual["routes"], "training routes")
        if segments:
            segment = exposure(d,rows,order,lo,hi,ids)
        fit.expect(delta, checkpoint=c["scale_fork_sha256"], actual=actual, segment=segment)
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
    summary = dict(label=c["label"], panel=panel, arch=c["arch"], trainable=r["trainable"],
                   lr=fit.LR, schedule="constant", **own.summary(), steps=len(fresh),
                   nonzero_lr=sum(v["lr"]>0 for v in fresh), measured_changes=sum(v["update_norm"]>0 for v in fresh),
                   step_s=sum(v["seconds"] for v in fresh), **sums, peak_bytes=max(v["peak_bytes"] for v in segments),
                   full_steps=len(history), full_nonzero_lr=sum(v["lr"]>0 for v in history),
                   full_step_s=sum(v["seconds"] for v in history), full_gpu_s=None)
    evidence = dict(segments=segments, checkpoints=models, prefix=fork["origin"], identity=fork["identity"],
                    full_exposure=book.summary(), prefixes=book.prefixes, manifest=SUFFIX[panel], stream=sid)
    return summary,evidence,history,book,own
