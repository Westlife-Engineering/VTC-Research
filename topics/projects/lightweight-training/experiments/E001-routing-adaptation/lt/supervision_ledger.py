"""SL1. Read registered, single-question Task CE training only. No scoring or dispatch."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean
import uuid

import torch

from .continuation import protocol
from .exposure_audit import LOCKS, TRAIN, expect, read
from .fit_training import receipt, verify_norms
from .host import tensor_hash
from .locks import ROOT, digest, disk
from .records import REGISTER, RUNS
from .score_io import FIELDS, check, load_manifest, unique_keys
from .tune_order import PANELS

TRAIN_ONLY = {**{k: LOCKS[k] for k in TRAIN.values()}, **PANELS}
FAMILIES = ("A1", "A2", "A3", "A6", "C1", "V1", "V2", "V3")
OPTIONS = set("""action arch attention commit dataset_revision deterministic env_hash epochs feature
fields init init_sha256 k label lr manifests model_revision objects_per_step panels parents precision
ref_k require_cache resume resume_sha256 routes save_steps seed side slots soft_limit source_dir
source_hash start stop stride taps timeout_seconds checkpoint_interval schedule schedule_fork
schedule_fork_sha256 warmup_steps tail_steps""".split())
BASE = ("step", "ce", "grad", "up", "down", "lr", "seconds", "peak", "elapsed")
MOVEMENT = ("update_norm", "param_norm", "relative_update")


@lru_cache(maxsize=3)
def training(name):
    check(name in TRAIN_ONLY, "unapproved panel")
    path = ROOT/"manifests"/(name+".jsonl")
    check(not path.is_symlink() and digest(path) == TRAIN_ONLY[name], "training lock")
    rows, _, meta = load_manifest(path, FIELDS[:3], [])
    expect(meta, role="train", groups=len(rows), views=len(rows), questions=len(rows)*3)
    check(all(r["support_role"] == "train" for r in rows), "support role")
    return rows


def validate(c):
    check(not (set(c)-OPTIONS), f"unsupported training options {set(c)-OPTIONS}")
    name, = c["panels"]
    check(name in TRAIN_ONLY, "unapproved panel")
    expect(c, action="train", fields=list(FIELDS[:3]), slots=[0], ref_k=[16], taps=[16], side=448,
           start=0, stop=None, stride=1, objects_per_step=8, deterministic=True, seed=42,
           manifests={str(ROOT/"manifests"/(name+".jsonl")): TRAIN_ONLY[name]})
    check(c["routes"] and set(c["routes"]) <= {"div","global","pool","partition","wide","full","quad"}
          and bool(c.get("feature")) == (c["routes"] == ["quad"]), "unsupported route")
    return name


def fingerprint(slot, name, k, extra=False):
    """Only the actual pre-adapter inputs count. Source groups are audited separately."""
    expect(slot["meta"], name=name, k=k, hw=[16, 16])
    ids, sources = slot["idx"], slot["sources"]
    check(len(ids) == len(set(ids)) == k and min(ids) >= 0 and max(ids) < 256, "anchors")
    if name == "pool":
        check([s[0] for s in sources] == ids and sorted(i for group in sources for i in group) == list(range(256))
              and all(len(g)*k == 256 for g in sources), "pool sources")
    else:
        check(sources == [[i] for i in ids], "selection sources")
    hashes = {"feature_sha256"} | ({"extra_sha256","adapted_sha256"} if extra else set())
    check(slot.keys() == {"meta","idx","sources"} | hashes
          and all(re.fullmatch("[0-9a-f]{64}", slot[h]) for h in hashes), "slot hashes")
    return (tuple(ids), slot["feature_sha256"], slot.get("extra_sha256"))


class Exposure:
    def __init__(self):
        self.keys = defaultdict(set)
        self.counts = Counter()
        self.routes = Counter()
        self.trace = sha256()
        self.prefixes = {}

    def observe(self, row, item):
        view, ref = item["view_id"], item["supports"][0]
        route, k = item["route"], item["k"]
        support, query = item["slots"]
        r = fingerprint(support, "pool", 16)
        q = fingerprint(query, route, k, route == "quad")
        pair = (view, ref)
        semantic = [(view, f) for f in FIELDS[:3]]
        keys = self.keys
        for field, key in dict(objects=row["group_id"], images=view, rgb=row["rgb_sha256"],
                               cameras=(row["group_id"],row["camera"]), refs=ref,
                               ref_objects=row["support_group_ids"][0], ref_files=row["support_sha256s"][0],
                               pairs=pair, route_views=(pair,route,k), query_inputs=(view,q),
                               visual_inputs=(pair,r,q), routed_inputs=(pair,route,k,r,q)).items():
            keys[field].add(key)
        keys["qids"].update(item["qids"])
        keys["semantic"].update(semantic)
        keys["prompts"].update(row["questions"][f]["prompt"] for f in FIELDS[:3])
        if "adapted_sha256" in query:
            keys["post_adapter"].add((view, query["adapted_sha256"]))
        self.routes[f"{route}@{k}"] += 1
        self.counts.update(events=1, questions=len(semantic), query_tokens=k*3, ref_tokens=16*3,
                           packed=sum(item["lengths"]), padded=max(item["lengths"])*3)
        self.trace.update(json.dumps([pair, r, q, item["qids"], item["lengths"]]).encode())

    def summary(self):
        distinct = {k:len(v) for k,v in self.keys.items()}
        check(self.keys["objects"].isdisjoint(self.keys["ref_objects"]), "query/reference overlap")
        post = distinct.pop("post_adapter", None)
        return dict(**distinct, **self.counts, post_adapter_views=post,
                    routes=json.dumps(self.routes, sort_keys=True), input_trace=self.trace.hexdigest())


def observed(c, rows, j, planned, item):
    epoch, i = divmod(j, len(rows))
    row = rows[i]
    expected = dict(i=i, epoch=epoch, view_id=row["view_id"], k=c["k"],
                    route=c["routes"][j % len(c["routes"])], supports=row["support_view_ids"][:1],
                    qids=[row["questions"][f]["question_id"] for f in FIELDS[:3]])
    check(expected == planned, "planned order")
    expect(item, **expected, step=j//8)
    check(item.keys()-expected.keys() == {"step","lengths","ce","slots"}
          and len(item["lengths"]) == len(item["ce"]) == 3 and min(item["lengths"]) > c["k"]+16
          and all(math.isfinite(v) and v >= 0 for v in item["ce"]), "question exposure")
    return row


def update(u, step, lr, losses, schedule):
    expect(u, step=step, lr=lr)
    check(set(u) == set(BASE + (MOVEMENT if schedule else ())) and all(map(math.isfinite, u.values()))
          and lr >= 0 and u["seconds"] > 0 and u["up"] > 0 and u["down"] >= 0
          and u["grad"]*(1+1e-5) >= math.hypot(u["up"],u["down"]), "invalid update")
    check(len(losses) == 8 and math.isclose(fmean(losses),u["ce"],rel_tol=1e-5,abs_tol=1e-6), "step CE")
    if schedule:
        check(u["param_norm"] > 0 and u["update_norm"] >= 0 and (u["update_norm"] > 0) == (lr > 0)
              and math.isclose(u["relative_update"],u["update_norm"]/u["param_norm"]), "weight delta")


def snapshot(d, receipt_files, name, result, history, rate, initial_base):
    path = d/name
    check(digest(path) == receipt_files[name]["sha256"], "snapshot lock")
    state = torch.load(path, map_location="cpu", weights_only=False)
    step = len(history)
    expect(state, step=step, stream=result["stream"], arch=result["arch"])
    check({"random","numpy","gpu","torch"} <= state.keys(), "RNG coverage")
    group, = state["opt"]["param_groups"]
    expect(group, lr=rate, weight_decay=0., betas=(.9,.999))
    expect(state["scheduler"], last_epoch=step, _step_count=step+1, _last_lr=[rate])
    model, base = sha256(), sha256()
    params = {}
    for k, p in state["weights"].items():
        data = bytes.fromhex(tensor_hash(p))
        model.update(k.encode()+data)
        if k.startswith("base."):
            base.update(k[5:].encode()+data)
        else:
            params[k] = p
    if initial_base:
        check(base.hexdigest() == initial_base, "frozen base")
    check(sum(p.numel() for p in params.values()) == result["trainable"], "parameter count")
    states = state["opt"]["state"]
    check(group["params"] == list(range(len(params))) and
          set(states) == (set(group["params"]) if step else set()), "optimizer coverage")
    if step:
        energy = Counter()
        for i, (k, p) in enumerate(params.items()):
            v = states[i]
            check(v["step"].item() == step and all(v[t].shape == p.shape and torch.isfinite(v[t]).all()
                  for t in ("exp_avg","exp_avg_sq")), "AdamW state")
            value = v["exp_avg_sq"].sum(dtype=torch.float64).item()
            energy["grad"] += value
            if k in ("up.weight", "down.weight"):
                energy[k.split(".")[0]] = value
        verify_norms(energy, history)
    return model.hexdigest()


def inspect(d, reg):
    check(d.parent == RUNS and d.name in reg and reg[d.name]["action"] == "train", "unregistered training")
    c, result = (read(d/file) for file in ("config.json", "result.json"))
    panel = validate(c)
    info, files, log = receipt(d, c, result["complete"])
    exit_info = read(d/"exit.json")
    gpu_s = exit_info["seconds"]
    check(0 < result["optimizer_s"] < result["wall_s"] < gpu_s < 1740
          and math.isclose(gpu_s, reg[d.name]["gpu_hours"]*3600), "time boundary")
    stream = read(d/"stream.json")
    rows = training(panel)
    expect(result, stream=files["stream.json"]["sha256"], teacher_calls=0, items=len(rows))
    check(len(stream) == len(rows)*c.get("epochs",1) == result["total_steps"]*8, "stream size")
    info.update(first=result["initial_step"]+1, last=result["step"], status=exit_info["status"],
                gpu_s=gpu_s, **{k:result[k] for k in ("optimizer_s","wall_s","cache_hits","cache_writes","peak_bytes")})
    misses = 16*(result["step"]-result["initial_step"])-result["cache_hits"]
    check(misses >= result["cache_writes"] >= 0 and (not c["require_cache"] or not misses), "cache")
    info.update(cache_misses=misses)
    return c, result, info, files, log, stream


def process(d, c, stream, lo, hi, rates, history, book, own, *, inherited=False):
    rows = training(c["panels"][0])
    routes = Counter()
    with gzip.open(d/"inputs.jsonl.gz","rt") as f, (d/"updates.jsonl").open() as steps:
        for step in range(lo+1,hi+1):
            losses = []
            for j in range((step-1)*8,step*8):
                item = json.loads(next(f),object_pairs_hook=unique_keys)
                row = observed(c, rows, j, stream[j], item)
                book.observe(row,item)
                if own is not None:
                    own.observe(row,item)
                losses.append(fmean(item["ce"]))
                routes[item["route"]] += 1
            u = json.loads(next(steps),object_pairs_hook=unique_keys)
            update(u, step, rates[step-1], losses, "schedule" in c)
            history.append(dict(run=d.name, **u))
            if step in c.get("save_steps",[]) or step == hi or step % 96 == 0:
                book.prefixes[step] = dict(**book.summary(), step_s=sum(v["seconds"] for v in history),
                                           nonzero_lr=sum(v["lr"] > 0 for v in history))
        if not inherited:
            check(not f.readline() and not steps.readline(), "extra events")
    return routes


def saved(d, files, result, log, history, rates, base, *, initial_lr=None):
    # LambdaLR still holds the peak in the initial snapshot. Warmup starts at the first update.
    initial_lr = rates[0] if initial_lr is None else initial_lr
    models = {}
    for line in log:
        if not line.startswith('{"saved"'):
            continue
        event = json.loads(line)
        name = event["saved"]
        check(re.fullmatch(r"step-\d{5}\.pt",name) and files[name]["sha256"] == event["sha256"], "save log")
        step = int(name[5:10])
        check(result["initial_step"] <= step <= result["step"], "save range")
        if step not in models:
            model = snapshot(d,files,name,result,history[:step],rates[step-1] if step else initial_lr,base)
            models[step] = dict(model=model, file=event["sha256"])
        expect(models[step],model=event["model"])
    expect(models[result["step"]], model=result["model_hash"])
    return models


def path_to_job(d, reg):
    parts = []
    while True:
        check(d.parent == RUNS and d.name in reg and d not in parts, "invalid resume parent")
        parts.append(d)
        c = read(d/"config.json")
        if not c.get("resume"):
            return parts[::-1]
        parent = Path(c["resume"]).parent
        check(parent.name in c["parents"], "missing resume link")
        d = parent


def schedule_rates(c, total):
    """Independent one-based reconstruction of the four A8 learning rate plans."""
    kind = c["schedule"]
    check(kind in ("constant","tail_cosine","warm_constant","warm_cosine"), "schedule")
    warm = 16 if kind.startswith("warm") else 0
    fork = not warm
    peak = 1e-4
    if c["label"].startswith("A12-"):
        tag = re.fullmatch(r"A12-(slow|fast)-(m512|t320)",c["label"])
        check(tag and tag[2] == c["arch"] and kind=="warm_cosine", "unregistered peak sweep")
        peak = 5e-5 if tag[1]=="slow" else 2e-4
    expect(c, lr=peak, warmup_steps=warm, tail_steps=96 if kind == "tail_cosine" else 0)
    check(bool(c.get("schedule_fork")) == fork and total == 384, "fork layout")
    start = 288 if fork else warm
    result = []
    for i in range(1,total+1):
        factor = 1.
        if i <= warm:
            factor = i/warm
        elif i > start and kind.endswith("cosine"):
            factor = .5 * (1 + math.cos(math.pi*(i-start)/(total-start)))
        result.append(c["lr"]*factor)
    return result


def verify_state_checks(checks, c, step):
    first_peak = c["label"].startswith("A12-") and step == 0
    expected = dict.fromkeys(("arch","weights","opt","scheduler","step","stream","random","numpy","torch","gpu"),True)
    if first_peak:
        expected.update(opt=False,scheduler=False)
    check(checks.keys() == expected.keys() and all(checks[k] is v for k,v in expected.items()),
          "schedule state")


def audit(job, reg):
    config = read(job/"config.json")
    panel = validate(config)
    total = len(training(panel))*config.get("epochs",1)//8
    rates = [config["lr"]]*total
    book, own = Exposure(), Exposure()
    history, segments, models = [], [], {}
    base = None
    if config.get("init"):
        init = Path(config["init"])
        check(init.parent.parent == RUNS and init.parent.name in config["parents"] and
              reg[init.parent.name]["label"] == "A1-m512" and init.name == "step-00096.pt", "init")
        prior = reg[init.parent.name]
        check(digest(init) == config["init_sha256"] and prior["status"] == "passed", "init hash")
        base = prior["acceptance"]["model_hash"]
    if "schedule" in config:
        rates = schedule_rates(config, total)
    boundary = 288 if config.get("schedule_fork") else 0
    prefix = None
    if boundary:
        fork = Path(config["schedule_fork"])
        check(fork.parent.parent == RUNS and fork.parent.name in config["parents"] and
              fork.name == "step-00288.pt" and reg[fork.parent.name]["status"] == "passed", "fork")
        old, parent, prefix, files, _, stream = inspect(fork.parent,reg)
        check(old["arch"] == config["arch"] and old["panels"] == [panel] and
              digest(fork) == config["schedule_fork_sha256"], "fork lock")
        process(fork.parent,old,stream,0,boundary,rates,history,book,None,inherited=True)
        model = snapshot(fork.parent,files,fork.name,parent,history,rates[boundary-1],None)
        prefix = dict(run=fork.parent.name, evidence=prefix["evidence"], last=boundary, model=model,
                      checkpoint=config["schedule_fork_sha256"], stream=parent["stream"])
    for d in path_to_job(job,reg):
        c, result, info, files, log, stream = inspect(d,reg)
        lo, hi = result["initial_step"], result["step"]
        check(lo == len(history) < hi <= total and protocol(c) == protocol(config)
              and (d == job) == result["complete"] == (hi == total), "run chain")
        if segments:
            previous = segments[-1]
            expect(read(d/"continuation.json"), parent=previous["run"], step=lo, model=models[lo]["model"],
                   checkpoint=models[lo]["file"], checks={k:True for k in
                   ("weights","opt","scheduler","random","numpy","torch","gpu")})
            check(Path(c["resume"]) == RUNS/previous["run"]/f"step-{lo:05d}.pt" and
                  c["resume_sha256"] == models[lo]["file"], "resume checkpoint")
        if "schedule" in c:
            check(digest(d/"schedule.json") == files["schedule.json"]["sha256"], "schedule evidence")
            meta = read(d/"schedule.json")
            expect(meta, initial_step=lo, stream=result["stream"], schedule=c["schedule"], rates=rates)
            # Changing an A12 peak changes just the empty optimizer and scheduler at initialization.
            verify_state_checks(meta["checks"], c, lo)
            check(meta["parent"] in c["parents"] and meta["parent"] in reg and
                  reg[meta["parent"]]["evidence"][0]["sha256"] == meta["evidence_sha256"], "schedule parent")
            info["files"]["schedule.json"] = files["schedule.json"]["sha256"]
            expect(result, schedule=c["schedule"], frozen=True)
            if c["schedule"] == "constant":
                check(digest(d/"replay.json") == files["replay.json"]["sha256"], "replay evidence")
                replay = read(d/"replay.json")
                expect(replay, differences={}, exact=True if result["complete"] else None)
                check(replay["exact"] == result["replay_exact"], "constant replay")
            if prefix and not segments:
                expect(meta, parent=prefix["run"], initial=prefix["model"],
                       evidence_sha256=prefix["evidence"], stream=prefix["stream"])
            if segments:
                expect(meta,initial=models[lo]["model"])
        routes = process(d,c,stream,lo,hi,rates,history,book,own if boundary else None)
        check(routes == result["training_routes"] and sum(v["seconds"] for v in history[lo:]) <= info["optimizer_s"],
              "route or time mismatch")
        models.update(saved(d,files,result,log,history,rates,base if c.get("feature") else None,
                            initial_lr=c["lr"]))
        if "schedule" in c and lo == 0:
            expect(models[0],model=meta["initial"])
        segments.append(info)
    if base and not config.get("feature"):
        expect(models[0],model=base)
    if not boundary:
        own = book
    fresh = history[boundary:]
    sums = {k:sum(r[k] for r in segments) for k in
            ("optimizer_s","wall_s","gpu_s","cache_hits","cache_misses","cache_writes")}
    summary = dict(label=c["label"],panel=panel,arch=result["arch"],trainable=result["trainable"],
                   lr=c["lr"],schedule=c.get("schedule","constant"),**own.summary(),
                   steps=len(fresh), nonzero_lr=sum(u["lr"] > 0 for u in fresh),
                   measured_changes=sum(u["update_norm"] > 0 for u in fresh) if "schedule" in c else None,
                   step_s=sum(u["seconds"] for u in fresh),**sums,peak_bytes=max(r["peak_bytes"] for r in segments),
                   full_steps=len(history), full_nonzero_lr=sum(v["lr"] > 0 for v in history),
                   full_step_s=sum(v["seconds"] for v in history),full_gpu_s=None if boundary else sums["gpu_s"])
    evidence = dict(segments=segments,init=config.get("init"),init_sha256=config.get("init_sha256"),
                    checkpoints=models,prefix=prefix,full_exposure=book.summary(),prefixes=book.prefixes,
                    manifest=TRAIN_ONLY[panel],stream=result["stream"])
    return summary,evidence,history,book,own


def lineage(old, new, before, after):
    check(old.keys["objects"].isdisjoint(new.keys["objects"]), "warm/tune overlap")
    return dict(**{k:len(old.keys[k] | new.keys[k]) for k in
                   ("objects","images","refs","ref_objects","qids","semantic","visual_inputs")},
                **(old.counts + new.counts), steps=before["steps"] + after["steps"],
                nonzero_lr=before["nonzero_lr"] + after["nonzero_lr"],
                step_s=before["step_s"] + after["step_s"], gpu_s=before["gpu_s"] + after["gpu_s"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families",nargs="+",choices=(*FAMILIES,"A7","A8","A12"),default=FAMILIES)
    parser.add_argument("--labels",nargs="+",help="Exact registered labels within those families")
    args = parser.parse_args()
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    disk(1 << 28)
    reg, jobs = {}, {}
    for path in sorted(REGISTER.glob("*.json")):
        raw = path.read_bytes()
        if not re.search(rb'"action"\s*:\s*"train"',raw):
            continue
        rec = json.loads(raw,object_pairs_hook=unique_keys)
        label = rec["label"]
        if rec["action"] != "train" or label.split("-")[0] not in (*FAMILIES,"A7","A8","A12"):
            continue
        check(rec["run_id"] == path.stem, "registration")
        reg[path.stem] = rec
        if rec["status"] == "passed" and label.split("-")[0] in args.families:
            check(label not in jobs, "ambiguous job")
            jobs[label] = RUNS/path.stem
    names = sorted(args.labels or jobs)
    check(names and len(names) == len(set(names)) and set(names) <= jobs.keys(), "unknown or duplicate job")
    check(args.labels or {n.split("-")[0] for n in names} == set(args.families), "missing family")
    rows, records, updates = [], {}, []
    warm = None
    union = defaultdict(set)
    for name in names:
        row, records[name], history, book, own = audit(jobs[name],reg)
        for k, identities in own.keys.items():
            union[k].update(identities)
        if name == "A1-m512":
            warm = row, book
        if records[name]["init"]:
            if warm is None:
                before, _, _, old, _ = audit(Path(records[name]["init"]).parent,reg)
                warm = before, old
            records[name]["including_warm"] = lineage(warm[1],book,warm[0],row)
        rows.append(row)
        updates.extend(dict(label=name, inherited=v["step"] <= len(history)-row["steps"],
                            run=v["run"],**{k:v.get(k) for k in BASE+MOVEMENT}) for v in history)
        print(name, row["events"], row["images"], row["steps"], round(row["gpu_s"],2), flush=True)
    out = ROOT/"scores"/("sl1-"+uuid.uuid4().hex)
    out.mkdir()
    for file, data in (("summary.csv",rows), ("steps.csv",updates)):
        with (out/file).open("x") as f:
            writer = csv.DictWriter(f,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    evidence = dict(tool=digest(__file__), summary=digest(out/"summary.csv"), steps=digest(out/"steps.csv"),
                    distinct_across_jobs={k:len(v) for k,v in union.items()}, records=records)
    (out/"evidence.json").write_text(json.dumps(evidence,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(out, digest(out/"evidence.json"))


if __name__ == "__main__":
    main()
