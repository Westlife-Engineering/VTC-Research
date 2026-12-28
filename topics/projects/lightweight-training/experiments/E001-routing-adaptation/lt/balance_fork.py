"""DScale9. Verify two matched training suffixes and replay them with the DScale3 engine."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from . import fit_training as fit, scale_fork as sf, schedule_train as st
from .locks import ROOT, digest
from .score_io import check, unique_keys

FORK, END, N, SAVES = sf.FORK, sf.END, sf.N, sf.SAVES
PREFIX, NEW = sf.PREFIX, "scale_new_2304"
PANELS = ("balance_matched_2304", "balance_random_2304")
ARCHES = ("m512", "t320")
STATES = ("normal", "visible", "invisible")
REPLAY = ((37, 113, 57), (36, 114, 58), (36, 113, 58))
WINDOW_OLD = (207, 208, 207)
EXP = Path(__file__).resolve().parents[1]
SPEC, BASE_SPEC = "configs/balance-fork.json", "configs/scale-fork.json"
BASE_SHA = "ab56f88e5d81fd1f083207cee421dab9dc77de7766f106e5441c9f577898b8fe"
ENGINE_SHA = "b91bdfbc030a32c85799d4e641e567c4c2de35484ad9dfc01f9f47e5de84a7fb"
PREREG = ROOT/"scores/dscale9-prereg"
PLAN_SHA = "b56b56f777e3dae43c0cc230553dea729173aa5173e58851d16fa862039ee00b"
# Training-only input witnesses. No weights from these runs are loaded.
NEW_LOGS = {
    "m512": ("20261228T075538Z-gpu41-722cce0ed8414b79843440b5e46ef87e",
             "ead6aa3039ef8e7253ac68f17482c9022100b043e391375bc4ace37278dd0c0f"),
    "t320": ("20261228T075538Z-gpu41-22904bec4a10434e9294033d45697525",
             "66829531e6f62c94b09599bb957682d496c664eb685fb0f76fad4550b54a04c1"),
}


def path_for(panel):
    return ROOT/"manifests"/(panel+".jsonl")


def locks():
    plan, receipt = PREREG/"BALANCE-EVAL.md", PREREG/"balance.json"
    check(plan.resolve() == plan and digest(plan) == PLAN_SHA and receipt.resolve() == receipt,
          "DScale9 preregistration")
    raw = receipt.read_bytes()
    hashes = json.loads(raw, object_pairs_hook=unique_keys)["manifests"]
    check(isinstance(hashes, dict) and set(hashes) == set(PANELS), "DScale9 roster")
    for panel in PANELS:
        p = path_for(panel)
        check(p.resolve() == p and digest(p) == hashes[panel], "DScale9 manifest "+panel)
    return hashes, sha256(raw).hexdigest()


def specification():
    hashes, receipt = locks()
    check(digest(EXP/BASE_SPEC) == BASE_SHA, "DScale3 recipe")
    base = st.read(EXP/BASE_SPEC)
    jobs = []
    for panel in PANELS:
        for arch in ARCHES:
            old, = (j for j in base["jobs"] if j["arch"] == arch and j["panels"] == [NEW])
            jobs.append(dict(arch=arch, panels=[panel], parents=old["parents"],
                             label=f"DScale9-{panel.split('_')[1]}-{arch}",
                             balance_fork=old["scale_fork"], balance_fork_sha256=old["scale_fork_sha256"],
                             balance_lock_sha256=receipt, balance_panel_sha256=hashes[panel]))
    return dict(batch="DScale9", common=base["common"], jobs=jobs)


def precheck(c):
    """Strict recipe check before the worker is allowed to open any requested manifest."""
    check(__debug__ and c.get("action") == "train" and c.get("arch") in ARCHES
          and c.get("panels") in [[p] for p in PANELS], "DScale9 training cell")
    panel, = c["panels"]
    spec = specification()
    check(st.identical(spec, st.read(EXP/SPEC)), "DScale9 frozen config")
    job, = (j for j in spec["jobs"] if j["arch"] == c["arch"] and j["panels"] == [panel])
    parent, old, files = sf.locked_parent(c["arch"])
    check(Path(job["balance_fork"]) == parent/"step-00384.pt"
          and job["balance_fork_sha256"] == files["step-00384.pt"]["sha256"], "DScale9 parent")
    expected = {**old, **spec["common"], **job, "manifests": {str(path_for(panel)):job["balance_panel_sha256"]}}
    for k in ("commit", "source_dir", "source_hash", "soft_limit"):
        expected[k] = c[k]
    check(0 < c["soft_limit"] <= 1580 and c["timeout_seconds"] == 1740, "limits")
    if "resume" in c:
        p = Path(c["resume"])
        check(p.resolve() == p and p.parent.parent == ROOT/"runs" and p.parent.name not in job["parents"]
              and p.name.startswith("step-") and p.suffix == ".pt", "resume path")
        expected.update(resume=str(p), resume_sha256=digest(p), parents=[*job["parents"],p.parent.name])
    check(st.identical(dict(c), expected), "DScale9 protocol drift")
    return parent, old, files


def paired(prefix, new, matched, random):
    """Reconstruct each source index from the group ID, independent of the panel generator."""
    source = {r["group_id"]:(old, i, r) for old, rows in ((True,prefix),(False,new))
              for i,r in enumerate(rows)}
    check(len(prefix) == FORK*N and len(new) == (END-FORK)*N and len(source) == END*N,
          "source group collision")
    products = {r["category"] for r in prefix}
    check(len(products) == 24, "product coverage")
    schedule = []
    old_sets = []
    for rows in (matched, random):
        groups = {r["group_id"] for r in rows}
        check(len(groups) == len(rows) == len(new) and groups <= source.keys(), "suffix groups")
        positions = []
        replay = Counter()
        old_sets.append(set())
        for i,r in enumerate(rows):
            gid = r["group_id"]
            old, j, original = source[gid]
            check(st.identical(r, original), "modified training row")
            check(i%3 == j%3, "source route")
            positions.append((i%3, r["visibility"], r["camera"], old, None if old else gid))
            if old:
                replay[i%3,r["visibility"]] += 1
                old_sets[-1].add(gid)
        check(replay == {(route,s):n for route,counts in enumerate(REPLAY)
                         for s,n in zip(STATES,counts)}, "replay quotas")
        schedule.append(positions)
    check(schedule[0] == schedule[1], "paired positions")
    check(old_sets[0] != old_sets[1], "identical replay sets")
    check([x[1] for x in schedule[0]] == [r["visibility"] for r in new], "DScale3 status order")
    for i in range(0,len(new),N):
        batch = schedule[0][i:i+N]
        check(Counter(x[1] for x in batch) == dict(zip(STATES,(2,4,2)))
              and sum(x[3] for x in batch) in (2,3), "step mix")
    for w, quota in enumerate(WINDOW_OLD):
        start = w*96*N
        span = slice(start,start+96*N)
        slots = schedule[0][span]
        check(sum(x[3] for x in slots) == quota, "window replay count")
        check(Counter(x[:2] for x in slots) == {(route,s):n for route in range(3)
              for s,n in zip(STATES,(64,128,64))}, "window route mix")
        check(Counter((r["category"],r["visibility"]=="visible") for r in matched[span]) ==
              {(p,v):16 for p in products for v in (True,False)}, "matched product balance")

        def margins(rows):
            return Counter((i%3,r["camera"],r["category"]) for i,r in enumerate(rows[span],start))

        check(margins(matched) == margins(random), "window route camera product")
    counts = Counter((r["category"],r["visibility"]) for r in matched)
    excess = sum(max(0,counts[p,s]-n) for p in products for s,n in zip(STATES,(24,48,24)))
    check(excess == 60, "matched three-state excess")
    return dict(shared_objects=sum(WINDOW_OLD), new_objects=len(new)-sum(WINDOW_OLD),
                common_replays=len(old_sets[0] & old_sets[1]), replay_by_window=list(WINDOW_OLD),
                matched_excess=excess, alignment=fit.state_hash(schedule[0]))


def sources(prefix):
    new = sf.manifest(path_for(NEW), sf.SUFFIX[NEW], (END-FORK)*N)
    # Includes the DScale3 historical exclusions and hash/ID-only A6 holdout check.
    info = sf.identities(NEW,prefix,new)
    return new, info


def historical(arch, prefix, new):
    """Bind both sources to actual pre-adapter inputs, including QIDs, supports and lengths."""
    check(arch in ARCHES, "historical architecture")
    reference, evidence = {}, {}
    for name,rows,offset,(run,index) in ((PREFIX,prefix,0,st.ORIGINAL[arch]), (NEW,new,FORK,NEW_LOGS[arch])):
        d = ROOT/"runs"/run
        check(d.resolve() == d and digest(d/"evidence.json") == index, "training evidence "+run)
        ledger = st.read(d/"evidence.json")
        path = d/"inputs.jsonl.gz"
        check(path.resolve() == path and digest(path) == ledger[path.name]["sha256"], "training inputs "+run)
        evidence[name] = dict(run=run, evidence_sha256=index, inputs_sha256=ledger[path.name]["sha256"])
        with gzip.open(path,"rt") as log:
            for i,(r,line) in enumerate(zip(rows,log,strict=True)):
                event = json.loads(line,object_pairs_hook=unique_keys)
                expected = fit.presentation(r,i,0,fit.ROUTES[i%3])
                value,_ = fit.observed(event,expected,offset+i//N)
                check(r["view_id"] not in reference, "historical view collision")
                reference[r["view_id"]] = value
    check(len(reference) == END*N, "historical input coverage")
    return reference,evidence


class _Config(dict):
    """Translate only legacy lookups in the private engine, keeping serialized keys intact."""
    def __missing__(self, key):
        if key in ("scale_fork","scale_fork_sha256"):
            return self["balance_"+key.removeprefix("scale_")]
        raise KeyError(key)


def _read(path):
    data = st.read(path)
    return _Config(data) if path.name == "config.json" else data


def _engine(arch):
    """A private DScale3 instance. Keep the training loop, checkpoints and SL1 accounting."""
    check(arch in ARCHES and digest(sf.__file__) == ENGINE_SHA, "DScale3 implementation")
    spec = importlib.util.spec_from_file_location("lt._dscale9",sf.__file__)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    hashes,receipt = locks()
    reference = {}

    def identities(panel,prefix,rows):
        new,info = sources(prefix)
        other, = (p for p in PANELS if p != panel)
        arms = {panel:rows,other:sf.manifest(path_for(other),hashes[other],len(new))}
        identity = paired(prefix,new,*(arms[p] for p in PANELS))
        inputs,witnesses = historical(arch,prefix,new)
        reference.update(inputs)
        return dict(**identity, panel_hashes=hashes, suffix=hashes[panel], receipt=receipt,
                    preregistration=PLAN_SHA, prefix=info["prefix"], new=info["suffix"],
                    supports=info["supports"], excluded=info["excluded"], witnesses=witnesses)

    def observed(item,expected,step):
        # Called by exposure() on every persisted training event at closeout and again in audit().
        value,ce = fit.observed(item,expected,step)
        check(value == reference.get(item["view_id"]), "historical routed input drift")
        return value,ce

    engine.SUFFIX = hashes
    engine.identities = identities
    engine.precheck = precheck
    engine.fit = SimpleNamespace(**dict(vars(fit),observed=observed))
    engine.st = SimpleNamespace(**dict(vars(st),read=_read))
    return engine


def prepare(c, rows):
    return _engine(c["arch"]).prepare(c, rows)


def train(host, rows, c, out, start):
    result = _engine(c["arch"]).train(host,rows,_Config(c),out,start)
    # DScale3's replay_verified flag refers to an all-replay arm. Both DScale9 sources are checked.
    return dict(result, historical_inputs_verified=result["suffix_events"])


def coverage(summary, evidence, history, book, own):
    check(summary["panel"] in PANELS and len(history) == END, "DScale9 chain")
    fit.expect(summary, steps=END-FORK, full_steps=END, measured_changes=END-FORK,
               nonzero_lr=END-FORK, full_nonzero_lr=END, lr=fit.LR)
    fit.expect(evidence["identity"], shared_objects=sum(WINDOW_OLD),
               new_objects=(END-FORK)*N-sum(WINDOW_OLD), replay_by_window=list(WINDOW_OLD))
    for w,t in enumerate(SAVES):
        fit.expect(evidence["checkpoints"][t], candidate=True)
        fresh = (t-FORK)*N
        distinct = t*N-sum(WINDOW_OLD[:w+1])
        for view,events,count in ((own,fresh,fresh),(book,t*N,distinct)):
            fit.expect(view.prefixes[t], events=events, questions=events*3, objects=count, images=count,
                       semantic=count*3, qids=count*3, pairs=count, query_inputs=count, route_views=count,
                       routed_inputs=count, visual_inputs=count, query_tokens=events*3*64, ref_tokens=events*3*16)


def audit(job):
    """After registration, return the DScale3 summary, evidence, history and two SL1 ledgers."""
    d = Path(job)
    check(d.resolve() == d and d.parent == ROOT/"runs", "training directory")
    result = _engine(st.read(d/"config.json")["arch"]).audit(d)
    coverage(*result)
    for segment in result[1]["segments"]:
        part = ROOT/"runs"/segment["run"]
        fit.expect(st.read(part/"result.json"), historical_inputs_verified=(segment["last"]-segment["first"]+1)*N)
        src = Path(st.read(part/"config.json")["source_dir"])
        index = st.read(src/"sha256.json")
        for name in ("lt/balance_fork.py","lt/scale_fork.py","lt/fit_training.py","lt/supervision_ledger.py",
                     "lt/schedule_train.py","lt/continuation.py","lt/learn.py","lt/host.py","lt/routes.py",
                     SPEC,BASE_SPEC):
            check(index[name] == digest(src/name) == digest(EXP/name), "training snapshot "+name)
    return result


def preflight():
    spec = specification()
    check(st.identical(spec,st.read(EXP/SPEC)), "DScale9 config")
    traces = {}
    for job in spec["jobs"]:
        panel, = job["panels"]
        arch = job["arch"]
        _,old,_ = sf.locked_parent(arch)
        path = path_for(panel)
        c = {**old,**spec["common"],**job,"manifests":{str(path):job["balance_panel_sha256"]}}
        rows = sf.manifest(path,job["balance_panel_sha256"],(END-FORK)*N)
        state,order,meta = prepare(c,rows)
        trace = fit.state_hash(order)
        check(len(order) == END*N and traces.setdefault(panel,trace) == trace, "training stream")
        model = sf.learn.Adapter(arch)
        opt,sched = sf.optimizer(model,c["lr"])
        for key,obj in (("weights",model),("opt",opt),("scheduler",sched)):
            obj.load_state_dict(state[key])
            check(st.identical(obj.state_dict(),state[key]), "CPU restore "+key)
        check(state["gpu"].dtype == torch.uint8 and state["gpu"].numel()==16, "saved CUDA RNG")
        print(c["label"],meta["origin"]["weights"],meta["identity"]["alignment"],trace,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--write-configs",action="store_true")
    actions.add_argument("--preflight",action="store_true")
    args = parser.parse_args()
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    if args.preflight:
        preflight()
        return
    spec = specification()
    hashes,_ = locks()
    prefix = sf.manifest(path_for(PREFIX),fit.LOCKS[PREFIX],FORK*N)
    new,_ = sources(prefix)
    identity = paired(prefix,new,*(sf.manifest(path_for(p),hashes[p],len(new)) for p in PANELS))
    check(st.identical(spec,specification()), "changed panel lock")
    path = EXP/SPEC
    with path.open("x") as f:
        json.dump(spec,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print(path,digest(path),identity)


if __name__ == "__main__":
    main()
