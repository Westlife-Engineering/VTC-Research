"""V7. Swap projections at step 192 between two paired V6 schedules."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import torch

from . import tune_exchange as tx
from .locks import ROOT, digest
from .records import EXP, labels, new, read
from .score_io import check, FIELDS
from .tune_path_eval import DEV, expect, FEATURES, receipt
from .worker import put

TRAIN = ROOT/"scores/v6-training-20261228T075541Z-a47007d6-0350-462d-9ec6-ba1e91a989c1/summary.json"
LOCK = "ce6e20a1cfc411f13ac371c19572275b1eda04cc888f98ce0d6adb2197550204"
PLAN = "b9e9555b572c3099e239cc60039d9f63db51e0589fa594fd7c3fe5a213514cda"
SPEC = EXP/"configs/v7-dev.json"
COMMON = {k:v for k,v in tx.COMMON.items() if k!="tune_exchange"}
COMMON["decay_exchange"] = True
PAIRS = ("KD","DK")
CROSS = ("LE","EL")


def endpoints(feature, other):
    check(feature in FEATURES and other in PAIRS, "unplanned V7 schedules")
    check(digest(TRAIN)==LOCK and digest(ROOT/"scores/v7-prereg/DECAY-EXCHANGE.md")==PLAN,
          "V6 or V7 source drift")
    rows = read(TRAIN)["results"]
    a,b = (rows[f"V6-{feature}-{arm}"] for arm in ("KK",other))
    check(a["origin"]==b["origin"] and a["actual"]["events"]==b["actual"]["events"]==384
          and a["replay_exact"] is True, "V6 stream, prefix or replay")
    return {"E":a, "L":b}


def path(r):
    return ROOT/"runs"/r["run"]/"step-00192.pt"


def job(f, other, cell):
    check(cell in CROSS, "cross endpoints only")
    arms = endpoints(f,other)
    m,c = [arms[key] for key in cell]
    return dict(label=f"V7-{f}-{other}-{cell}", feature=f, decay_pair=other, decay_cell=cell,
                adapter=f"v7_{f}_{other.lower()}_{cell.lower()}",
                init=str(path(m)),init_sha256=m["receipt"]["files"][path(m).name],
                content_init=str(path(c)),content_sha256=c["receipt"]["files"][path(c).name],
                parents=[m["run"],c["run"]], decay_plan=PLAN, v6_training=LOCK)


def spec():
    return dict(batch="V7.dev",common=COMMON,
                jobs=[job(f,p,c) for f in FEATURES for p in PAIRS for c in CROSS])


def validate(c):
    f,p,s = c["feature"],c["decay_pair"],c["decay_cell"]
    expected = {**COMMON,**tx.DEFAULTS,**job(f,p,s)}
    expect(c,**expected)
    check(set(c)<=set(expected)|tx.RUNTIME,"unexpected option")
    return endpoints(f,p)


def paired_stream(arms):
    # Raw files also contain outcomes. Only the first update must reproduce these.
    def records(row):
        log=path(row).parent/"inputs.jsonl.gz"
        check(digest(log)==row["actual"]["inputs_sha256"],"V6 input file")
        with gzip.open(log,"rt") as f:
            for i,line in enumerate(f):
                rec=json.loads(line)
                if i>=8:
                    rec.pop("ce")
                    check(len(rec["slots"][-1].pop("adapted_sha256"))==64,"projection hash")
                yield rec
    n=0
    for left,right in zip(records(arms["E"]),records(arms["L"]),strict=True):
        check(left==right,"changed training inputs")
        n+=1
    check(n==384,"incomplete V6 suffix")


def load(f, arms):
    paired_stream(arms)
    states = {}
    for letter,r in arms.items():
        p = path(r)
        check(p.resolve()==p and p.parent.parent==ROOT/"runs","canonical train output")
        files,h = receipt(p.parent,"train",r["label"])
        check(h==r["receipt"]["evidence"] and
              digest(p)==files[p.name]["sha256"]==r["receipt"]["files"][p.name],"V6 snapshot")
        state = torch.load(p,map_location="cpu",weights_only=False)
        expect(state,step=192,arch="m512+"+f,stream=r["origin"]["stream"])
        states[letter] = state["weights"]
        _,info = tx.build(states,f,letter*2)
        expect(info,weights=r["model_hash"])
    for names in (tx.MAP,tx.CONTENT):
        check(any(not torch.equal(states["E"][k],states["L"][k]) for k in names),"identical branch")
    return states


@torch.no_grad()
def evaluate(host, rows, c, out, start):
    arms = validate(c)
    check(len(rows)==384 and all(r["role"]=="design" and r["support_role"]=="bank"
                                 for r in rows),"V7 development only")
    f = c["feature"]
    model,info = tx.build(load(f,arms),f,c["decay_cell"])
    put(out,"exchange.json",info)
    result = tx.replay(host,rows,c,out,start,model.to(host.device),info["weights"])
    check(result["processed"]==384 and host.writes==0 and host.hits==768,"cache")
    return dict(result,exchange=info)


def verify_run(f, label, info, parents, crossed):
    d, = labels(label)
    files,h = receipt(d,"eval",label)
    c, result = tx.tp.ta.common(d,"eval",f)
    expect(c,panels=list(DEV),fields=list(FIELDS),micro_eval=4,require_cache=True)
    if crossed:
        validate(c)
        expect(result,exchange=info)
        check(read(d/"exchange.json")==info and
              files["exchange.json"]["sha256"]==digest(d/"exchange.json"),"V7 intervention")
        check(c["parents"]==parents,"V7 parents")
    else:
        check(c["parents"]==parents and Path(c["init"]).parent.name==parents[0],
              "V6 original source")
    expect(result,processed=384,predictions=1536,layouts=384,cache_hits=768,cache_writes=0,
           weights=info["weights"],panels={v:768 for v in DEV})
    for name in ("layouts.jsonl.gz",*[f"panel-{v}.jsonl" for v in DEV]):
        expect(files[name],sha256=digest(d/name))
    return dict(run=d.name,evidence=h,config=digest(d/"config.json"),adapter=c["adapter"],
                weights=info,parents=parents)


def audit(final=False):
    check(digest(EXP/"records/DECAY-EXCHANGE.md")==PLAN,"V7 plan")
    out = {}
    for f in FEATURES:
        for pair in PAIRS:
            arms = endpoints(f,pair)
            data = load(f,arms)
            hashes,residual = tx.exercise(data,f)
            runs = {}
            for cell in tx.CELLS:
                if cell in CROSS:
                    j = job(f,pair,cell)
                    validate({**COMMON,**tx.DEFAULTS,**j})
                    if not final:
                        continue
                    name, parents = j["label"], j["parents"]
                else:
                    row = arms[cell[0]]
                    name, parents = f'V6-dev-{f}-{row["cell"]}', [row["run"]]
                runs[name] = verify_run(f,name,hashes[cell],parents,cell in CROSS)
            out[f+"_"+pair] = dict(hashes=hashes,synthetic_residual=residual,runs=runs)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write-configs",action="store_true")
    g.add_argument("--out",type=Path)
    a=p.parse_args()
    results=audit(bool(a.out))
    if a.write_configs:
        if not SPEC.exists():
            new(SPEC,spec())
        check(read(SPEC)==spec(),"V7 spec changed")
        print(digest(SPEC),max(b["synthetic_residual"] for b in results.values()))
    else:
        check(read(SPEC)==spec() and a.out.parent==ROOT/"scores" and a.out.resolve()==a.out,"V7 outputs")
        a.out.mkdir()
        new(a.out/"summary.json",dict(config=digest(SPEC), command=sys.argv,
            code=digest(Path(__file__)),exchange=digest(Path(tx.__file__)),train=LOCK,
            plan=PLAN,results=results))
        print(a.out,digest(a.out/"summary.json"))


if __name__ == "__main__":
    main()
