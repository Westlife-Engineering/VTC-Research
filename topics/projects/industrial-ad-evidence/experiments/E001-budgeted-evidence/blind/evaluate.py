"""A separate, post-commit scoring job for the Q6 development exercise."""
from pathlib import Path
import hmac
import json
from common import OUT,save
from scorecard import parents,table
from blind.guard import PRODUCTS,COUNTS,PHASES,SIZES,PIN,parent,fetch,dump,digest,require
from blind.checks import validate

LABELS = ("Q6a-screen","Q6a-detail","Q6b-unit","Q6b-online","Q6b-reverse","Q6c-unit")


def receipt(ref,name):
    path,hashes = ref
    raw = (path/name).read_bytes()
    require(hashes[name]["sha256"]==digest(raw),"changed artifact")
    return json.loads(raw)


def codecheck(ref,files):
    path,_ = ref
    hashes = receipt(ref,"source.json")
    for name in files:
        rel = f"blind/{name}.py"
        require(hashes[rel]==digest((path/"source"/rel).read_bytes())==
                digest((Path(__file__).parent/(name+".py")).read_bytes()),"source revision mismatch")


def accept():
    runs = parents()[:6]
    source,detail,trial,fwd,rev,unit = [parent(j,k) for j,k in zip(runs,LABELS,strict=True)]
    receipt0 = receipt(source,"summary.json")
    require(receipt0["locks"]==PIN and receipt0["audit"]["distinct_rgb"]==746,"screen identity")
    close = receipt(detail,"summary.json")
    require(close["source"]==runs[0] and close["full_3"]==0,"screen conflict")
    panel = fetch(source,"panel.json")
    panel_hash = source[1]["panel.json"]["sha256"]
    require(panel_hash==receipt0["panel"],"panel changed")
    worker = receipt(trial,"summary.json")["worker"]
    require(receipt(unit,"summary.json")["tests"]>=9 and receipt(unit,"summary.json")["worker"]==worker,"test gate")
    codecheck(unit,("checks","guard","worker"))
    codecheck(source,("guard","export"))
    previous = None
    verified = []
    for order,chain,inputs in (("forward",fwd,runs[:3]),("reverse",rev,runs[:4])):
        codecheck(chain,("guard","worker","launcher","runner"))
        cfg = receipt(chain,"config.json")
        require(cfg["parent_run_ids"]==inputs and cfg["manifest_sha256"]==panel_hash,"wrong lineage")
        expected = dict(order=order,source=runs[0],worker=worker,panel=panel_hash,previous=previous)
        proof = fetch(chain,"sealed.json")
        results = proof.pop("results")
        require(proof==expected,"score provenance")
        previous = chain[1]["sealed.json"]["sha256"]
        require(receipt(chain,"summary.json")["seal"]==previous,"commit mismatch")
        verified.append(results)
    values = validate(panel,*verified)
    witness = dump(OUT/"ready.json",dict(runs=runs,worker=worker,panel=panel_hash,
                ordered_predictions=[x[1]["sealed.json"]["sha256"] for x in (fwd,rev)],accepted=len(values)))
    return source,panel,values,witness,receipt0


def open_key(source,panel,receipt0):
    labels = fetch(source,"private/labels.json")
    key = bytes.fromhex(fetch(source,"private/shuffle.json")["secret"])
    require(digest(key)==receipt0["key_commit"],"shuffle key")
    def token(scope,value):
        return hmac.digest(key,(scope+"|"+value).encode(),"sha256").hex()[:32]
    require(set(labels)=={v for b in panel for v in b["items"]},"join coverage")
    for k in ("original","group"):
        require(len({r[k] for r in labels.values()})==len(labels),"reused group")
    require(panel==sorted(panel,key=lambda d:token("batch-order",d["batch"])),"batch permutation")
    products = set()
    for b in panel:
        p = labels[b["items"][0]]["product"]
        require(p in PRODUCTS and token("batch",p)==b["batch"],"product permutation")
        products.add(p)
        start = 0
        for role,n in zip(PHASES,(*SIZES,COUNTS[PRODUCTS.index(p)]),strict=True):
            part = b["items"][start:start+n]
            require(len(part)==n and part==sorted(part,key=lambda v:token("order",v)),"role permutation")
            for t in part:
                r = labels[t]
                require(token("request",r["original"])==t and r["batch"]==b["batch"] and
                        r["role"]==role and r["product"]==p,"join identity")
                require(role=="dev" or not r["label"],"abnormal support")
            start+=n
    require(products==set(PRODUCTS),"batch set")
    return labels


def main():
    # No label mapping or private permutation is opened until the pre-join witness exists.
    source,panel,values,witness,meta = accept()
    labels = open_key(source,panel,meta)
    require(set(values)=={t for t,r in labels.items() if r["role"]=="dev"},"dev coverage")
    report = []
    for p in (*PRODUCTS,"total"):
        ids = [t for t in values if p=="total" or labels[t]["product"]==p]
        def count(fn):
            return sum(bool(fn(values[t],labels[t])) for t in ids)
        row = dict(product=p,dev=len(ids),normal=count(lambda v,r:not r["label"]),
                   positives=count(lambda v,r:r["label"]),tiny=count(lambda v,r:r["tiny"]),
                   adaptive_calls=count(lambda v,r:v["call"]),fixed_fine=len(ids),
                   fixed_only=count(lambda v,r:v["fixed"] and not v["adaptive"]),
                   adaptive_only=count(lambda v,r:v["adaptive"] and not v["fixed"]))
        for arm in ("fixed","adaptive"):
            row[arm+"_tp"] = count(lambda v,r:r["label"] and v[arm])
            row[arm+"_fp"] = count(lambda v,r:not r["label"] and v[arm])
            row[arm+"_tiny"] = count(lambda v,r:r["tiny"] and v[arm])
        report.append(row)
    total = report[-1]
    require([total[k] for k in ("dev","normal","positives","tiny")]==[506,231,275,213],"denominator")
    table("rehearsal.csv",report)
    save("summary.json",dict(acceptance=witness,runs=parents()[:6],totals=total,alerts_reconciled=506,
         online_records=1012,reverse_records=1518,mismatches=0,exposure="Q6 simulation. Only dev and prior development normals."))


if __name__=="__main__":
    main()
