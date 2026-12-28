"""A6d. Paired answer effects of three components of a visual update."""
import argparse
from pathlib import Path
import sys

import numpy as np

from . import fit_choice as fc, fit_offset as fo, fit_read
from .fit_deployment import observe
from .locks import ROOT, digest
from .offset_intervention import BITS
from .records import EXP, RUNS, read, new
from .score_io import FIELDS, check, load_manifest, load_predictions


ARCHES = tuple(fo.audit.PARAMS)
FACTORS = ("shared", "object", "spatial")
COUNT = ("singles", "vis_alarm", "type_hit", "loc_hit", "type_strict", "loc_strict", "joint_strict")


def raw(name, info, questions, lookup, tok, files):
    d = RUNS / info["run"]
    card = read(fo.audit.REGISTER / (d.name + ".json"))
    check(card["status"] == "passed" and card["label"] == name and
          card["evidence"][0]["sha256"] == digest(d / "evidence.json") == info["evidence"] and
          digest(d / "config.json") == card["config_hash"] == info["config"], "unmatched run "+name)
    ledger = read(d / "evidence.json")
    c = read(d / "config.json")
    arms = load_predictions([d/"pred.jsonl"], questions, files)
    expected = {(c["adapter"], route) for route in c["routes"]}
    check(arms.keys() == expected and files[-1]["sha256"] == ledger["pred.jsonl"]["sha256"],
          "prediction coverage or SHA "+name)
    out = {}
    for j, route in enumerate(c["routes"]):
        if route not in fo.BASES and not name.startswith("A6d-"):
            continue
        arm = arms[c["adapter"], route]
        for qid, p in arm.items():
            row, _, q = questions[qid]
            check(p["run_id"] == d.name and p["object_id"] == row["object_id"] and
                  p["layout_id"] == lookup[qid]*len(c["routes"]) + j and
                  p["option_order"] == [q["option_ids"][x] for x in q["letters"]] and
                  p["pred"] == tok.decode([p["first_id"]], skip_special_tokens=False) and
                  (p["kq"], p["kr"], p["kextra"]) == (c["k"], [16], 0), "prediction metadata "+name)
        out[route] = arm
    return out


def compare(a, b):
    check(a.keys() == b.keys() and a, "question mismatch")
    for qid, p in a.items():
        q = b[qid]
        check(all(p[k] == q[k] for k in ("first_id","pred","logits","length","option_order")),
              "VS score or answer drift "+qid)


def collect(path, preflight):
    audit = read(path)
    names = {fo.vs(k, a) for k in fo.BUDGETS for a in ("none", *ARCHES)}
    if not preflight:
        names.update(fo.label(k, b, a) for k in fo.BUDGETS for b in fo.BASES for a in ARCHES)
    check(audit["preflight"] is preflight and audit["runs"].keys() == names and
          audit["dev_inputs"] == 1536 and audit["template_summary"] == fo.SUMMARY and
          (preflight or (audit["verified_probes"] == 64 and audit["script"] == digest(fo.__file__)
                         and audit["specs"] == {str(k):digest(EXP/"configs"/f"a6d-{k}.json")
                                               for k in fo.BUDGETS})), "input audit")
    rows, questions, files = [], {}, []
    for panel in fo.DEV:
        data, qs, meta = load_manifest(ROOT/"manifests"/(panel+".jsonl"), FIELDS, files)
        check(meta["groups"] == 192 and not qs.keys() & questions.keys() and
              files[-1]["sha256"] == fo.audit.LOCKS[panel] == audit["manifests"][panel], "panel")
        rows.extend(data)
        questions.update(qs)
    lookup = {r["questions"][f]["question_id"]:i for i,r in enumerate(rows) for f in FIELDS}
    check(len(lookup) == len(questions) == 1536 and len({r["group_id"] for r in rows}) == 384, "ids")
    tok = fit_read.tokenizer()
    obs = {}
    for k in fo.BUDGETS:
        def load(name):
            return raw(name, audit["runs"][name], questions, lookup, tok, files)
        ref = load(fo.vs(k, "none"))
        for a in ARCHES:
            target = load(fo.vs(k, a))
            for b in fo.BASES:
                if preflight:
                    arms = {"none":ref[b], "native":target[b]}
                else:
                    current = load(fo.label(k,b,a))
                    arms = {m:current[b+"__"+m] for m in fo.MODES}
                    compare(arms["none"], ref[b])
                    compare(arms["native"], target[b])
                for mode, preds in arms.items():
                    obs[k,b,a,mode] = [observe(row,preds) for row in rows]
            print("matched", k, a, flush=True)
    return rows, obs, files


def contrasts(x):
    """Each vector contains the observed value, joint bootstrap, then individual scores."""
    z = {BITS[m]:v for m,v in x.items()}
    check(z.keys() == set(range(8)), "incomplete factorial")
    yield "all", "full", z[0], z[7]
    total = 0
    for factor in FACTORS:
        i = BITS[factor]
        others = [BITS[k] for k in FACTORS if k != factor]
        base = (0, *others, 7-i)
        for j in base:
            yield factor, f"add_{j}", z[j], z[j+i]
        for key, weight in (("mean", (1,1,1,1)), ("shapley", (2,1,1,2))):
            left = sum(w*z[j] for w,j in zip(weight,base))/sum(weight)
            right = sum(w*z[j+i] for w,j in zip(weight,base))/sum(weight)
            if key == "shapley":
                total = total + (right-left)
            yield factor, key, left, right
    check(np.allclose(total,z[7]-z[0],atol=1e-12,rtol=1e-12), "Shapley sum")


def analyze(rows, obs, draws=fc.DRAWS, seed=fc.SEED):
    from .score_compare import auc_replicates
    cells = list(obs)
    check(set(obs)=={(k,b,a,m) for k in fo.BUDGETS for b in fo.BASES
                     for a in ARCHES for m in fo.MODES} and
          all(len(v)==len(rows) for v in obs.values()), "unpaired data")
    status = np.array([row["visibility"] for row in rows])
    category = np.array([row["category"] for row in rows])
    counts,effects,interactions = [],[],[]
    for panel, ii in (("pooled",np.arange(len(rows))), ("dev1",np.arange(192)), ("dev2",np.arange(192,384))):
        check(len(np.unique(category[ii]))==24, "product support")
        weights = fc.product_matrix(category[ii], draws, seed)
        for subset,metrics in (("all",("ce","auc","invalid")),
                               ("visible", ("ce",*COUNT)), ("normal",("ce","vis_alarm")),
                               ("invisible",("ce","vis_alarm"))):
            keep = np.ones(len(ii),dtype=bool) if subset=="all" else status[ii]==subset
            ids = ii[keep]
            w = weights[:,keep]
            check(np.all(w.sum(axis=1)>0), "empty product resample")
            w = w/w.sum(axis=1,keepdims=True)
            for metric in metrics:
                meta = dict(panel=panel,subset=subset,metric=metric,n=len(ids),
                            products=len(np.unique(category[ids])))
                binary = metric in COUNT
                field = "vis_score" if metric=="auc" else metric
                x = np.array([[obs[cell][i][field] for cell in cells] for i in ids],dtype=float)
                check(np.isfinite(x).all(), "score")
                if metric=="auc":
                    point,samples = auc_replicates(x,status[ids]=="visible",category[ids],draws,seed)
                else:
                    point,samples = x.mean(axis=0),w@x
                check(samples.shape==(draws,len(cells)), "resamples")
                matrix = np.vstack((point, samples, x if binary else np.empty((0,len(cells)))))
                data = dict(zip(cells,matrix.T,strict=True))
                for j,(k,b,a,m) in enumerate(cells):
                    counts.append(dict(**meta,k=k,route=b,arch=a,mode=m,value=point[j],
                                       count=int(x[:,j].sum()) if binary or metric=="invalid" else None))
                for k in fo.BUDGETS:
                    for b in fo.BASES:
                        reference = {}
                        for a in ("m512",*(a for a in ARCHES if a!="m512")):
                            states = {m:data[k,b,a,m] for m in fo.MODES}
                            for f,kind,before,after in contrasts(states):
                                item = dict(**meta,k=k,route=b,arch=a,factor=f,kind=kind)
                                d = after-before
                                lo,hi = fc.ci(d[1:1+draws])
                                pair = binary and kind not in ("shapley","mean")
                                up = int((d[1+draws:]>0).sum()) if pair else None
                                down = int((d[1+draws:]<0).sum()) if pair else None
                                if pair:
                                    check(np.isclose(d[0]*len(ids),up-down), "transition counts")
                                effects.append(dict(**item,before=before[0],after=after[0],
                                                    delta=d[0],lo=lo,hi=hi,up=up,down=down))
                                if a=="m512":
                                    reference[f,kind] = d
                                else:
                                    diff = d - reference[f,kind]
                                    lo,hi = fc.ci(diff[1:1+draws])
                                    interactions.append(dict(**item,minus="m512",delta=diff[0],lo=lo,hi=hi))
        print("scored",panel,flush=True)
    return dict(counts=counts,effects=effects,interactions=interactions)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audit",type=Path,required=True,help="fit_offset summary.json")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--preflight",action="store_true")
    a = p.parse_args()
    proof = digest(a.audit)
    rows,obs,files = collect(a.audit,a.preflight)
    tables = {} if a.preflight else analyze(rows,obs)
    check(digest(a.audit)==proof,"audit changed")
    a.out.mkdir()
    outputs = {}
    for name,table in tables.items():
        fc.save(a.out,name,table)
        outputs[name+".csv"] = digest(a.out/(name+".csv"))
    code = ["offset_quality","fit_choice","fit_offset","fit_deployment","score_compare",
            "fit_read","network_rank","offset_intervention","score_io"]
    new(a.out/"summary.json",dict(preflight=a.preflight,audit=str(a.audit),audit_sha256=proof,
                            argv=sys.argv,files=files,seed=fc.SEED,draws=fc.DRAWS,
                            modules={m:digest(EXP/"lt"/(m+".py")) for m in code},
                            numpy=np.__version__,bits=BITS,outputs=outputs))
    print("verified",a.out,digest(a.out/"summary.json"))


if __name__=="__main__":
    main()
