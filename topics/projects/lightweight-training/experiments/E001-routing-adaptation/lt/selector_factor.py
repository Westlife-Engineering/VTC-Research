"""Matched VS1/VS2 training and deployment interactions with common product draws."""
import csv
import sys
from pathlib import Path

import numpy as np

from . import selector_audit as vs
from .locks import digest
from .records import read, REGISTER, ROOT, RUNS
from .score import bootstrap, interval
from .score_compare import auc_replicates, tie_sensitivity
from .score_io import FIELDS, check, load_manifest, load_predictions

DRAWS = 2000
SEED = 20261228
AUDIT = "e081b0d7f371c1471c55e9ead44879913918dd0380b354b957f090aa4723599d"


def get_inputs(d):
    check(digest(d/"summary.json")==AUDIT, "use the verified selector audit")
    q = read(d/"summary.json")
    check(q["changed_first"]==q["changed_scores"]==0 and q["groups"]==384 and
          digest(d/"outcomes.csv")==q["outputs"]["outcomes.csv"], "endpoint checks")
    with (d/"outcomes.csv").open() as source:
        flags = list(csv.DictReader(source))
    index = {(int(r["k"]),r["adapter"],r["route"],r["group"]):r for r in flags}
    check(len(index)==len(flags)==31488,"VS1/2 group join")
    files, rows, questions = [], [], {}
    for p in ("dev1","dev2"):
        panel, qs, _ = load_manifest(ROOT/"manifests"/(p+".jsonl"),FIELDS,files,1)
        check(len(panel)==192 and questions.keys().isdisjoint(qs), "panel overlap")
        rows.extend(panel)
        questions.update(qs)
    locks = {v["path"]:v["sha256"] for v in q["files"]}
    check(all(locks[v["path"]]==v["sha256"] for v in files), "parent manifest")
    for k in vs.ROUTES:
        preds = []
        for run in q["runs"]:
            if run["k"] != k or not run["label"].startswith(("VS1-","VS2-dev-")):
                continue
            path = RUNS/run["run_id"]/"pred.jsonl"
            check(read(REGISTER/(run["run_id"]+".json"))["status"]=="passed" and
                  digest(path)==run["hashes"]["pred.jsonl"],"prediction lock")
            preds.append(path)
        arms = load_predictions(preds, questions, [])
        keys = [(t,r) for t in ("m512","none",*vs.TRAIN[k]) for r in vs.ROUTES[k]]
        def model(t):
            return t if t in ("m512","none") else f"vs2_{k}_"+t.replace("-","_")
        check(set(arms)=={(model(t),r) for t,r in keys}, "train/deploy cells")
        stats = []
        for row in rows:
            gid = row["group_id"]
            f = [index[k,model(t),r,gid] for t,r in keys]
            check(all(a["visibility"]==row["visibility"] and a["product"]==row["category"] for a in f),
                  "wrong product")
            def flag(field):
                check(all(a[field] in ("True","False") for a in f),field)
                return np.array([a[field]=="True" for a in f],dtype=float)
            def logits(question):
                return np.array([arms[model(t),r][question["question_id"]]["logits"] for t,r in keys])
            vis = row["questions"]["vis"]
            x = logits(vis)
            options = [vis["option_ids"][letter] for letter in vis["letters"]]
            obs = dict(alarm=flag("alarm"),auc=x[:,options.index("Yes")]-x[:,options.index("No")])
            if row["visibility"]=="visible":
                for z in ("singles","loc","type","forced_both"):
                    obs[z]=flag(z)
                for z in ("type","loc"):
                    question = row["questions"][z]
                    obs[z+"_unique"] = tie_sensitivity(question,logits(question))["strict_top1"]
                obs["both_unique"]=obs["type_unique"] & obs["loc_unique"]
                check((obs["both_unique"]<=obs["forced_both"]).all(),"unique intersection")
            stats.append(obs)
        yield k,keys,rows,stats


def comparisons(k,keys):
    def e(t,r):
        return np.eye(len(keys))[keys.index((t,r))]
    for a,b in (("selector","wide"), ("selector","div"), ("div","wide"), ("r69-1s","wide"),
                ("selector","r69-1s"), (("pool" if k==16 else "full"),"wide")):
        aa, ab, ba, bb = e(a,a),e(a,b),e(b,a),e(b,b)
        gap0 = e("m512",a)-e("m512",b)
        contrasts = {
            "A1":(e("m512",b),e("m512",a)), "own":(bb,aa),
            "after_minus_before":(gap0,aa-bb),
            "deploy_train_a":(ab,aa), "deploy_train_b":(bb,ba),
            "train_deploy_a":(ba,aa), "train_deploy_b":(bb,ab),
            "match":(ba-bb,aa-ab),
            "train_only_a":(e("m512",a),aa),
            "train_only_b":(e("m512",b),bb)}
        for name,(old,new) in contrasts.items():
            yield a,b,name,old,new


def summarize(k,keys,rows,stats):
    contrasts=list(comparisons(k,keys))
    old,new=(np.asarray([z[i] for z in contrasts]) for i in (3,4))
    for panel,indices in (("dev1",range(192)), ("dev2",range(192,384)), ("pooled",range(384))):
        for sub in ("visible","normal","invisible","all"):
            ids = [i for i in indices if sub=="all" or rows[i]["visibility"]==sub]
            products = [rows[i]["category"] for i in ids]
            metrics = ["auc"] if sub=="all" else [z for z in stats[ids[0]] if z!="auc"]
            for m in metrics:
                x = np.asarray([stats[i][m] for i in ids],dtype=float)
                if m=="auc":
                    mask = np.array([rows[i]["visibility"]=="visible" for i in ids])
                    mu,reps = auc_replicates(x,mask,products,DRAWS,SEED)
                else:
                    mu,reps = x.mean(0),bootstrap(x,products,DRAWS,SEED)
                before,after = old@mu,new@mu
                draws = reps@(new-old).T
                diff = x@(new-old).T
                for j,(a,b,name,left,right) in enumerate(contrasts):
                    meta = dict(k=k,panel=panel,a=a,b=b,contrast=name,subset=sub,metric=m,
                                n=len(ids),products=len(set(products)))
                    changes={}
                    if m!="auc" and left.sum()==right.sum()==1:
                        changes=dict(up=int((diff[:,j]>0).sum()),down=int((diff[:,j]<0).sum()))
                        check(changes["up"]-changes["down"]==round((after[j]-before[j])*len(ids)),
                              "paired transition")
                    yield dict(**meta,before=before[j],after=after[j],delta=after[j]-before[j],
                               **interval(draws[:,j]),**changes)


def main():
    tab=[r for args in get_inputs(Path(sys.argv[1])) for r in summarize(*args)]
    check(len(tab)==2*3*60*11,"factor grid incomplete")
    writer=csv.DictWriter(sys.stdout,fieldnames=list(tab[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(tab)


if __name__=="__main__":
    main()
