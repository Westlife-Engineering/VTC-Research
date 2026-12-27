"""X04h. Join frozen X04g extra-only assignments to X04d sublibrary scores."""
from itertools import combinations
import csv
import numpy as np
from scipy.stats import rankdata
from common import parent_file,save,expired
from scorecard import read,parents,metric,dump_metrics,table

KEYS="m14 m14_hit tiny_roc05 auc_all normal_peak cut micro fp tp tiny_hit win".split()
SUM="micro fp tp tiny_hit win".split()


def read_csv(job,name):
    return list(csv.DictReader(parent_file(job,name+".csv").open()))


def main():
    choices,census=parents()[:2]
    cfg=read(choices)
    ids=cfg["refs"];P=cfg["products"]
    library=read(census)["index"]
    for p in P:
        origin=read(library[p])["index"][p]
        assert ids[p]==read(origin,"design.json")["refs"]
    subsets=[sum(1<<i for i in row) for row in combinations(range(8),4)]
    loss={(r["product"],int(r["bits"])):r for r in read_csv(choices,"losses")}
    rules=[k for k in next(iter(loss.values())) if k not in ("product","bits")]
    trace=read_csv(choices,"capacity")
    for r in trace:
        n=int(r["size"])
        b=int(r["usable"])
        i=int(r["query"])-1
        assert b.bit_count()==n and b&int(r["candidate"])==b and b&(1<<i)==0
        assert n==3 if r["rule"]=="equal3" else n in (3,4)
    assert len(trace)==6*70*28
    observed={(r["product"],r["support"],int(r["bits"])):r for r in read_csv(census,"all") if r["arm"]=="U"}
    assert len(observed)==6*2*255
    table_rows=[];stat=[];details=[];metrics=[]
    for scope in ("local","global"):
        for p in P:
            expired()
            values={z:observed[p,scope,z] for z in subsets+[255]}
            actual=np.array([float(values[z]["m14"]) for z in subsets])
            for rule in rules:
                pred=np.array([-float(loss[p,z][rule]) for z in subsets])
                assert cfg["methods"][p][rule]==subsets[pred.argmax()]
                corr=np.corrcoef(rankdata(pred),rankdata(actual))[0,1]
                stat.append(dict(product=p,support=scope,rule=rule,rank_corr=corr,
                                best_ties=int((pred==pred.max()).sum())))
            items={name:[z] for name,z in cfg["methods"][p].items()}
            items["uniform"]=subsets
            items["far_mean"]=[cfg["methods"][p][f"far{j}"] for j in range(1,9)]
            for name,entries in items.items():
                rec={k:np.mean([float(values[z][k]) for z in entries]) for k in KEYS}
                frac=np.mean([bool(z&2) for z in entries])
                details.append(dict(support=scope,product=p,method=name,n_queries=len(entries),
                    mask=entries[0] if len(entries)==1 else None,slot2=frac,
                    gain_random=rec["m14"]-actual.mean(),**rec))
        for name in items:
            rows=[r for r in details if r["method"]==name and r["support"]==scope]
            assert len(rows)==6
            sums={k:(np.sum if k in SUM else np.mean)([r[k] for r in rows]) for k in KEYS}
            delta=np.array([r["gain_random"] for r in rows])
            leave=(delta.sum()-delta)/5
            rho=[r["rank_corr"] for r in stat if r["rule"]==name and r["support"]==scope]
            table_rows.append(dict(support=scope,method=name,**sums,delta=delta.mean(),
                positive=(delta>1.e-10).sum(),low=leave.min(),high=leave.max(),
                drop_cap=leave[P.index("bottle_cap")],rho=np.mean(rho) if rho else None))
            print(scope,name,round(sums["m14"],4),round(sums["micro"],2),round(sums["fp"],2),round(delta.mean(),4))
            metrics.append(metric("X04h","six-dev",scope+"."+name,"m14",sums["m14"],"fraction","aggregate.csv"))
    table("aggregate.csv",table_rows)
    table("individual.csv",details)
    table("ranks.csv",stat)
    dump_metrics(metrics)
    save("summary.json",dict(selection=choices,census=census,n_candidates=70,
         trace=len(trace),products=P,
         baseline="Uniform average of every four-subset for each product, U background always eight.",
         rank_corr="Spearman correlation between negative extra-only loss and dev m14, no tuning."))


if __name__=="__main__":
    main()
