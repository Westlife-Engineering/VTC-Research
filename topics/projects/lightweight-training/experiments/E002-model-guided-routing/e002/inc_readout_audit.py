"""Pre-J8 exploratory label preferences and D6.9 question-specific controls."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from .config import digest
from .inc_account import table
from .inc_label_stats import CODES, graph, evaluate, binary_filter, get_weights, TESTS
from .inc_diagnosis import rows
from .runlog import write_json


def natural(root, hashes):
    """J4 used per-image menus. Scores are conditional log odds over eight non-none labels."""
    data,items,group = {},{},defaultdict(list)
    cells,proof = rows(root/"summary/counterpart/cases.csv",hashes)
    for t in cells:
        i = t["pair_id"]
        z = {k:t[k] for k in ("pair_id","product","camera","bin","code","batch")}
        assert items.setdefault(i,z)==z
        odds = np.array([float(t[k]) for k in CODES])
        p = -np.logaddexp(0.,-odds)
        assert abs(np.exp(p).sum()-1.)<1e-6
        key = t["model"],t["arm"],"original",i,t["side"]
        assert key not in data
        data[key] = dict(t,p=p)
    assert len(items)==360
    for i,z in sorted(items.items()):
        group[z["product"],z["camera"]].append(i)
    edges=graph(items, group, binary_filter(root,hashes))
    main=[]
    for m in ("ad","qwen"):
        for arm in proof["arms"]:
            values = evaluate(data,edges,m,arm,"original")
            for name in ("all","equal_bin","no_QS_ZW","no_QS","both_yes"):
                eligible = [z for z in values if name=="all" or z[name]]
                prod,g,w = get_weights(eligible)
                for metric in TESTS:
                    x = np.array([z[metric] for z in eligible])
                    main.append(dict(model=m,arm=arm,subset=name,metric=metric,n=len(x),
                                     count=x.sum(),rate=x.mean(),weighted=w@x/len(prod)))
    return main


def split(root, hashes):
    read,metadata = rows(root/"summary/textkv/cases.csv",hashes)
    assert metadata["ss_decode_changes"]==0
    cases = defaultdict(dict)
    for r in read:
        a,i = r["arm"],r["pair_id"]
        assert i not in cases[a]
        cases[a][i] = r
    assert set(cases)==set(("SS","FF","FS","SF"))
    main = []
    for a,b in (("SS","SS"),("SF","SF"),("FS","FS"),("FF","FF"),("FF","SS"),("FF","SF")):
        task,loc = cases[a],cases[b]
        assert task.keys()==loc.keys() and len(task)==360
        valid = [i for i in loc if loc[i]["V_location_truth"]]
        assert len(valid)==328
        for i,x in task.items():
            assert all(x[k]==loc[i][k] for k in ("product","camera","code","batch","V_location_truth"))
        for rule in ("raw","batch_hit10","batch_hit5"):
            def alert(i):
                return int(task[i]["V_binary_pred"]=="Yes") if rule=="raw" else int(task[i][rule])
            def fp(i):
                return int(task[i]["N_binary_pred"]=="Yes") if rule=="raw" else int(task[i][rule.replace("hit","fp")])
            def success(i):
                return alert(i)*int(loc[i]["V_location"])*int(task[i]["V_type"])
            def normal(i):
                return (int(task[i]["N_binary"]) if rule=="raw" else 1-fp(i))*int(
                        task[i]["N_type"])*int(loc[i]["N_location"])
            if a==b and rule=="raw":
                assert all(int(task[i]["V_all"])==success(i) for i in valid)
                assert all(int(task[i]["N_all"])==normal(i) for i in task)
            main.append(dict(binary_type=a,location=b,rule=rule,n=360,complete=len(valid),
                        hit=sum(map(alert,task)),fp=sum(map(fp,task)),type_ok=sum(int(t["V_type"]) for t in task.values()),
                        location_ok=sum(int(loc[i]["V_location"]) for i in valid),
                        V_all=sum(map(success,valid)),N_all=sum(map(normal,task)),
                        both_all=sum(normal(i)*success(i) for i in valid)))
    return main


def run(root,out):
    assert not out.exists()
    hashes={}
    data = dict(original=natural(root,hashes),split=split(root,hashes))
    out.mkdir()
    for name,records in data.items():
        table(out/(name+".csv"),records)
    write_json(out/"audit.json",dict(source=str(root),module=digest(__file__),inputs=hashes,
        sha={f.name:digest(f) for f in out.glob("*.csv")},
        note="Exploratory J4 per-image menus. Neither pair nor opposite truth used at inference. "
             "D6.9 question policy uses complete observed answers, two selection paths charged."))
    print({k:len(v) for k,v in data.items()})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
