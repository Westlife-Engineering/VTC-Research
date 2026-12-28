"""C5. Check the deployed policy against the B5 CPU selector and individual GPU arms."""
from collections import Counter
import csv
from io import StringIO
from pathlib import Path

from .frozen_policy import BASE, MODEL, read_policy
from .locks import digest
from .matched_replay import _read_lines
from .records import REGISTER, ROOT, RUNS, labels, read

OPTIONS=("action_near","action_second")
POLICY="policy_image"
DEV=("dev1","dev2")


def verify_file(d,files):
    reg=read(REGISTER/(d.name+".json"))
    assert reg["status"]=="passed" and reg["evidence"][0]["sha256"]==digest(d/"evidence.json")
    ev=read(d/"evidence.json")
    for name in files:
        assert digest(d/name)==ev[name]["sha256"], name


def choices():
    read_policy(MODEL)
    d=RUNS/BASE
    verify_file(d,("score/model.json",*[f"score/{panel}.decisions.json" for panel in DEV]))
    result={}
    for panel in DEV:
        source=ROOT/"manifests"/(panel+".jsonl")
        dec=read(d/"score"/(panel+".decisions.json"))
        assert dec["model_sha256"]==MODEL and dec["manifest_sha256"]==digest(source)
        for r,choice in zip(_read_lines(source),dec["choices"]["image"],strict=True):
            vid=r["view_id"]
            assert vid not in result and len(choice)==3 and choice[0] in OPTIONS and len(set(choice))==1
            result[vid]=panel,choice[0],r
    assert len(result)==384
    return result


def extract(d,plan):
    verify_file(d,("config.json","request.json","pred.jsonl","layouts.jsonl.gz","result.json"))
    cfg=read(d/"config.json")
    assert read(d/"request.json")["config_sha256"]==digest(d/"config.json")
    assert cfg["fields"]==["vis","type","loc"] and cfg["micro_eval"]==3
    assert cfg["slots"]==[0] and cfg["ref_k"]==[16] and cfg["k"]==70
    assert set(DEV)<=set(cfg["panels"]) and all(digest(p)==s for p,s in cfg["manifests"].items())
    assert cfg["init_sha256"]==digest(cfg["init"])
    if POLICY in cfg["routes"]:
        assert cfg["action_sha256"]==MODEL and BASE in cfg["parents"]
    pred=_read_lines(d/"pred.jsonl")
    data={}
    for idx,layout in enumerate(_read_lines(d/"layouts.jsonl.gz")):
        assert layout["id"]==idx
        vid=layout["view_id"]
        name=layout["route"]
        items=[next(pred) for _ in range(3)]
        if vid not in plan or name not in (*OPTIONS,POLICY):
            continue
        panel,want,r=plan[vid]
        if name in OPTIONS and name!=want:
            continue
        ref,q=layout["slots"]
        assert q["meta"]["name"]==want and len(q["idx"])==70 and len(ref["idx"])==16
        if name==POLICY:
            assert q["meta"].pop("policy")==POLICY and q["meta"].pop("action_sha256")==MODEL
        key=vid,name
        assert key not in data
        for p,field in zip(items,cfg["fields"],strict=True):
            assert p["field"]==field and p["adapter"]==cfg["adapter"]
            assert p["layout_id"]==idx and p["view_id"]==vid and p["route"]==name and p["run_id"]==d.name
            assert p["question_id"]==r["questions"][field]["question_id"] and p["group_id"]==r["group_id"]
            assert p["kq"]==70 and p["kr"]==[16] and p["kextra"]==0
            for field in ("route","layout_id","run_id"):
                del p[field]
        data[key]=(layout["slots"],layout["positions"],items)
    assert next(pred,None) is None
    return data


def compare(a,b,plan):
    x,y=labels(a,b)
    assert read(x/"result.json")["weights"]==read(y/"result.json")["weights"]
    source=extract(x,plan)
    target=extract(y,plan) if x!=y else source
    counts=Counter()
    for vid,(panel,want,r) in plan.items():
        before,after=source[vid,want],target[vid,POLICY]
        assert before[0]==after[0], (a,b,vid,"slot contents or coordinates")
        assert before[1]==after[1], (a,b,vid,"M-RoPE")
        assert before[2]==after[2], (a,b,vid,"request, choice or logits")
        counts[panel,want]+=1
    for panel in DEV:
        n=sum(counts[panel,s] for s in OPTIONS)
        assert n==192
        yield dict(manual=a,manual_run=x.name,policy=b,policy_run=y.name,panel=panel,
                   near=counts[panel,OPTIONS[0]],second=counts[panel,OPTIONS[1]],queries=n*3,
                   first_changes=0,logit_changes=0,exact=True)


def collect():
    plan=choices()
    for adapter in ("m512","e1_map"):
        yield from compare("B5-"+adapter+"-1","B5d-"+adapter,plan)
    for model in ("mlp","map"):
        for route in ("wide",*OPTIONS,POLICY):
            label="C5-dev-"+model+"-"+route
            yield from compare(label,label,plan)


def contrasts():
    for model in ("mlp","map"):
        for n in (1,2):
            d=labels(f"S{n}-C5-{model}")[0]
            verify_file(d,("score/paired.csv","score/interaction.csv"))
            for kind,k,stat in [("paired","pair","delta"),("interaction","contrast","interaction")]:
                with (d/"score"/(kind+".csv")).open() as file:
                    for v in csv.DictReader(file):
                        name=v[k]
                        if not (name.startswith("select_") or name.startswith("policy_")):
                            continue
                        tag=(v["mode"],v["subset"],v["field"],v["metric"])
                        if tag not in {("first","visible","singles","accuracy"),
                                       ("first","visible","vis","accuracy"),
                                       ("first","normal","vis","alarm"),
                                       ("first","invisible","vis","alarm"),
                                       ("constrained","visible","type_loc","specific_top1"),
                                       ("margin","visible_vs_both","vis","auroc")}:
                            continue
                        yield dict(score_run=d.name,model=model,panel="dev"+str(n),comparison=name,
                                   mode=tag[0],subset=tag[1],field=tag[2],metric=tag[3],n=v["n"],
                                   delta=v[stat],lo=v["lo"],hi=v["hi"],
                                   rescued=v.get("rescued",""),lost=v.get("lost",""))


def export(name,rows):
    target=Path("results")/(name+".csv")
    f=StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    binary=f.getvalue().encode()
    if target.exists():
        assert binary==target.read_bytes(),target
    else:
        with target.open("xb") as f:
            f.write(binary)
    print(target,len(rows),digest(target))


if __name__=="__main__":
    export("tuned_actions_replay",list(collect()))
    export("tuned_actions_paired",list(contrasts()))
