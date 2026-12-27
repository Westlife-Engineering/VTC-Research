"""D35. Stratify threshold-mediated losses by the original L/B/U decision."""
from collections import Counter,defaultdict
import csv
import os
from pathlib import Path
import sys

import diffuse_replay as dr
import impact
from paired import check,label
from runio import rows,product
import study as st
from tables import output


TARGETS=["G34","R19","G06","G35"]
PARENTS=[*TARGETS,"S35","I35"]
OUTPUTS=["summary.json","region.csv","groups.csv","products.csv"]
METRICS=("images","set_change","order_change","score_change","rescued","lost","same_set_rescued",
         "same_set_lost","fixed_alarm_flip","threshold_only_flip","threshold_canceled","all_gain","all_loss")
BRANCHES=("L","B","U")


def comparisons():
    for h in dr.HIGH:
        for mode in dr.MODES[1:]:
            yield dr.name(h,mode),dr.name(h,"local")


def change(x,y,cut_x,cut_y,positive):
    """Report a rescue iff the new call is correct. Changed thresholds apply to the entire product."""
    check(y.branch in BRANCHES,"unknown region")
    if y.branch!="B":
        check((x.position,x.order,x.selection,x.score,x.hit,x.defect)==
              (y.position,y.order,y.selection,y.score,y.hit,y.defect),"non-B movement")
    obj=impact.attributes(x,y,cut_x,cut_y,positive)
    d={k:int(obj[k]) for k in METRICS}
    fixed=x.score>cut_y
    initial=y.score>cut_y
    final=x.score>cut_x
    d.update(fixed_rescued=int(fixed!=initial and fixed==positive),
             fixed_lost=int(fixed!=initial and fixed!=positive),
             rescued_at_recalibration=int(fixed==initial and final!=initial and final==positive),
             lost_at_recalibration=int(fixed==initial and final!=initial and final!=positive),
             call=int(final),old_call=int(initial))
    check(d["fixed_rescued"]+d["fixed_lost"]==d["fixed_alarm_flip"] and
          d["rescued_at_recalibration"]+d["lost_at_recalibration"]==d["threshold_only_flip"],"transition")
    return d


def main(path):
    state=st.get(path)
    cfg=state["config"]
    check(cfg["name"]=="D35" and cfg["parents"]==PARENTS and cfg["pred"]==TARGETS and
          cfg["samples"]==["A","calibration"] and os.environ["CUDA_VISIBLE_DEVICES"]=="","D35 roles")
    check({s:st.sha(st.manifest(s)) for s in cfg["samples"]}==state["samples"],"manifest")
    for i,tag in enumerate(PARENTS):
        root,f,accepted,_=st.info(tag)
        check(root.name==state["parents"][i] and accepted["receipt"]==state["receipts"][tag]
              and f["samples"]==state["samples"],"source")
        if tag in ("S35","I35"):
            check(all(f["receipts"][t]==state["receipts"][t] for t in TARGETS),"wrong score lineage")
            if tag=="I35":
                check(f["receipts"]["S35"]==state["receipts"]["S35"],"endpoint source")
    data={r["id"]:r for r in rows(cfg["samples"])}
    detail=st.get(st.path_for("S35","out/details.json"))
    with st.path_for("I35","out/flow.csv").open() as fd:
        proof={(r["dataset"],r["candidate"],r["reference"],r["size"]):r for r in csv.DictReader(fd)}
    values=impact.routes(data,st.select_paths(TARGETS),dr.SPECS)
    cuts=impact.thresholds(data,detail,values,dr.SPECS)
    groups=defaultdict(Counter)
    products=defaultdict(Counter)
    changes=defaultdict(set)
    all_groups=defaultdict(set)
    region=defaultdict(Counter)
    for i,(sid,r) in enumerate(data.items()):
        if i%500==0:
            st.check_stop()
        dataset=r["dataset"]
        size=label(r) if r["role"]=="A" else "calibration"
        for a,b in comparisons():
            x,y=values[sid,a],values[sid,b]
            ca,cb=cuts[product(r),a],cuts[product(r),b]
            v=change(x,y,ca,cb,bool(r["label"]))
            key=dataset,a,b,size
            group=(*key,y.branch)
            region[key].update(v)
            groups[group].update(v)
            products[(*group,r["product"])].update(v)
            gid=r["product"],r["group_id"]
            all_groups[group].add(gid)
            if v["lost"] or v["rescued"]:
                changes[group].add(gid)
    check(sum(v["images"] for v in region.values())==12221*6 and len(region)==48,"complete pairs")
    for key,counts in region.items():
        check(all(counts[k]==int(proof[key][k]) for k in METRICS),"I35 mismatch")
        check(all(counts[k]==sum(groups.get((*key,u),{}).get(k,0) for u in BRANCHES) for k in counts),
              "branch total")
    names=["dataset","candidate","reference","size","original_branch","product"]
    def table(dct,n):
        for key,v in sorted(dct.items()):
            row={**dict(zip(names[:n],key,strict=True)),**v}
            if n==5:
                row.update(groups=len(all_groups[key]),changed_groups=len(changes[key]))
            if n==6:
                d,a,b,_,_,p=key
                row.update(threshold=cuts[d+"/"+p,a],parent_threshold=cuts[d+"/"+p,b])
            yield row
    dest=path.parent/"out"
    dest.mkdir()
    output(dest,"region",table(region,4))
    output(dest,"groups",table(groups,5))
    output(dest,"products",table(products,6))
    st.put(dest/"summary.json",dict(rows=len(values),flow_checked=len(region),cuts=len(cuts),
           groups=len(groups),products=len(products),pairs=list(comparisons()),inputs=state["receipts"]))
    print("matched",len(region),"I35 groups",len(values),"observations")


if __name__=="__main__":main(Path(sys.argv[1]))
