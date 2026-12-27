"""PT02. Keep the failure definition fixed when comparing two sets of risk scores."""
from ast import literal_eval
import csv
from statistics import mean

from common import parent_file, save
from framecheck.frames import ARMS, VIEWS, offset
from framecheck.risk import risk, within
from scorecard import parents, table


def main():
    run = parents()[0]
    def read(name):
        with parent_file(run,name).open() as f:
            return list(csv.DictReader(f))
    images = read("images.csv")
    risks = read("risk.csv")
    data = {(int(r["index"]),r["view"],r["arm"]):r for r in images}
    assert len(data)==len(images)==960
    pred = {(int(r["index"]),r["arm"],r["rule"]):r for r in risks if r["anchor"]=="pad"}
    assert len(pred)==960
    both, cross, shifts = [], [], []
    for i in range(96):
        g = [data[i,v,a] for a in ARMS for v in VIEWS]
        assert len({x["id"] for x in g}) == len({x["source"] for x in g}) == 1
        if all(x["status"]=="ok" for x in g):
            both.append(i)
    for cohort,ids in (("all",range(96)),("common",both)):
        rows = [data[i,"pad","mean"] for i in ids]
        for label_arm in ARMS:
            label = [1-int(data[i,"pad",label_arm]["hit"]) for i in ids]
            for rule in ("eccentric","shift","opposite","pair","flip"):
                rec = dict(cohort=cohort,n=len(ids),label=label_arm,misses=sum(label),rule=rule)
                for a in ARMS:
                    scores = [float(pred[i,a,rule]["score"]) for i in ids]
                    assert all(int(pred[i,label_arm,rule]["miss"])==m for i,m in zip(ids,label))
                    rec[a] = within(rows,scores,label)
                cross.append(rec)
    for a in ARMS:
        proj, distances, hits = [], [], []
        for i in both:
            first,second = [data[i,v,a] for v in ("shift","opposite")]
            p,q = [literal_eval(t["point"]) for t in (first,second)]
            delta = [(x-y)/280 for x,y in zip(offset(i,"shift"),offset(i,"opposite"))]
            proj.append(1+sum((x-y)*z for x,y,z in zip(p,q,delta))/sum(x*x for x in delta))
            distances.append(risk(p,[q]))
            hits.append(int(first["hit"])*int(second["hit"]))
        shifts.append(dict(arm=a,n=len(both),projection=mean(proj),distance=mean(distances),both_hit=sum(hits),
            near=sum(d<=.1 for d in distances),near_both=sum(h for d,h in zip(distances,hits) if d<=.1)))
    table("fixed.csv",cross)
    table("movement.csv",shifts)
    save("summary.json",dict(inputs=parents(),common=len(both),movement=shifts))


if __name__=="__main__":
    main()
