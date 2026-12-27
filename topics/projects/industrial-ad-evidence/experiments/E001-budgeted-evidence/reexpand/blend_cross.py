"""DINO62c. Combine 8 paired support sets before bootstrapping workpieces."""
from typing import NamedTuple
from reexpand.blend import ALL
from reexpand.blend_score import comparisons
from reexpand.split_cross import unpack,boot,BOOT,MARGINS,KEYS,HEADING
from reexpand.sensitivity import avg,load
from scorecard import parents,read,table,dump_metrics,metric
from common import save


class Method(NamedTuple):
    arm:str


def main():
    jobs=parents()[:8]
    assert [read(j)["fold"] for j in jobs]==list(range(8))
    fields=HEADING+("T_half512","R30_tp","roc05_half")
    by=[v for j in jobs for v in load(j,fields)]
    macro=avg(by,fields,extremes=("R30_half2048","R30_fp","pure"))
    allrows=[v for v in macro if v["scope"]=="all"]
    for row in allrows:
        name=row["arm"]
        row["taps"]=len(ALL[name])
        row["lookups"]=len(ALL[name]) if name.startswith("map.") else 1
        row["depth"]=max(ALL[name])
    assert [v["arm"] for v in allrows]==list(ALL)
    raw=[v for j in jobs for v in unpack(j,"paired")]
    products=[v for j in jobs for v in unpack(j,"products")]
    names=[k for k in raw[0] if k not in (*KEYS,"fold")]
    paired=avg(raw,names,KEYS,extremes=MARGINS)
    plans=[(k,Method(a),Method(b)) for k,a,b in comparisons()]
    results=boot(jobs,products,paired,plans,6203)
    per=avg(products,[k for k in names if k in products[0]],(*KEYS,"product"),extremes=("half",))
    table("all.csv",allrows)
    table("macro.csv",macro)
    table("folds.csv",by)
    table("paired.csv",results)
    table("others.csv",[v for v in paired if v["scope"]=="others"])
    table("products.csv",[v for v in per if v["scope"]=="all" and v["contrast"]=="feature_map"])
    save("summary.json",dict(jobs=jobs,arms=len(allrows),contrasts=len(plans),seed=6203,draws=BOOT,
         design="Workpiece first. Feature addition, difference and mean of raw distance fields use the same restored taps."))
    dump_metrics([metric("DINO62c","six-dev",v["arm"],"R30_half",v["R30_half2048"],"items","all.csv") for v in allrows])


if __name__=="__main__":
    main()
