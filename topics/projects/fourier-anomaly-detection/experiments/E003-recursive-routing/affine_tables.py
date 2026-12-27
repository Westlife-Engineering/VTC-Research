"""Render R60 and R64 from frozen G/S/I outputs, including the numerical witnesses."""
import sys
from collections import Counter
from reference_tables import Export,flow_checks


def main(code):
    assert code in ("60","64")
    tag="G"+code
    ex=Export(tag)
    s=ex.source(tag,"summary.json")
    f=ex.source(tag,"fits.json")
    assert len(f)==27 and sum(x["n"] for x in f.values())==844
    flow_checks(ex,"I"+code)
    old="r60_uen" if code=="64" else "b6_p_bin"
    acts=ex.source("I"+code,"flows_by_action.csv")
    ex.add("movement",[r for r in acts if r["reference"]==old and r["candidate"] in s["arms"]])
    route=Counter()
    for r in s["dispatch"]:
        route[r["dataset"],r["role"],r["label"],r["arm"],r["branch"]]+=r["n"]
    assert sum(route.values())==12221*8
    ex.add("dispatch",[dict(dataset=k[0],role=k[1],size=k[2],arm=k[3],branch=k[4],images=n)
                       for k,n in sorted(route.items())])
    if code=="60":
        assert not s["layer_floor_products"] and all(r["no_floor"] for r in s["witnesses"].values())
        ex.add("witness",[dict(arm=a,role=z,**v) for a,r in s["witnesses"].items() for z,v in r["roles"].items()])
        ex.add("fit",[dict(key=k,n=x["n"],ratio8=x["ratio"][0],ratio16=x["ratio"][1],ratio24=x["ratio"][2],
                           arm=a,median=v["median"],mad=v["mad"],cut=v["cut"],support_high=v["support_high"])
                      for k,x in f.items() for a,v in x["arms"].items()])
    else:
        ex.add("witness",[dict(drop=a,role=z,**v) for a,r in s["gates"].items() for z,v in r.items()])
        ex.add("fit",[dict(key=k,n=x["n"],drop=a,median=v["median"],mad=v["mad"],cut=v["cut"],cut32=v["cut32"])
                      for k,x in f.items() for a,v in x["gates"].items()])
    ex.end()


if __name__=="__main__":main(sys.argv[1])
