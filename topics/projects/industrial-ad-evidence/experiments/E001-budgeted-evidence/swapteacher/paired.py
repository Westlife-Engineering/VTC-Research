"""Check weaker edits have the same base, shape, location and nonzero support."""
import numpy as np
from contrast.score import P
from scorecard import read,table


def matched(weak,normal,data,read_rows):
    all_rows=[]
    for p,a,b in zip(P,normal,weak,strict=True):
        cfg,alt=read(a),read(b)
        assert alt["weak"] and alt["fixed_placebo"] and not cfg.get("weak",False)
        for key in ("norm","product","stats","refs","bases","n","checks","asset","fit","source"):
            assert cfg[key]==alt[key]
        raw=read_rows(a,"edits")
        reduced=read_rows(b,"edits")
        s={(int(r["index"]),r["arm"]):r for r in read_rows(a,"scores")}
        for j,(old,new) in enumerate(zip(raw,reduced,strict=True)):
            # signature here is the original D26 edit increment hash, not a weak image hash.
            for key in ("site","base","shape","cy","cx","angle","area","strength","changed","dx","dy",
                        "polarity","id","signature","product","clean","index"):
                assert old[key]==new[key]
            assert old["digest"]==new["original_digest"] and new["original_energy"]==old["energy"]
            assert 0<int(new["energy"])<=int(old["energy"])
            d=data[240*P.index(p)+j]
            assert d["index"]==j and d["product"]==p
            def measures(entry,base,inc,rm):
                n=int(entry["changed"])
                top=int(rm["protected"])
                kept=int(base["protected"])
                reach=int(inc["protected"])
                covered=2*int(base["hits"])>=n
                alert=float(base["score"])>cfg["norm"][2]
                assert reach-top==int(entry["footprint"])
                return dict(eligible=reach>top,excluded=reach>kept,gain_half=2*kept<n<=2*reach,
                            half=covered,alert=alert,joint=covered and alert,protect=kept/n,
                            band_mass=(reach-top)/n,add_mass=(reach-kept)/n,top_mass=top/n,tail_mass=1-reach/n)
            before=measures(old,s[j,"aligned"],s[j,"include"],s[j,"remove"])
            values=d["values"]
            cur={}
            for k in ("aligned","include","remove"):
                u=values[k]
                cur[k]=dict(protected=round(u["protect"]*d["changed"]),hits=round(u["cover"]*d["changed"]),
                        score=cfg["norm"][2]+u["margin"]*cfg["norm"][1])
            after=measures(new,cur["aligned"],cur["include"],cur["remove"])
            assert after["joint"]==bool(values["aligned"]["joint"]) and after["eligible"]==bool(d["rank"])
            all_rows.append((d,before,after))
    out=[]
    for key in ("all","product","shape","area"):
        for who in (("all",) if key=="all" else sorted({d[key] for d,_,_ in all_rows})):
            v=[(a,b) for d,a,b in all_rows if key=="all" or d[key]==who]
            for metric in v[0][0]:
                x,y=np.asarray([(a[metric],b[metric]) for a,b in v]).T
                op=np.sum if x.dtype==bool else np.mean
                out.append(dict(group=who,metric=metric,n=len(v),strong=op(x),weak=op(y),
                          up=int((y>x).sum()),down=int((y<x).sum())))
    table("paired.csv",out)
