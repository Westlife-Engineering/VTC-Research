"""D73a. Separate moving centers from switching shape families after quantization."""
import numpy as np
import pandas as pd
from common import expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from headscale.extract import MAIN, PATHS
from headscale.commonfit import real
from mapfusion.subpixel import SUB
from reexpand.robust import chances
from reservoir.guard import targets,scores
from reviewpath.live import style
from reviewpath.cpu import Review
from scorecard import parents,read,table


def main():
    score,job=parents()[:2]
    assert read(score)["inputs"][0]==job
    cfg=read(job)
    engine=Review()
    spec=pd.read_csv(parent_file(job,"simulation.csv"))
    summary=[]
    for (src,head),group in spec.groupby(["source","head"]):
        assert len(group)==12
        n=group.n.sum()
        summary.append(dict(source=src,head=head,n=n,mae_grid=group.error_grid.sum()/n,
                       mae_px=group.error_px.sum()/n,close=group.close.sum()/n))
    table("projected.csv",summary)
    ref=pd.read_csv(parent_file(score,"by.csv")).set_index(["product","arm"])
    data=[]
    for p in P:
        expired()
        rows,h,g,bank=groups(p)
        sel=slice(16,len(rows))
        dev=rows[sel]
        tiny=np.array([r["tiny"] for r in dev],bool)
        truth=targets(dev)
        with np.load(parent_file(job,p+".points.npz")) as centers,np.load(parent_file(score,p+".npz")) as prior:
            for k in MAIN:
                n=(PATHS[k].side//14)*SUB
                s,ix,_,_,old=real(k,cfg["full"],cfg["native"],p)
                prob=chances(s[sel],s[-56:],30,2)
                for alt in (k+".VH","median","old.VH"):
                    name=k+"."+alt
                    pt=centers[name][sel]
                    q=prior[name+".quality"]
                    oldq=prior[k+".old.VH.quality"]
                    back=q.copy()
                    switched=np.zeros(len(dev),bool)
                    for i in np.flatnonzero(tiny):
                        oldform=style(old[sel][i],n,"inverse")
                        current=style(pt[i],n,"inverse")
                        switched[i]=oldform!=current
                        ids=engine(pt[i],n,current)
                        assert len(np.unique(ids))==2048
                        total=np.isin(ids,truth[i][0]).sum()
                        np.testing.assert_allclose(q[i,1,2],total/len(truth[i][0]),rtol=0,atol=0)
                        if switched[i]:
                            back[i]=scores(engine(pt[i],n,oldform),truth[i],True)
                    delta=(q-oldq)[:,1]
                    hold=(back-oldq)[:,1]
                    change=(q-back)[:,1]
                    v=prob@delta[:,1]
                    claimed=ref.loc[(p,name),"R30_half2048"]-ref.loc[(p,k+".old.VH"),"R30_half2048"]
                    assert abs(v-claimed)<1.e-10
                    data.append(dict(product=p,path=k,head=alt,switched=switched.sum(),n=tiny.sum(),
                       half=v,move=prob@hold[:,1],style=prob@change[:,1],cover=prob@delta[:,2],
                       move_cover=prob@hold[:,2],style_cover=prob@change[:,2],
                       improve=(delta[:,2]>0).sum(),reduce=(delta[:,2]<0).sum(),
                       gained=(delta[:,1]>0).sum(),lost=(delta[:,1]<0).sum(),
                       style_up=(change[:,1]>0).sum(),style_down=(change[:,1]<0).sum()))
    table("moves-by.csv",data)
    table("moves.csv",pd.DataFrame(data).drop(columns="product").groupby(["path","head"]).sum().reset_index().to_dict("records"))
    save("summary.json",dict(inputs=parents(),engine=engine.meta,checks=int(sum(r["n"] for r in data))))


if __name__=="__main__":
    main()
