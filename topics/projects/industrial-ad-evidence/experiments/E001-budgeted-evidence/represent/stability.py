"""DINO63c. Native peaks condition only retrospective contrasts of stored decisions."""
from itertools import combinations
import numpy as np
from accelerated.tail import bootstrap
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from represent.geometry import TEMPLATES,SIZES
from represent.score import FIELDS,RULES
from scorecard import parents,read,table
from validationcost.law import ranklaw,joint

CHECKS=RULES[:2]
PAIR=tuple(combinations(range(4),2))
COMPARE=("same","cross")
TARGET=("first","pair","outside","between","inside","pure","flips","threshold","score","half","both","only")


def rank_cell(ix,rank):
    assert ix.shape==(len(rank),2)
    cell=(ix//112)*28+(ix%56)//2
    assert (cell[:,0]!=cell[:,1]).all()
    return np.take_along_axis(rank,cell,axis=1)


def comparison(a,b,rule,native,tiny,k,rank):
    x,ia,va=a
    y,ib,vb=b
    take=va[:,FIELDS.index("pure")]
    other=vb[:,FIELDS.index("pure")]
    if rule=="T16":
        ta,tb=np.array([x[:16].max()]),np.array([y[:16].max()])
        law=np.ones((1,1))
    else:
        assert rule=="R30"
        ta,tb=[ranklaw(a[-56:],30,2)[0] for a in (x,y)]
        law=joint(x[-56:],y[-56:],30,2)
    ix=slice(16,len(tiny)+16)
    sa,sb=x[ix,None],y[ix,None]
    aa,bb=sa>ta,sb>tb
    ba,ab=sb>ta,sa>tb
    alert=aa@law.sum(1)
    comp=bb@law.sum(0)
    share=((aa@law)*bb).sum(1)
    flip=alert+comp-2*share
    # On a discordant alert, attribute the flip to the changing score or
    # cutoff along each of the two orders. The two orders have equal mass.
    def part(own,cross,far,w):
        diff=own!=cross
        return ((((diff&own)@w)*(~far))+(((diff&~own)@w)*far)).sum(1)
    credit=.5*(part(aa,ba,bb,law)+part(bb,ab,aa,law.T))
    assert (credit>=-1.e-12).all() and (credit-flip<1.e-12).all()
    half=alert*take+comp*other-2*share*take*other
    common=share*(take!=other)
    only=(alert-share)*take+(comp-share)*other
    np.testing.assert_allclose(common+only,half,atol=1.e-12,rtol=0)
    for data,z in ((va,alert),(vb,comp)):
        np.testing.assert_allclose(z,data[:,FIELDS.index("tp")]+data[:,FIELDS.index("fp")],atol=1.e-12,rtol=0)
        np.testing.assert_allclose(z*data[:,FIELDS.index("pure")],data[:,FIELDS.index("half")],atol=1.e-12,rtol=0)
    selected_a,selected_b=[rank_cell(idx,rank)[:,0]<k for idx in (ia,ib)]
    moved=ia[:,0]!=ib[:,0]
    changed=(np.sort(ia,axis=1)!=np.sort(ib,axis=1)).any(1)
    outside=moved&~selected_a&~selected_b
    between=moved&(selected_a!=selected_b)
    inside=moved&selected_a&selected_b
    same_a=ia[:,0]==native[:,0]
    same_b=ib[:,0]==native[:,0]
    other_native=(ia[:,0]==native[:,1])|(ib[:,0]==native[:,1])
    assert np.array_equal(outside|inside|between,moved)
    obs=dict(first=moved,pair=changed,outside=outside,between=between,inside=inside,
      pure=take!=other,flips=flip,threshold=flip-credit,score=credit,half=half,both=common,only=only,
      raw_first=.5*(same_a.astype(float)+same_b),raw_flip=same_a!=same_b,
      raw_vs_new=(same_a!=same_b)&~other_native,kept_first=.5*(selected_a.astype(float)+selected_b),
      pair_static_flip=flip*~changed,first_static_flip=flip*~moved,
      half_static=half*~changed,common_static=common*~changed,
      score_gap=np.abs(sa[:,0]-sb[:,0]),gate_gap=np.full(len(ia),(np.abs(ta[:,None]-tb)*law).sum()),
      delta_half=comp*other-alert*take,delta_pure=other-take,delta_alert=comp-alert)
    return np.column_stack(list(obs.values())),tuple(obs)


def compute(score,source,p,rows,k):
    name=p+".npz"
    cfg=read(score)
    job=cfg["job"]
    assert read(job)["source"]==source and cfg["k"]==k
    meta=read(source,p+".json")
    assert read(score,p+".json")==meta==read(job,p+".json")
    sel=slice(16,len(rows)+16)
    assert meta["ids"][sel]==[r["id"] for r in rows]
    tiny=np.array([bool(v["tiny"]) for v in rows])
    with np.load(parent_file(source,name)) as f:
        rank=np.argsort(-f["aligned"][sel],axis=1,kind="stable").argsort(1)
        native=f["s784.b11.ix"][sel]
    with np.load(parent_file(job,name)) as g:
        raw=g["s"][:,:,0]
        z=(raw-raw[...,:16].mean(-1,keepdims=True))/raw[...,:16].std(-1,keepdims=True)
        peaks=g["ix"][:,:,0,sel]
    arrays={}
    with np.load(parent_file(score,name)) as f:
        vals=np.stack([np.stack([f[f"{t}.{j}.paired"] for j in range(4)]) for t in TEMPLATES])
    for ri,rule in enumerate(CHECKS):
        def run(i,j,a,b):
            return comparison((z[i,a],peaks[i,a],vals[i,a,ri]),(z[j,b],peaks[j,b],vals[j,b,ri]),
                                rule,native,tiny,k,rank)
        for j,t in enumerate(TEMPLATES):
            expired()
            names=("within","vs_parity") if t in COMPARE else ("within",)
            for plan in names:
                contrasts=[run(j,j,a,b) for a,b in PAIR] if plan=="within" else [run(0,j,a,a) for a in range(4)]
                fields=contrasts[0][1]
                arrays[k,rule,t,plan]=np.mean([v[0] for v in contrasts],0)
    return arrays,rank_cell(native,rank),fields


def main():
    a,b,source=parents()[:3]
    rows=[];by=[];ranks=[]
    for p in P:
        batch=groups(p)[0][16:]
        rows.extend(batch)
        low,low_r,fields=compute(a,source,p,batch,98)
        high,high_r,keys=compute(b,source,p,batch,392)
        np.testing.assert_array_equal(low_r,high_r)
        assert fields==keys
        by.append({**low,**high})
        ranks.append(low_r)
        print(p,len(rows),flush=True)
    weights=bootstrap(rows).astype(float)
    rank=np.vstack(ranks)
    subgroups=dict(every=np.ones(len(rows),bool),tiny=np.array([r["tiny"] for r in rows],bool),
                   normal=np.array([not r["label"] for r in rows]))
    assert len(rows)==506 and subgroups["tiny"].sum()==213
    panels={k:np.concatenate([block[k] for block in by]) for k in by[0]}
    np.savez_compressed(OUT/"observed.npz",ranks=rank,**{".".join(map(str,k)):v for k,v in panels.items()})
    band=dict(all=np.ones(len(rows),bool),first98=rank[:,0]<98,mid=(rank[:,0]>=98)&(rank[:,0]<392),
              tail=rank[:,0]>=392,both98=rank.max(1)<98,neither392=rank.min(1)>=392)
    out=[];shifts=[];retention=[]
    for group,mask in subgroups.items():
        for name,cond in band.items():
            used=mask&cond
            for k in SIZES:
                on=rank[used]<k
                retention.append(dict(group=group,band=name,k=k,n=used.sum(),first=on[:,0].sum(),second=on[:,1].sum(),
                           both=on.all(1).sum(),neither=(~on).all(1).sum()))
        for (k,rule,t,plan),v in panels.items():
            expired()
            for name,cond in band.items():
                used=mask&cond
                ident=dict(group=group,band=name,k=k,rule=rule,template=t,plan=plan,n=used.sum())
                out.append(dict(**ident,**dict(zip(fields,v[used].sum(0),strict=True))))
                if k!=392 or (name!="all" and (t!="parity" or plan!="within")) or not used.any():
                    continue
                cols=[fields.index(f) for f in TARGET]
                delta=(v-panels[98,rule,t,plan])[used][:,cols]
                bounds=np.percentile(weights[:,used]@delta,[2.5,97.5],axis=0)
                row=dict(**ident)
                for j,label in enumerate(TARGET):
                    row[label]=delta[:,j].sum()
                    row[label+"_lo"],row[label+"_hi"]=bounds[:,j]
                shifts.append(row)
    table("stability.csv",out)
    table("shifts.csv",shifts)
    table("retention.csv",retention)
    save("summary.json",dict(scores=[a,b],source=source,ids=[r["id"] for r in rows],fields=fields,templates=TEMPLATES,
         joint="same 30/56 draws, 2nd maximum, or fixed T16. Normalize each phase on its own T16. Cross thresholds for attribution only.",
         shifts="392-98 paired count differences, 4096 bootstrap within product and class. within is average of six XOR pairs.",
         conditions="Raw native B11 first and second group ranks are diagnostic only, zero-based in archive."))


if __name__=="__main__":
    main()
