"""D51a. Fixed reference, paired clean and edited forwards at exactly 98 groups."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.static import Capture
from common import OUT, expired, save, parent_file, sha
from PIL import Image
from contrast.score import P
from fastpixels import device_rgb, prepare
from mapfusion.subpixel import SUB
from reexpand.dense import centers, head
from reexpand.router import Prefix, suffix
from reexpand.stage import Stage, Route, early_values
from reexpand.propose import Tap
from reviewpath.cpu import Review
from reviewpath.live import style
from roles.data import load_rgb
from scorecard import parents, read, table
from smalltower.encoder import Small
from smalltower.service import upload
from subpatch.generate import generate, SEED
from subpatch.online import grid
from susceptibility.design import population

R=Route(784,12,3,12,98)
NAMES=("aligned","reverse","random","include","remove","any_include","any_remove")
DRAW=4
START=66
STOP=130


def cells(indices):
    y,x=np.divmod(indices.astype(int),1024)
    return (2*y+1)*28//2048*28+(2*x+1)*28//2048


def edits(im,base,site,weak=False):
    for img,label,px in generate(im,base,site):
        if weak:
            arr=np.asarray(im,dtype=np.int16)
            delta=np.asarray(img,dtype=np.int16)-arr
            u=np.sign(delta)*((np.abs(delta)+3)//4)
            assert np.array_equal(u!=0,delta!=0)
            edited=(arr+u).astype(np.uint8)
            img=Image.fromarray(edited)
            label.update(original_digest=label["digest"],digest=sha(edited.tobytes()),
                         original_energy=label["energy"],energy=int((u.astype(int)**2).sum()))
        yield img,label,px


def design(scores,support,rng,fixed=False):
    order=np.argsort(-scores,kind="stable")
    rank=np.argsort(order)
    mass=np.bincount(cells(support),minlength=784)
    touched=mass>0
    band=order[START:STOP]
    before=order[:START]
    def take(ix):
        m=np.zeros(784,bool)
        m[ix]=True
        assert m.sum()==98
        return m
    def arrange(ix,reverse=False):
        key=np.where(touched[ix],1 if reverse else -1,0)
        return ix[np.argsort(key,kind="stable")]
    base=take(order[:98])
    choices=dict(aligned=base,reverse=take(np.r_[before,band[32:]]),
        random=take(np.r_[before,rng.permutation(band)[:32]]))
    for drop,name in enumerate(("include","remove")):
        choices[name]=take(np.r_[before,arrange(band,drop)[:32]])
        choices["any_"+name]=take(arrange(order,drop)[:98])
    assert touched.sum()<98 and (choices["any_include"]|~touched).all()
    assert not (choices["any_remove"]&touched).any()
    candidates=band[touched[band]]
    target=-1
    if len(candidates):
        target=int(candidates[mass[candidates].argmax()])
        peer=band[~touched[band]&(base[band]!=base[target])]
        placebo=band[~touched[band]&(base[band]==base[target])]
        assert min(len(peer),len(placebo))>=DRAW
        for j,(other,fake) in enumerate(zip(rng.choice(peer,DRAW,False),rng.choice(placebo,DRAW,False),strict=True)):
            if j==0:
                first=fake
            for key,focus in (("target",target),("placebo",first if fixed else fake)):
                change=base.copy()
                change[[focus,other]]=~base[[focus,other]]
                choices[key+str(j)]=change
    for name,m in choices.items():
        assert m.sum()==98
        if not name.startswith("any"):
            assert m[before].all() and not m[order[STOP:]].any()
    return choices,dict(target=target,rank=int(rank[target])+1 if target>=0 else 0,
            touched=int(touched.sum()),in_band=len(candidates),footprint=int(mass[band].sum()),
            best_rank=int(rank[touched].min()+1) if touched.any() else 0),mass


class Teacher:
    def __init__(self,tower,refs,source,p,engine):
        self.stage=Stage(tower,R)
        self.prefix=Prefix(tower)
        self.engine=engine
        ref=[device_rgb(load_rgb(r)) for r in refs]
        early=early_values(Tap(tower,3),ref)
        self.prefix.early.copy_(early)
        self.bank,kept=self.stage.build(ref,early)
        self.grid=grid(784)
        z,h,v,_=self.prefix.capture.out
        self.z=z.clone()
        self.h=h.clone()
        self.v=v.clone()
        self.tail=Capture(lambda:suffix(self.stage,self.z,self.v),torch.cuda.Stream())
        meta=read(source,p+".json")
        assert meta["refs"]==[r["id"] for r in refs]
        with np.load(parent_file(source,p+".npz")) as f:
            np.testing.assert_array_equal(kept.cpu().numpy(),f[R.name+".refs"])
            s=f[R.name+".score"][:16]
        self.model=head(read(source)["fit"],p)
        self.norm=float(s.mean()),float(s.std()),float(s.max())
        self.count=0
        self.checks=0

    def prefix_of(self,im):
        z,h,v,_=upload(self.prefix,device_rgb(im))
        return z.clone(),h.clone(),v.cpu().numpy()

    def apply(self,parts,plans,check=None):
        self.z.copy_(parts[0])
        self.h.copy_(parts[1])
        result={}
        for m in plans:
            expired()
            key=m.tobytes()
            if key in result:
                continue
            self.v.copy_(torch.from_numpy(m))
            z=self.tail()
            q=F.normalize(z.float().view(-1,384),dim=1)
            d=self.bank.whole(q)
            s,_,ix=self.bank.choose(d,"far32")
            tab,perm=self.grid
            near=d[perm[tab[ix]]].cpu().numpy()
            t=F.normalize(self.h.view(-1,384).index_select(0,perm.index_select(0,ix)).float(),dim=1).half().cpu().numpy()
            pair=ix.cpu().numpy()
            mu,sd,_=self.norm
            pos=centers(((near.astype(float)-mu)/sd)[None],pair[None],t[None],56,self.model)[0].tolist()
            n=56*SUB
            output=self.engine(pos,n,style(pos,n,"inverse"))
            if check is not None and not result:
                native,h3,kept=upload(self.stage,device_rgb(check))
                assert torch.equal(self.h,h3) and torch.equal(native,z)
                cells_=self.stage.layout.cells[torch.from_numpy(m).cuda()].flatten().sort().values
                assert torch.equal(cells_,kept)
                np.testing.assert_array_equal(m,np.argsort(np.argsort(-parts[2],kind="stable"))<98)
                self.checks+=1
            self.count+=1
            result[key]=(float(s),pair,pos,output)
        return result


def run_base(i,r,p,teach,probe,weak=False):
    im=load_rgb(r)
    base=teach.prefix_of(im)
    clean_layout=np.argsort(np.argsort(-base[2],kind="stable"))<98
    clean=teach.apply(base,[clean_layout],im)
    clean_s=clean[clean_layout.tobytes()][0]
    rows=[];results=[];priority=[]
    for j in range(5):
        site=(5*i+4*j)%20
        for shape,(variant,label,support) in enumerate(edits(im,i,site,weak)):
            expired()
            seed=[5101,P.index(p),i,site,shape]
            edit=teach.prefix_of(variant)
            plans,meta,mass=design(edit[2],support,np.random.default_rng(seed),fixed=weak)
            checked=probe or (j==0 and shape==0)
            q=teach.apply(edit,plans.values(),variant if checked else None)
            prior=teach.apply(base,[m for m in plans.values() if m.tobytes() not in clean])
            # Retain only the natural clean forward between edits.
            past=clean|prior
            label.update(meta,id=r["id"],product=p,clean=clean_s,index=i*15+j*3+shape)
            rows.append(label)
            priority.append(edit[2])
            for name,m in plans.items():
                s,pair,pos,pixels=q[m.tobytes()]
                c=past[m.tobytes()][0]
                diff=np.flatnonzero(m^plans["aligned"])
                added=diff[m[diff]]
                lost=diff[~m[diff]]
                hits=np.isin(pixels,support,assume_unique=True).sum()
                results.append(dict(index=label["index"],arm=name,score=s,clean=c,hits=hits,protected=mass[m].sum(),
                     peak1=pair[0],peak2=pair[1],point1=pos[0],point2=pos[1],
                     incoming=" ".join(map(str,added)),outgoing=" ".join(map(str,lost))))
    print(p,i,len(rows),teach.count,flush=True)
    return rows,results,priority


@torch.inference_mode()
def main():
    p=sys.argv[1]
    probe="probe" in sys.argv
    weak="weak" in sys.argv
    source=parents()[0]
    cfg=read(source)
    assert cfg["batch"]=="v3_12_12" and R.name in cfg["routes"]
    refs,stats,bases=population(p)
    assert read(source,p+".json")["ids"][:16]==[r["id"] for r in stats]
    prepare(784)
    engine=Review()
    teach=Teacher(Small(cfg["asset"]),refs,source,p,engine)
    rows=[];results=[];priority=[]
    for i,r in enumerate(bases[:2] if probe else bases):
        a,b,c=run_base(i,r,p,teach,probe,weak)
        rows+=a
        results+=b
        priority+=c
    assert len(rows)==(30 if probe else 240)
    table("edits.csv",rows)
    table("scores.csv",results)
    np.save(OUT/"priority.npy",np.stack(priority),allow_pickle=False)
    save("summary.json",dict(product=p,source=source,probe=probe,arm=R.name,fit=cfg["fit"],seed=SEED,
         weak=weak,fixed_placebo=weak,norm=teach.norm,checks=teach.checks,passes=teach.count,n=len(rows),engine=engine.meta,
         asset=cfg["asset"],bases=[r["id"] for r in bases[:len(rows)//15]],
         refs=[r["id"] for r in refs],stats=[r["id"] for r in stats],entered=sum(v["target"]>=0 for v in rows),
         note="priority from current edited B3, original T16 scale, clean matched layout for every intervention."))


if __name__=="__main__":
    main()
