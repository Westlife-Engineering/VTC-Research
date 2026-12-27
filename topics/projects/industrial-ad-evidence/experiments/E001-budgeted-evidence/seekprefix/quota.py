"""DINO61b/c. Reconstruct block counts; separate stopping from paying for additional models."""
import sys
from math import comb
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups,mask_pixels
from scorecard import parents,read,table
from seekprefix.blocks import NAMES
from seekprefix.review import ORDER,TARGET,MISS,K,CUT

S=64


def law(gain,quota):
    n=len(gain)
    plus,minus=sum(gain>0),sum(gain<0)
    same=n-plus-minus
    masses=np.zeros(2*quota+1)
    for i in range(min(quota,plus)+1):
        for j in range(min(minus,quota-i)+1):
            masses[quota+i-j]=comb(int(plus),i)*comb(int(minus),j)*comb(int(same),quota-i-j)/comb(n,quota)
    assert abs(masses.sum()-1)<1.e-10
    return masses


def schedules(p,early,trigger,pos,delta,rank):
    yield "failure",trigger.astype(float),None
    yield "prepaid",early.astype(float),None
    for kind in ("uniform","class_matched","high","low","far"):
        w=np.zeros(len(pos))
        pm=np.ones(1)
        for q in P:
            for cls in ((pos,~pos) if kind=="class_matched" else (True,)):
                idx=np.flatnonzero((p==q)&early&cls)
                n=int(trigger[idx].sum())
                if not n:
                    continue
                if kind in ("uniform","class_matched"):
                    w[idx]=n/len(idx)
                    pm=np.convolve(pm,law(delta[idx],n))
                else:
                    field="distance" if kind=="far" else "score"
                    key=lambda j: ((1 if kind=="low" else -1)*rank[j][field],rank[j]["id"])
                    w[sorted(idx,key=key)[:n]]=1.
        assert abs(w.sum()-trigger.sum())<1.e-9
        answer=None
        if kind in ("uniform","class_matched"):
            assert np.isclose(np.arange(-len(pm)//2+1,len(pm)//2+1)@pm,w@delta)
            answer=pm[len(pm)//2+int(trigger@delta):].sum()
        yield kind,w,answer


def scenarios(method,geo,goal,expense,trigger,pos,alert):
    for rate in (.001,.01,.1,.5):
        for fp in (.001,.01,.05,alert[~pos].mean()):
            one=np.mean(expense[~pos&alert])*(1-rate)*fp
            two=np.mean(expense[pos])*rate
            cost=(1-rate)*fp*np.mean(trigger[~pos&alert])+rate*np.mean(trigger[pos])
            yield dict(mode=geo,goal=goal,arm=method,rate=rate,fp=fp,normal=one,positive=two,
                       per_item=one+two,share=one/(one+two),extra=cost)


def main():
    lock,review,grid=parents()[:3]
    info=read(lock,"ids.json")
    rank=read(grid,"ranking.json")
    assert [x["id"] for x in info]==[x["id"] for x in rank]
    p,early,alert,ms,calls=[np.asarray([x[k] for x in info]) for k in ("product","early","flag","ms","calls")]
    with np.load(parent_file(review,"observed.npz")) as f:
        pos,tiny,before=f["pos"],f["tiny"],f["reached"]
    rows={r["id"]:r for q in P for r in groups(q)[0][16:]}
    data=[];pairs=[];scenes=[];by=[];front=[];audit=0;trials=[];recons={}
    for geo in sys.argv[1:]:
        if geo=="pixel":
            names=ORDER
            with np.load(parent_file(lock,"plans.npz")) as f:
                pixel=f["pixels"]
        else:
            names=NAMES
            src=grid if geo=="tile" else parents()[3]
            with np.load(parent_file(src,"grid.npz" if geo=="tile" else "walk.npz")) as f:
                cell=f["tile"]
                bridge=f["bridge"] if geo=="walk" else np.zeros_like(cell,bool)
        answers=np.zeros((len(pos),len(names),32),int)
        for i in np.flatnonzero(alert):
            expired()
            r=rows[info[i]["id"]]
            assert bool(r["label"])==pos[i] and bool(r["tiny"])==tiny[i] and r["role"]=="dev"
            if pos[i]:
                y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
                if geo=="pixel":
                    mask=set((1024*y+x).tolist())
                    for a,ids in enumerate(pixel[i]):
                        replies=np.fromiter((int(z) in mask for z in ids),np.int16,count=K)
                        answers[i,a]=replies.reshape(-1,S).sum(1)
                        for b,step in enumerate((64,32,256)):
                            sums=replies.reshape(-1,step).sum(1).cumsum()
                            for t,goal in enumerate(TARGET):
                                j=sums.searchsorted(goal)
                                assert before[i,b,t,a]==(MISS if j==len(sums) else (j+1)*step)
                                audit+=1
                else:
                    bank=np.bincount((y//8)*128+x//8,minlength=128**2)
                    answers[i]=bank[cell[i]]
                    assert np.max(answers[i])<=S
                    if geo=="tile":
                        assert answers[i,0].sum()==answers[i,3].sum()
            elif geo=="pixel":
                assert (before[i,:,:,:len(names)]==MISS).all()
                audit+=9*len(names)
        recons[geo]=answers
        cum=answers.cumsum(2)
        for t,goal in enumerate(TARGET):
            hit=cum>=goal
            used=np.where(alert[:,None],np.where(hit[:,:,-1],hit.argmax(2)+1,32)*S,0)
            yes=hit[:,:,-1].astype(int)
            if geo=="pixel":
                assert (before[:,0,t,:len(names)]==np.where(yes,used,MISS)).all()
            for a,name in enumerate(names):
                extra=np.zeros(len(pos),bool)
                if name in ("zoom","scatterzoom"):
                    extra=early&~hit[:,a,7]
                elif a in (1,2):
                    extra=calls[:,a]&early
                reset=3 if name=="scatterzoom" else 0
                d=yes[:,a]-yes[:,reset]
                walkpay=None
                if geo=="walk":
                    walkpay=(bridge[:,a,:]&(np.arange(32)*S<used[:,a,None])).sum()
                u=used[:,a]
                nonzero=pos&(yes[:,a]>0)
                data.append(dict(mode=geo,goal=goal,arm=name,found=yes[:,a].sum(),tiny=yes[tiny,a].sum(),total=u.sum(),
                                 first=hit[:,a,0].sum(),before=hit[:,a,7].sum(),extra=extra.sum(),extra_normal=extra[~pos].sum(),
                                 positive=u[pos].sum(),gain=sum(d>0),lost=sum(d<0),bridge=walkpay))
                for j in (1,2,4,8,9,12,16,24,32):
                    front.append(dict(mode=geo,goal=goal,arm=name,cap=j*S,found=hit[:,a,j-1].sum(),
                                      tiny=hit[tiny,a,j-1].sum(),spent=np.minimum(u,j*S).sum()))
                if name in ("mixed","zoom","high11","either11"):
                    scenes.extend(scenarios(name,geo,goal,u,extra,pos,alert))
                if name!="zoom":
                    continue
                assert (answers[:,:1,:8]==answers[:,a:a+1,:8]).all()
                assert (d[~extra]==0).all() and (u[~extra]==used[~extra,0]).all()
                for q in P:
                    m=p==q
                    by.append(dict(mode=geo,goal=goal,product=q,early=(m&early).sum(),extra=extra[m].sum(),
                                   fp=(m&extra&~pos).sum(),up=(d[m]>0).sum(),loss=(d[m]<0).sum(),
                                   tiny_up=(d[m&tiny]>0).sum(),tiny_loss=(d[m&tiny]<0).sum(),
                                   delta=(u[m]-used[m,0]).sum()))
                for i in np.flatnonzero(extra):
                    trials.append(dict(mode=geo,goal=goal,id=info[i]["id"],product=p[i],positive=int(pos[i]),tiny=int(tiny[i]),
                                       base=used[i,0] if yes[i,0] else MISS,zoom=u[i] if yes[i,a] else MISS,
                                       high=used[i,1] if yes[i,1] else MISS))
                for method,w,tail in schedules(p,early,extra,pos,d,rank):
                    m0,m1=ms[:,0].mean(1),ms[:,1].mean(1)
                    base=used[:,0]
                    pairs.append(dict(mode=geo,goal=goal,method=method,quota=w.sum(),fp=w[~pos].sum(),tail=tail,
                                      found=yes[:,0].sum()+w@d,tiny=yes[tiny,0].sum()+w[tiny]@d[tiny],
                                      up=w@(d>0),lost=w@(d<0),total=base.sum()+w@(u-base),
                                      replace=(m0+w*(m1-m0)).mean(),repeat=(m0+w*m1).mean()))
    assert audit==(21330 if "pixel" in recons else 0)
    for name,rows in dict(paths=data,quota=pairs,scenario=scenes,by=by,front=front,trials=trials).items():
        table(name+".csv",rows)
    np.savez_compressed(OUT/"responses.npz",**recons)
    save("summary.json",dict(inputs=parents(),audit=audit,modes=list(recons),arms=len(data)))


if __name__=="__main__":
    main()
