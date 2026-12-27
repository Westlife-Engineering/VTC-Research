"""MB05. Independent full-factorial checks, exact prompt pairs and composition."""
import numpy as np
from common import sha,parent_file,read_jsonl,save
from binding.panel import CS,base,rows
from rowlink.marks import draw,layouts,questions,label
from scorecard import read,table,parents

TASKS=("top","bottom","same","different")
UV=np.array(CS)
INTER=UV.prod(1)
H=np.array([np.ones(4),*UV.T,INTER])
assert (H@H.T==4*np.eye(4)).all()


def load(run):
    s=read(run)
    rec=read_jsonl(parent_file(run,"events.jsonl"))
    assert s["questions"]==questions() and s["n"]==len(rec)
    data=list(rows(range(6),s["start"],s["end"]))
    assert len(rec)==4*len(data)==4*len(set(d["group"] for d in data))
    for i,row in enumerate(data):
        rgb=base(row)
        images={}
        for a,(u,v) in enumerate(CS):
            d=rec[4*i+a]
            assert (row["product"],row["id"],u,v)==(d["product"],d["id"],d["u"],d["v"])
            im=np.asarray(draw(rgb,u,v))
            assert d["base"]==sha(rgb.tobytes()) and d["rgb"]==sha(im.tobytes())
            images[u,v]=im
            for tag,z in d["arms"].items():
                assert z["k"]==s["rows"][tag]==len(layouts()[tag])
                assert z["coords"]==rec[0]["arms"][tag]["coords"]
                assert len(z["top"])==len(z["mass"])==len(z["pair"])==16
        for (u,v),im in images.items():
            assert np.array_equal(im[:196],images[u,-v][:196])
            assert np.array_equal(im[196:],images[-u,v][196:])
            delta=(im!=images[1,1]).any(2)
            assert delta.sum()==800*((u<0)+(v<0))
            def counts(a):
                return np.unique(a[delta],axis=0,return_counts=True)
            assert all(np.array_equal(x,y) for x,y in zip(counts(im),counts(images[1,1])))
    return s,rec,data


def n(a):
    return int(a.sum())


def joint(ok,margin,truth):
    # n workers x 4 layouts x 4 questions x (color x option order)
    t,b,s,d=[ok[:,:,i] for i in range(4)]
    eq=margin[:,:,0]*margin[:,:,1]*INTER[None,:,None]>0
    delta=(margin[:,:,2]-margin[:,:,3])*INTER[None,:,None]>0
    assert np.array_equal(eq,(t&b)|((margin[:,:,0]*truth[:,:,0]<0)&(margin[:,:,1]*truth[:,:,1]<0)))
    return dict(n=t.size,top=n(t),bottom=n(b),located=n(t&b),same=n(s),different=n(d),
            reverse=n(s&d),all4=n(t&b&s&d),loc_neither=n(t&b&~s&~d),rel_neither=n(s&d&~t&~b),
            eq=n(eq),double_wrong=n(eq&~(t&b)),delta=n(delta),
            single4=n((t&b).all(1)),eq4=n(eq.all(1)),reverse4=n((s&d).all(1)),delta4=n(delta.all(1)),
            same4=n(s.all(1)),diff4=n(d.all(1)),top4=n(t.all(1)),bottom4=n(b.all(1)),
            prompt_sets=eq.shape[0]*4)


def measure(run):
    s,rec,data=load(run)
    prefix=s["model"]+"B-"+s["stage"]
    main,details,bycase,products,fact,combined=[],[],[],[],[],[]
    q=questions()
    target=np.array([[label(x,u,v) for x in q] for u,v in CS])[None].reshape(1,4,4,4)
    assert (target.sum(1)==0).all()
    tok=np.array(s['tokens'])
    answers=np.where(target>0,tok[:,0].reshape(1,1,4,4),tok[:,1].reshape(1,1,4,4))
    for arm in s["rows"]:
        def arr(key):
            return np.array([d["arms"][arm][key] for d in rec])
        g=(arr("pair")[:,:,0]-arr("pair")[:,:,1]).reshape(-1,4,4,4)
        top=arr("top").reshape(g.shape)
        mass=arr("mass").reshape(g.shape)
        ok=g*target>0
        exact=top==answers
        usable=(top[...,None]==tok.reshape(1,1,4,4,2)).any(-1)
        assert np.isfinite(g).all() and np.isfinite(mass).all()
        combined.append(dict(arm=arm,**joint(ok,g,target)))
        for item in sorted(set(d["product"] for d in data)):
            ids=np.array([d["product"]==item for d in data])
            products.append(dict(arm=arm,product=item,**joint(ok[ids],g[ids],target)))
        for a,(u,v) in enumerate(CS):
            bycase.append(dict(arm=arm,u=u,v=v,n=ok[:,a,0].size,
                    **{w:n(ok[:,a,i]) for i,w in enumerate(TASKS)}))
        for i,task in enumerate(TASKS):
            dx=g[:,:,i]
            y=target[:,:,i]
            win=ok[:,:,i]
            coef=np.einsum('th,bhc->btc',H,dx)/4
            want=1+i if i<2 else 3
            orient=y[:,0]
            slope=coef[:,want]*orient
            aligned=(orient[:,None,:]*dx)
            signs=H[want]
            sep=aligned[:,signs>0].min(1)>aligned[:,signs<0].max(1)
            fact.append(dict(arm=arm,task=task,sets=sep.size,positive=n(slope>0),
                   slope=slope.mean(),separated=n(sep),abs_bias=abs(coef[:,0]).mean(),
                   abs_u=abs(coef[:,1]).mean(),abs_v=abs(coef[:,2]).mean(),
                   abs_uv=abs(coef[:,3]).mean()))
            def report(j):
                p=dx[:,:,j]
                z=y[:,:,j]
                w=win[:,:,j]
                x=exact[:,:,i,j]
                yes=usable[:,:,i,j]
                return dict(arm=arm,task=task,n=w.size,correct=n(w),ties=n(p==0),hit=n(x),
                     outside=n(~yes),mass=mass[:,:,i,j].mean(),first=n(p>0),
                     positive=n(w&(z>0)),negative=n(w&(z<0)),margin=(p*z).mean(),
                     robust=n(p*z>.1),sets=w.size//4,all4=n(w.all(1)),free4=n(x.all(1)),
                     uflip=n(w[:,:2]&w[:,2:]),vflip=n(w[:,::2]&w[:,1::2]))
            main.append(dict(**report(slice(None)),order_both=n(win[:,:,::2]&win[:,:,1::2]),
                       redblue_both=n(win[:,:,:2]&win[:,:,2:]),all16=n(win.all((1,2)))))
            for j in range(4):
                z=q[i*4+j]
                details.append(dict(**report(j),color=z["color"],order=z["order"]))
    for key,tab in zip(("task","question","case","product","factor","joint"),
                       (main,details,bycase,products,fact,combined)):
        table(prefix+"-"+key+".csv",tab)
    print(prefix,next(d for d in combined if d["arm"]=="full"),flush=True)
    print([(m["task"],m["correct"],m["n"],m["outside"]) for m in main if m["arm"]=="full"])
    return dict(run=run,model=s["model"],n=len(data),stage=s["stage"],full=next(d for d in combined if d["arm"]=="full"),
            maxpair=max(t["pair_error"] for t in s["checks"]),topmatch=all(t["top_match"] for t in s["checks"]))


if __name__=="__main__":
    save("summary.json",measure(parents()[0]))
