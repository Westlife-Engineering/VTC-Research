"""MB05c. Same source rows. Pair questions and rejoin prior measurements with independent labels."""
from collections import Counter
import numpy as np
from common import read_jsonl,parent_file,save,sha
from scorecard import read,parents,table
from rowlink.score import load
from rowlink.marks import layouts
from rowlink.controls import tally,uncertainty,readcsv
from binding.panel import CS,P,cells


def h(x):
    return sha(np.asarray(x,dtype=np.int64).tobytes())


def recover(ev,tag):
    g=np.array([w['arms'][tag]['pair'] for w in ev])
    return (g[:,:,0]-g[:,:,1]).reshape(-1,4,16)


def result(mrun,crun):
    s=read(mrun)
    rm=s["run"]
    c=read(crun)
    assert c["inputs"][0]==rm and c["all_checks"]
    model=s["model"]+"B"
    meta,orig,data=load(rm)
    assert meta["model"]==s["model"]
    source={(d['id'],d['u'],d['v']):d for d in orig}
    ev=read_jsonl(parent_file(mrun,'masks.jsonl'))
    excl=[row for i,row in enumerate(data) if i%2<s['end']-1]
    assert len(excl)*4==len(ev)==s["n"]
    full=layouts()["both"]
    assert h(full)==orig[0]['arms']['both']['coords']
    a,b=[set(np.r_[cells(3,j),cells(11,j)]) for j in [3,11]]
    assert a==set(s['masks']['upper']) and b==set(s['masks']['lower'])
    assert not set(s['masks']['bg'])&(a|b)
    for i,r in enumerate(ev):
        assert r['id']==excl[i//4]['id'] and CS[i%4]==(r['u'],r['v'])
        assert r['rgb']==source[r['id'],r['u'],r['v']]['rgb']
        for tag,z in r['arms'].items():
            mode,pos=tag.split('_')
            ix=np.setdiff1d(full,s['masks'][pos]) if mode=='drop' else full
            assert z['k']==len(ix) and z['coords']==h(ix)
    rows,ctrl,detail,subset=[],[],[],[]
    for tag in meta["rows"]:
        x=tally(recover(orig,tag))
        d=next(t for t in c['summary'] if t['arm']==tag)
        assert all(int(d[k])==m.sum() for k,m in x.items())
        rows.append(dict(model=model,arm=tag,units=len(data),k=meta["rows"][tag],n_two=x['top'].size,
            n_four=x['four-loc'].size,**{k:int(m.sum()) for k,m in x.items()}))
    native=[source[r['id'],r['u'],r['v']] for r in ev]
    def arm(batch,tag):
        g=recover(batch,tag)
        top=np.array([w['arms'][tag]['top'] for w in batch]).reshape(-1,4,16)
        return g,top
    def pick(batch,z1,z2):
        q=[]
        for left,right in zip(arm(batch,z1),arm(batch,z2)):
            q.append(np.concatenate((left[:,:,:4],right[:,:,4:8]),axis=-1))
        return q
    readers={'shared':arm(native,'both'),'expanded':pick(native,'top','bottom')}
    for mode in ('drop','normal'):
        for role,i,j in [('other','lower','upper'),('target','upper','lower'),('bg','bg','bg')]:
            readers[mode+'-'+role]=pick(ev,mode+'_'+i,mode+'_'+j)
    uv=np.array(CS)[None,:,:,None]
    gold=uv*np.array([1,1,-1,-1])
    ids=meta['tokens'][0]
    assert all(v==ids for v in meta['tokens'][:8])
    raw={}
    for key,(g,word) in readers.items():
        g=g[:,:,:8].reshape(-1,4,2,4)
        word=word[:,:,:8].reshape(g.shape)
        org=g*gold
        first=word==np.where(gold>0,ids[0],ids[1])
        valid=(word==ids[0])|(word==ids[1])
        bycolor=org[:,:,:,:2]+org[:,:,:,2:]
        byorder=org[:,:,:,::2]+org[:,:,:,1::2]
        yes=org>0
        xx={'two_loc':yes.all(2),'two_eq':org.prod(2)>0,'two_first':first.all(2),
            'four_loc':(bycolor>0).all(2),'four_eq':bycolor.prod(2)>0,
            'four_safe':(bycolor>.1).all(2),'orders_loc':(byorder>0).all(2)}
        raw[key]=xx
        k=41 if key.startswith('drop') else 49
        donor=(8 if key.endswith('bg') else 16) if key.startswith('normal') else 0
        ctrl.append(dict(model=model,arm=key,units=len(excl),k=k,edit_cache=65 if key=='expanded' else 49,
                     normal_rows=donor,n_two=yes[:,:,0].size,n_four=bycolor[:,:,0].size,
                     upper=int(yes[:,:,0].sum()),lower=int(yes[:,:,1].sum()),outside=int((~valid).sum()),
                     **{k:int(w.sum()) for k,w in xx.items()},four_sweep=int(xx['four_loc'].all((1,2)).sum())))
        for j,p in enumerate(P):
            ix=np.array([r['product']==p for r in excl])
            detail.append(dict(model=model,arm=key,product=p,units=int(ix.sum()),
                          **{k:int(w[ix].sum()) for k,w in xx.items()}))
    for mode in ('drop','normal'):
        a=mode+'-other'
        for b in ('shared','expanded',mode+'-bg',mode+'-target'):
            for m in ('two_loc','two_first','four_loc','four_eq','orders_loc'):
                x,y=raw[a][m],raw[b][m]
                if len(excl)==6:
                    # Duplicate within each product to use the common 12-row product-draw routine.
                    d=uncertainty(x.repeat(2,axis=0),y.repeat(2,axis=0))
                    for k in ['n','ac','bc','gain','loss']:
                        d[k]//=2
                else:
                    d=uncertainty(x,y)
                assert d['gain']==(x&~y).sum() and d['loss']==(y&~x).sum()
                subset.append(dict(model=model,metric=m,arm=a,base=b,**d))
    return rows,ctrl,detail,subset


def main():
    sources=parents()
    data=[result(*sources[i:i+2]) for i in (0,2)]
    for key,a,b in zip(('rowlink-original','rowlink-mask','rowlink-mask-products','rowlink-mask-paired'),*data):
        table(key+'.csv',a+b)
    save('summary.json',dict(inputs=sources,totals=data[0][1]+data[1][1]))


if __name__=='__main__':
    main()
