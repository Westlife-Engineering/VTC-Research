"""MA01. Reuse F01L's coordinates with no labels. One shared Q-selected mask per Q,N pair."""
import sys,time
import numpy as np
import torch
from PIL import Image
from common import OUT,expired,parent_file,read_jsonl,save,sha
from contrast.score import P
from F01.read import Single,question
from roles.data import load_rgb
from scorecard import parents
from semanticpair.cards import crop
from shiftphase.design import sources
from spatialzoom.regions import donor

ARMS=('hot','spread','other')
SPREAD=np.array([8*(2*i+i%2)+2*j+j%2 for i in range(4) for j in range(4)])

def hot(obs):
    v=np.asarray(obs['local']).reshape(64,4).max(1)
    return np.sort(np.argsort(-v,kind='stable')[:16])

def prepare(a,patch,old):
    im=patch.resize((224,224),Image.Resampling.BICUBIC)
    assert sha(im.tobytes())==old['sha']
    if a.count<2:
        z,_=a.run(patch)
        np.testing.assert_array_equal(z['z'],old['z'])
    p=a.engine.prepare(im,224,taps=(20,),prompt=question(0))
    assert torch.equal(p['ids'],a.ids0)
    return p,a.feat(p['blocks'].pop(20)).flatten(0,1)

def run(a,p,normal,ix,code):
    q=p['visual']; n=normal['visual']; e=a.engine
    full=[q,n]; short=[]
    pre=a.prefix
    prompt=a.live[code:code+1]
    context=dict(p,before=prompt[:,:pre],after=prompt[:,pre+64:])
    assert torch.equal(a.pos[:,code],p['pos'][:,0])
    for j in ix:
        assert j.shape==(16,) and np.all(j[1:]>j[:-1]) and j[0]>=0 and j[-1]<64
        xy=torch.as_tensor(j,device=q.device)
        for x,y in ((q,n),(n,q)):
            z=y.clone()
            z[xy]=x[xy]
            full.append(z)
            short.append(e.assemble(context,x[xy],xy))
    if code==4:
        assert code==4
        for c,g in [(ix[0],ix[2]),(ix[2],ix[0]),(ix[0][::-1].copy(),ix[0])]:
            u,v=[torch.as_tensor(t,device=q.device) for t in (c,g)]
            for x in (q,n):
                short.append(e.assemble(context,x[u],v))
    b=prompt.repeat(9,1,1)
    b[:,a.prefix:a.prefix+64]=torch.stack(full+[q])
    def keys(b,pos):
        out=e.lm(inputs_embeds=b,position_ids=pos,attention_mask=None,use_cache=False).last_hidden_state
        return e.model.lm_head(out[:,-1]).float()[:,a.j].cpu().numpy()
    z=keys(b,a.pos)
    np.testing.assert_array_equal(z[0],z[-1])
    s=torch.cat([v['inputs_embeds'] for v in short],0)
    assert b.shape[1]==143 and s.shape[1]==95
    low=keys(s,torch.cat([v['position_ids'] for v in short],1))
    return np.concatenate([z[:-1],low],0)

@torch.inference_mode()
def main():
    shard=int(sys.argv[1])
    code=int(sys.argv[2]) if len(sys.argv)>2 else 0
    assert code in (0,4)
    chain=parents()
    jobs=chain[shard]
    raw={v['id']:v for v in read_jsonl(parent_file(jobs,'observations.jsonl'))}
    bank={v['key']:v for v in read_jsonl(parent_file(jobs,'templates.jsonl'))}
    panel=sources(chain[2])
    a=Single()
    start=time.monotonic(); total=0; warm=0
    for product in P[shard::2]:
        rows,refs=panel[product]
        rows=rows[16:]
        ref=[load_rgb(r).resize((392,392),Image.Resampling.BICUBIC) for r in refs]
        cache={}; different=donor(rows)
        ids=[r['id'] for r in rows]
        out=[]; sel=[]; coords=[]
        if code:
            with np.load(parent_file(chain[4+shard],product+'.npz')) as original:
                np.testing.assert_array_equal(ids,original['ids'])
                np.testing.assert_array_equal(different,original['other'])
                fixed=original['sel']
        for i,r in enumerate(rows):
            expired()
            rgb=load_rgb(r)
            item=raw[r['id']]
            assert item['product']==product and r['role']=='dev' and len(item['obs'])==2
            coords.append(item['win'])
            for k,(w,o) in enumerate(zip(item['win'],item['obs'],strict=True)):
                patch=crop(rgb,w)
                y,x=divmod(w[0],14)
                patches=[im.crop((x*28,y*28,(x+2)*28,(y+2)*28)) for im in ref]
                td=np.stack([np.asarray(t,np.int32) for t in patches])-np.asarray(patch,np.int32)
                d=(td*td).sum((1,2,3))
                np.testing.assert_array_equal(o['rgb'],d)
                idx=int(d.argmin())
                key=f'{product}.{w[0]}.{idx}'
                assert o['ref']==key
                if key not in cache:
                    cache[key]=prepare(a,patches[idx],bank[key])
                    warm+=1
                n,vec=cache[key]
                p,query=prepare(a,patch,o)
                dist=(1-query@vec.T).min(-1).values.cpu().numpy()
                np.testing.assert_array_equal(dist,o['local'])
                ix=np.stack([hot(o),SPREAD,hot(raw[ids[different[i]]]['obs'][k])])
                sel.append(ix)
                if code:
                    np.testing.assert_array_equal(ix,fixed[i,k])
                z=run(a,p,n,ix,code)
                np.testing.assert_array_equal(z[:2],[o['z'][code],bank[key]['z'][code]])
                assert np.isfinite(z).all()
                out.append(z)
            total+=1
            if total%20==1:
                print(product,total,warm,round(time.monotonic()-start,2),flush=True)
        np.savez(OUT/(product+'.npz'),ids=ids,win=coords,other=different,
                 sel=np.stack(sel).reshape(len(rows),2,3,16),z=np.stack(out).reshape(len(rows),2,20 if code else 14,9))
    save('summary.json',dict(inputs=chain,shard=shard,products=P[shard::2],n=total,templates=warm,
         checks=a.check,questions=a.meta,code=code,arms=ARMS,extra=["hot_at_other","other_at_hot","reverse_order"] if code else [],keys='Q,N,three(insert,delete),three(shortQ,shortN)',
         pixels=True,local=True,first=True,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()))

if __name__=='__main__':
    main()
