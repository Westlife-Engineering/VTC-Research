"""R4. Keep the ordered 16 support embeddings. Remove only marked text or their coordinate gaps."""
import torch

# Gap at the first title, actual title number, second coordinate gap, image tags, and words.
DESIGNS={
    'one':(0,0,0,0,0), 'headgap':(1,0,0,0,0), 'number':(1,1,0,0,0),
    'space':(1,0,1,0,0), 'open':(1,1,1,0,0), 'tags':(1,1,1,1,0),
    'words':(1,1,1,0,1), 'two':(1,1,1,1,1)
}
NUMBER=(220,16)
BRIDGE=(151653,198,12206,5785,220,17,510,151652)


def verify_prompt(host,q):
    ids,_,spans,_,_=host.text.encode(q['prompt'],tuple(q['letters']),2)
    a=spans[0][1]
    b,c=spans[1]
    assert tuple(ids[a-4:a-2].tolist())==NUMBER and tuple(ids[b:c].tolist())==BRIDGE
    assert tuple(ids[a-2:a].tolist())==(510,151652)
    return a


def intervene(packed,policy,start):
    x,p,opt,spans=packed
    if len(spans)!=3 or policy not in DESIGNS:
        raise ValueError('R4 requires a verified two-slot prompt')
    (a,b),(c,d),(u,v)=spans
    assert a==start and b-a==8 and c-b==8 and d-c==8 and v-u==64
    gh,h,gb,t,w=DESIGNS[policy]
    drop=[]
    if not h:
        drop.extend((a-4,a-3))
    if not t:
        drop.extend((b,c-1))
    if not w:
        drop.extend(range(b+1,c-1))
    idx=torch.tensor([j for j in range(len(x)) if j not in drop],device=x.device)
    z=x.index_select(0,idx)
    pos=p.clone()
    if not gh:
        pos[:,a-2:]-=2
    if not gb:
        pos[:,c:]-=24
    pos=pos.index_select(1,idx)
    def before(i):
        return i-sum(j<i for j in drop)
    mapped=[(before(i),before(j)) for i,j in spans]
    assert mapped[-1][1]-mapped[-1][0]==64 and mapped[1][0]-mapped[0][1]==2*t+6*w
    meta=dict(policy=policy,deleted=sorted(drop),reference_spans=mapped[:2],query_span=mapped[-1],
              shift_vs_one=2*gh+24*gb,added_vs_one=2*h+2*t+6*w)
    from .host import tensor_hash
    meta['reference_sha256']=tensor_hash(torch.cat([z[l:r] for l,r in mapped[:2]]))
    meta['query_sha256']=tensor_hash(z[mapped[2][0]:mapped[2][1]])
    return (z,pos,opt,mapped),meta
