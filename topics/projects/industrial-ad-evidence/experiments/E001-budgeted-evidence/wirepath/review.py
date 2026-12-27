"""OI01. Score the deidentified readback, including omissions and the truncation boundary."""
from collections import Counter
from common import sha,parent_file,read_jsonl,save
from scorecard import read,parents,table
from locofields.freeze import dump
from wirepath.measure import desc_id
from wirepath.coding import CODES,LOCK

def decode(code):
    assert len(code)==3 and code[0] in 'RBYOX?' and all(c in '?0123456789' for c in code[1:])
    c=dict(R='red',B='blue',Y='yellow',O='orange',X='other').get(code[0])
    l,r=[int(i) if i!='?' else None for i in code[1:]]
    return c,l,r

def main():
    ids=parents()
    uid,rid,vid=ids[:3]
    assert read(uid)['inputs'][1:3]==[vid,rid]
    f=parent_file(uid,'review.jsonl')
    assert sha(f.read_bytes())==read(uid)['review']==LOCK
    coding={s['code']:decode(v) for s,v in zip(read_jsonl(f),CODES,strict=True)}
    raw=read_jsonl(parent_file(rid,'read.jsonl'))
    blind=read(rid,'blind.json')
    truths=read_jsonl(parent_file(vid,'labels.jsonl'))
    items=[];counts=[]
    for m in ('native.full','native.ends','blind'):
        data=[]
        for a,y in zip(raw,truths,strict=True):
            assert a['ticket']==y['ticket']
            arm=blind if m=='blind' else a['arms'][m]
            ans=arm['free']['answer']
            key=desc_id(ans)[:12]
            c,l,r=coding[key]
            pair=(l,r)==(y['left'],y['right'])
            color=c==y['color']
            z=dict(network=int(any(k in ans['raw'].lower() for k in ('ethernet','rj45','rj-45'))),orange=int(c=='orange'),eos=int(ans['stop']=='eos'),color_given=int(c is not None),color=int(color),
                   left_given=int(l is not None),left=int(l==y['left']),
                   right_given=int(r is not None),right=int(r==y['right']),
                   pair_given=int(l is not None and r is not None),pair=int(pair),
                   same=int(l is not None and l==r),all3=int(pair and color),
                   all3_eos=int(pair and color and ans['stop']=='eos'))
            items.append(dict(ticket=y['ticket'],method=m,description=key,code=[c,l,r],stats=z))
            data.append(z)
        g=Counter()
        for x in data:g.update(x)
        counts.append(dict(method=m,n=len(data),**dict(g)))
    table('free.csv',counts)
    save('summary.json',dict(inputs=ids,n=len(coding),digest=dump('reviewed',items)))
if __name__=='__main__':main()
