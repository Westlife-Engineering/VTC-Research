"""OI01a. Keep all deidentified rows including interrupted sentences. No case filtering."""
from collections import Counter
from common import parent_file,sha,read_jsonl,save
from locofields.freeze import dump
from scorecard import parents,read,table
from wirepath.review import decode
from wirepath.coding_long import CODES,LOCK
from wirepath.measure import desc_id

def main():
    ids=parents()
    uid,vid,prev=ids[:3]
    h=read(uid)
    assert h['inputs'][3]==prev and h['n']==25 and h['calls']==51
    p=parent_file(uid,'review.jsonl')
    assert sha(p.read_bytes())==h['review']==LOCK
    mapping={a['code']:decode(c) for a,c in zip(read_jsonl(p),CODES,strict=True)}
    assert len(mapping)==len(CODES)
    raw=read_jsonl(parent_file(uid,'long.jsonl'))
    assert len(raw)==len({(x['method'],x['ticket']) for x in raw})==51
    old={(x['ticket'],x['method']):x for x in read_jsonl(parent_file(prev,'reviewed.jsonl'))}
    labels=read_jsonl(parent_file(vid,'labels.jsonl'))
    out=[];agg=[]
    for m in ('full','ends','blind'):
        answers={v['ticket']:v for v in raw if v['method']==m}
        ctr=Counter()
        for y in labels:
            t=y['ticket']
            a=answers[t if m!='blind' else None]
            b=old[t,'native.'+m if m!='blind' else 'blind']
            assert a['previous'][:12]==b['description']
            assert a['desc']==desc_id(a['answer'])
            c,l,r=mapping[a['desc'][:12]]
            eos=a['answer']['stop']=='eos'
            color=c==y['color']
            pair=(l,r)==(y['left'],y['right'])
            text=a['answer']['raw'].lower()
            loc=l is not None and r is not None
            z=dict(same48=int(a['same']),eos=int(eos),network=int(any(v in text for v in ('rj45','rj-45','ethernet'))),
                 orange=int(c=='orange'),color_given=int(c is not None),color=int(color),left_given=int(l is not None),
                 left=int(l==y['left']),right_given=int(r is not None),right=int(r==y['right']),
                 pair_given=int(loc),pair=int(pair),same=int(loc and l==r),all3=int(pair and color),
                 all3_eos=int(eos and pair and color),both48=b['stats']['pair_given'],
                 gained_given=int(loc and not b['stats']['pair_given']),
                 lost_given=int(not loc and b['stats']['pair_given']),
                 left_one=int(l==1),above_max=int((l or 0)>y['L'] or (r or 0)>y['R']))
            out.append(dict(ticket=t,method=m,description=a['desc'][:12],code=[c,l,r],stats=z))
            ctr.update(z)
        agg.append(dict(method=m,n=len(labels),**dict(ctr)))
    table('long.csv',agg)
    save('summary.json',dict(inputs=ids,n=len(mapping),digest=dump('checked',out),changes=h['changed']))
if __name__=='__main__':main()
