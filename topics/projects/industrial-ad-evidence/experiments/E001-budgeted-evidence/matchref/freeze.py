"""OL00. Audit complete OF00 crosses and move all labels out of the inference view."""
from collections import Counter
from itertools import product
from common import parent_file,read_jsonl,save,sha,expired
from amend.panel import SETS,queries,select
from locofields.freeze import dump
from matchref.design import design,prompts
from multitask.panel import rgb
from scorecard import parents,read,table

def restore(uid,k):
    h=read(uid)
    path=parent_file(uid,k+'.jsonl')
    assert h[k]==sha(path.read_bytes())
    return read_jsonl(path)

def main():
    ids=parents()
    uid=ids[0]
    meta=read(uid)
    raw=restore(uid,'labels')
    assert raw==select(meta['inputs'][0]) and min(r['gap'] for r in raw)>=.02
    q=queries(uid)
    assets=[{k:r[k] for k in ('ticket','category','image','sha256')} for r in q]
    lookup={r['ticket']:r for r in assets}
    assert len(lookup)==len(set(r['sha256'] for r in q))==72
    for r in raw:
        expired()
        a=lookup[r['ticket']]
        assert r['image']==a['sha256'] and r['category']==a['category']
        with rgb(a) as im:
            assert im.mode=='RGB'
    jobs,keys=design(raw)
    refs=set();targets=set();seen=set();summary=[]
    for g in jobs:
        c=g['category']
        tickets=g['refs']+g['targets']
        assert len(set(tickets))==6 and all(lookup[t]['category']==c for t in tickets)
        assert refs.isdisjoint(g['refs'])
        refs.update(g['refs']);targets.update(g['targets'])
        gold=[r for r in keys if r['group']==g['group']]
        assert len(gold)==4 and Counter(tuple(r['desired']) for r in gold)==Counter(product((0,1),repeat=2))
        assert {r['ticket'] for r in gold}==set(g['targets'])
        for r in gold:
            for rev in (0,1):
                question=(r['ticket'],*g['refs'][::1-2*rev])
                assert question not in seen and len(set(question))==3
                seen.add(question)
        summary.append(dict(group=g['group'],category=c,axis=SETS[c][0],fold=g['fold'],
            agree=sum(r['kind']=='agree' for r in gold),split=sum(r['kind']=='split' for r in gold),
            first_type=sum(r['desired'][0]==0 for r in gold),first_place=sum(r['desired'][1]==0 for r in gold)))
    assert len(refs)==48 and len(targets)==24 and not refs&targets and len(seen)==192
    table('panel.csv',summary)
    save('summary.json',dict(inputs=ids,images=len(assets),ordered=len(seen),n=len(keys),
         prompts={c:prompts(c) for c in SETS},groups=dump('groups',jobs),assets=dump('assets',assets),
         targets=dump('targets',keys)))
if __name__=='__main__':main()
