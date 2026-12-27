"""PN00. Freeze the initial OF and OG photos together before asking for status."""
from collections import Counter
from pathlib import Path
import json

from transformers import AutoTokenizer
from amend.panel import SETS,select
from common import OUT,expired,read_jsonl,parent_file,sha,save
from contrast.assets import directory
from multitask.panel import rgb
from multitask.release import manifest,MMAD_SHA
from priordraft import design
from scorecard import parents,read


def lock():
    return dict(arms=design.ARMS,keys=design.KEYS,cap=design.CAP,
                prompts={c:design.prompts(c) for c in SETS},
                design=sha(Path(design.__file__).read_bytes()))


def jobs(uid):
    h=read(uid)
    assert h['protocol']==json.loads(json.dumps(lock())) and h['manifest']==MMAD_SHA
    rows=read_jsonl(parent_file(uid,'images.jsonl'))
    assert len(rows)==h['n']==len({r['sha256'] for r in rows})
    return rows


def main():
    ids=parents()
    of=read_jsonl(parent_file(ids[0],'labels.jsonl'))
    assert of==select(read(ids[0])['inputs'][0])
    pos={r['image']:r for r in of if r['order']==0}
    og=read_jsonl(parent_file(ids[1],'normals.jsonl'))
    neg={r['sha256']:r['source'] for r in og if r['source']!='gray'}
    assert len(pos)==len(neg)==24 and not pos.keys()&neg.keys()
    gold={}
    images=[]
    for r in manifest():
        h=r['sha256']
        if h not in pos and h not in neg:
            continue
        expired()
        c=r['category']
        assert r['source']=='MVTec-AD' and h not in gold
        assert r['status']==('normal' if h in neg else 'abnormal')
        if h in pos:
            assert pos[h]['uid']==r['id'] and pos[h]['category']==c
        else:
            assert c==neg[h]
        assert rgb(r).width>0
        gold[h]=dict(category=c,defect=int(h in pos),where=pos.get(h,{}).get('where',-1))
        images.append(dict(category=c,image=r['image'],sha256=h))
    assert Counter((r['category'],r['where']) for r in gold.values())=={
        (c,k):(4 if k==-1 else 2) for c in SETS for k in (-1,0,1)}
    tok=AutoTokenizer.from_pretrained(directory('7B'),local_files_only=True)
    changes={}
    for c in SETS:
        seq=[tok.encode(t,add_special_tokens=False) for t in design.prompts(c).values()]
        assert len({len(t) for t in seq})==1, (c,[len(t) for t in seq])
        diff=[[i for i,(a,b) in enumerate(zip(seq[p],seq[q])) if a!=b]
              for p,q in ((0,1),(0,2),(1,2),(2,3),(2,4),(3,4))]
        print(c,len(seq[0]),diff)
        assert all(len(g)==1 for g in diff) and diff[0]==diff[1]==diff[2]!=diff[3]==diff[4]==diff[5]
        changes[c]=dict(length=len(seq[0]),offsets=diff)
    with (OUT/'images.jsonl').open('x') as f:
        for r in sorted(images,key=lambda x:(x['category'],x['sha256'])):
            print(json.dumps(r),file=f)
    save('truth.json',gold)
    save('summary.json',dict(inputs=ids,n=len(images),manifest=MMAD_SHA,protocol=lock(),tokens=changes))


if __name__=='__main__':
    main()
