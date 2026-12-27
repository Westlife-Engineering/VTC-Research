"""OL01. Use frozen image roles only. Compare fixed physical images under swapped reference order."""
import json,sys,time
from PIL import Image
import torch
from attentionqa.mass import representation
from common import OUT,expired,save,sha
from engine import tensor_hash
from fruitqa.read import setup
from matchref.design import ARMS,NULL,SIZE,orientation,prompts,turns,widths
from matchref.freeze import restore
from multitask.panel import rgb
from multitask.precision import recover
from pairingqa.run_pair import render,compress,decode,check
from scorecard import parents,read

def encode(e,row):
    im=rgb(row).resize((392,392),Image.Resampling.BICUBIC)
    p=e.prepare(im,392,taps=(16,))
    p['repair']=recover(e,p)
    p['im']=im
    for kind in ('full','mean'):
        p[kind]=representation(p['visual'],kind)
    p['none']=(p['visual'][:0],p['full'][1][:0])
    p.pop('blocks')
    return p

def process(e,rd,images,ts,ws,name,verify,tests):
    lanes=[dict(selected=p[w]) for w,p in zip(ws,images,strict=True)]
    batch=[compress(t,lanes,'selected') for t in ts]
    signatures=[]
    for b,t in zip(batch,ts):
        assert b['text']==t['text']+sum(SIZE[x] for x in ws)
        for i,w in enumerate(ws):
            inside=torch.isin(b['keep'],t['ix'][i])
            assert int(inside.sum())==SIZE[w]
            assert torch.equal(b['bare'][0,inside],images[i][w][0])
        signatures.append(dict(template=t['text_hash'],text=t['text'],total=b['text'],pos=tensor_hash(b['pos'])))
    if torch.equal(batch[0]['pos'][:,:,-1],batch[1]['pos'][:,:,-1]):
        ans=decode(rd,batch)
    else:
        ans=[decode(rd,[b])[0] for b in batch]
    if verify:
        for j,(b,t,y) in enumerate(zip(batch,ts,ans)):
            test=check(e,rd,t,b,y,name=='full' and not any(p['repair'] for p in images))
            assert test['err']<.2
            if 'native_tokens' in test:test['same_path']=test['native_tokens']==y['tokens']
            tests.append(dict(arm=name,field=j,**test))
    return dict(widths=[SIZE[w] for w in ws],sig=signatures,answers=ans)

@torch.inference_mode()
def main():
    fold=int(sys.argv[1])
    ids=parents()
    assert fold in (0,1)
    groups=[g for g in restore(ids[0],'groups') if g['fold']==fold]
    assert len(groups)==12
    rows={r['ticket']:r for r in restore(ids[0],'assets')}
    e,rd=setup('7B',ids,tuple('AB'))
    tests=[];evidence={};start=time.monotonic()
    files=OUT/'triples.jsonl'
    with files.open('x') as f:
        for m,g in enumerate(groups):
            expired()
            if m%2==0:cache={}
            cat=g['category']
            questions=prompts(cat)
            assert questions==read(ids[0])['prompts'][cat]
            for ticket in g['targets']+g['refs']:
                r=rows[ticket]
                assert cat==r['category']
                if ticket in cache:continue
                p=encode(e,r)
                cache[ticket]=p
                evidence[ticket]=dict(image=r['sha256'],repair=p['repair'],
                         content={k:tensor_hash(p[k][0]) for k in ('full','mean')})
            for i,q in enumerate(g['targets']):
                for j in range(2):
                    expired()
                    ref=orientation(g,j)
                    imgs=[cache[t] for t in (q,*ref)]
                    templates=[render(e,imgs,word,make_turns=turns) for word in questions]
                    rec=dict(group=g['group'],query=q,order=j,refs=ref,arms={})
                    for name in (*ARMS,*NULL):
                        # Blind and references-only inputs have identical retained embeddings across targets.
                        if i>0 and name in NULL:continue
                        rec['arms'][name]=process(e,rd,imgs,templates,widths(name,j),name,
                                                 m==i==j==0,tests)
                    print(json.dumps(rec,separators=(',',':'),allow_nan=False),file=f,flush=True)
            print(m+1,cat,rd.calls,round(time.monotonic()-start,2),flush=True)
    assert len(evidence)==48
    save('evidence.json',evidence)
    save('summary.json',dict(inputs=ids,fold=fold,n=len(groups)*8,model='7B',tokens=rd.ids,cap=8,
         calls=rd.calls,checks=tests,side=392,arms=ARMS,controls=NULL,triples=sha(files.read_bytes()),
         peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))
if __name__=='__main__':main()
