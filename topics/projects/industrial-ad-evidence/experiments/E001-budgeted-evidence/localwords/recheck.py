"""MA04. Independent, real queries. Defect type is used to assemble the task, never to select a crop."""
import csv,time
import numpy as np
import torch
from PIL import Image
from common import OUT,expired,parent_file,read_jsonl,save,sha
from contrast.score import P
from engine import Engine,IMAGE_TOKEN
from F01.lock import load
from roles.data import load_rgb
from scorecard import parents,read
from semanticpair.cards import crop
from shiftphase.design import sources

def panel():
    par=parents()
    data=sources(par[2])
    with parent_file(par[6],'cases.csv').open() as f:
        y={r['id']:r['code'] for r in csv.DictReader(f)}
    assert len(y)==275
    groups=[]
    for i,product in enumerate(P):
        rows=data[product][0][16:]
        locked=load(par[4+i%2],product+'.npz')
        np.testing.assert_array_equal(locked['ids'],[r['id'] for r in rows])
        for r in rows:
            assert bool(r['label'])==(r['id'] in y) and r['role']=='dev'
        bins=[sorted([r for r in rows if y.get(r['id'],'OK')==t],key=lambda r:sha(('MA04/42/'+r['id']).encode()))
              for t in ('AK','HS','OK')]
        if not min(map(len,bins)): continue
        src={r['id']:r for r in read_jsonl(parent_file(par[i%2],'observations.jsonl'))}
        side=read(par[3])['methods'].index('b20')
        choice=load(par[3],product+'.npz')
        np.testing.assert_array_equal(locked['ids'],choice['ids'][16:16+len(rows)])
        for triple in zip(*bins):
            batch=[]
            for r in triple:
                key=r['id']
                j=rows.index(r)
                k=choice['choice'][16+j,side]
                w=src[key]['win'][k]
                np.testing.assert_array_equal(w,locked['win'][j,k])
                img=crop(load_rgb(r),w).resize((224,224),Image.Resampling.BICUBIC)
                assert sha(img.tobytes())==src[key]['obs'][k]['sha']
                batch.append((key,img,locked['sel'][j,k]))
            groups.append((product,batch))
    assert len(groups)==23 and len({t[0] for _,g in groups for t in g})==69
    return groups

def prompt(word):
    return 'Which image is more likely to show a '+word+' on the surface? Answer First or Second only.'

def prepare(e,imgs,word):
    msg=[dict(type='image',image=im) for im in imgs]+[dict(type='text',text=prompt(word))]
    text=e.processor.apply_chat_template([dict(role='user',content=msg)],tokenize=False,add_generation_prompt=True)
    p=e.processor(text=[text],images=imgs,return_tensors='pt')
    ids=p['input_ids'].to(e.device)
    mask=p['attention_mask'].to(e.device)
    grid=p['image_grid_thw'].to(e.device)
    assert grid.tolist()==[[1,16,16]]*2 and mask.all()
    pixels=p['pixel_values'].to(e.device,torch.half)
    pos=e.model.get_rope_index(ids,grid,attention_mask=mask)[0]
    q=e.tokenizer.encode(text,add_special_tokens=False)
    for token in ('First','Second'):
        assert e.tokenizer.encode(text+token,add_special_tokens=False)==q+e.tokenizer.encode(token,add_special_tokens=False)
    return dict(input_ids=ids,attention_mask=mask,image_grid_thw=grid,pixel_values=pixels,position_ids=pos,use_cache=False)

@torch.inference_mode()
def main():
    groups=panel()
    e=Engine()
    words=['pit','scratch']
    keys=[e.tokenizer.encode(k,add_special_tokens=False) for k in ('First','Second')]
    assert all(len(j)==1 for j in keys)
    keys=[j[0] for j in keys]
    start=time.monotonic(); out=[]; verified=0
    for j,(product,triple) in enumerate(groups):
        expired()
        for pair in [(0,1),(0,2),(1,2)]:
            for order in (pair,pair[::-1]):
                imgs=[triple[k][1] for k in order]
                p=prepare(e,imgs,words[0])
                visual=e.vi(p['pixel_values'],grid_thw=p['image_grid_thw'])
                assert visual.shape==(128,e.width)
                seq=[]
                for i,word in enumerate(words):
                    t=p if not i else prepare(e,imgs,word)
                    ids=t['input_ids']
                    assert torch.equal(p['pixel_values'],t['pixel_values'])
                    assert (ids!=p['input_ids']).sum()==i and torch.equal(p['position_ids'],t['position_ids'])
                    b=e.model.get_input_embeddings()(ids)
                    v=torch.where(ids[0]==IMAGE_TOKEN)[0].view(2,64)
                    assert (torch.diff(v,dim=1)==1).all() and v[1,0]>v[0,-1]+1
                    b[ids==IMAGE_TOKEN]=visual
                    ans=e.model(inputs_embeds=b,position_ids=t['position_ids'],attention_mask=t['attention_mask'],use_cache=False).logits[0,-1]
                    if not j:
                        assert torch.equal(e.model(**t).logits[0,-1],ans)
                        verified+=1
                    assert torch.isfinite(ans).all()
                    seq.append(ans[keys].float().tolist()+[int(ans.argmax())])
                out.append(seq)
        print(product,j+1,round(time.monotonic()-start,2),flush=True)
    np.savez(OUT/'pairs.npz',product=[p for p,g in groups],ids=[[t[0] for t in g] for p,g in groups],
             z=np.array(out).reshape(23,3,2,2,3))
    save('summary.json',dict(inputs=parents(),n=len(groups),verified=verified,keys=keys,
          prompts=[prompt(w) for w in words],sequence=ids.shape[1],seconds=time.monotonic()-start))

if __name__=='__main__':
    main()
