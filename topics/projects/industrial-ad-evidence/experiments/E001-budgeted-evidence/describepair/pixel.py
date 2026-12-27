"""Same two alternatives as MJ01 but offer them while the image is visible."""
import torch
from common import save,expired,sha
from scorecard import parents,read
from engine import Engine,tensor_hash,IMAGE_TOKEN
from multitask.panel import panel,rgb
from multitask.read import recover,selectors,SIDE
from multitask.vqa import Answer
from describepair.score import locked,ARMS
from describepair.notes import QUESTION
from PIL import Image

PROMPT=QUESTION+"\nWhich description better matches the defect?\nA. {left}\nB. {right}\nAnswer with only the letter A or B."

def prepare(e,im,prompt):
    t=e.inputs(im,SIDE,prompt=prompt)
    t['template']=sha(t['prompt_text'].encode())
    t['pos']=e.model.get_rope_index(t['ids'],t['grid'],attention_mask=t['mask'])[0]
    v=e.model.get_input_embeddings()(t['ids'])
    x=t['prefix']
    t['before']=v[:,:x].clone()
    t['after']=v[:,x+t['n']:].clone()
    return t

@torch.inference_mode()
def main():
    data,pairs,notes=locked()
    images=panel(parents()[0])
    e=Engine()
    rd=Answer(e)
    linked=read(parents()[5],'responses.json')
    prior={(r['arm'],r['i'],r['first']):r for r in linked}
    out=[];repairs=[]
    for j,(a,b) in enumerate(pairs):
        expired()
        pool=[];ts=[];meta=[]
        for i in (a,b):
            im=rgb(images[i]).resize((SIDE,SIDE),Image.Resampling.BICUBIC)
            assert notes[i]['rgb']==sha(im.tobytes())
            p=e.prepare(im,SIDE,taps=(16,),prompt=QUESTION)
            rep=recover(e,p)
            if rep:repairs.append(dict(index=i,**rep))
            pool.append(p)
            for first,second in [(a,b),(b,a)]:
                text=PROMPT.format(left=data[first]['describe'],right=data[second]['describe'])
                t=prepare(e,im,text)
                assert torch.equal(t['pixels'],p['pixels'])
                ts.append(t)
                meta.append(dict(a=a,b=b,i=i,first=first,second=second,template=t['template']))
        ids,tile,grid,_,_=selectors(pool[0]['visual'].new_zeros(196))
        v=torch.stack([p['visual'] for p in pool])
        for arm,xy,ix in [('full',v,ids),('mean',v[:,tile].float().mean(2).half(),grid)]:
            for u,i in enumerate((a,b)):
                assert tensor_hash(xy[u])==notes[i][arm]['vis']
            raw=rd.run(pool[0],ts,xy.repeat_interleave(2,dim=0),ix,arm,check=(0,1) if not j else (),cap=4)
            for k,(r,z) in enumerate(zip(meta,raw,strict=True)):
                t=ts[k]
                u=prior[arm,r['i'],r['first']]
                assert all(u[q]==r[q] for q in ('i','a','b','first','second'))
                if not j and k>=2:
                    test=e.assemble(t,xy[1],ix)
                    fresh=e.model(**test).logits[0,-1]
                    if arm=='full':
                        native=e.model(input_ids=t['ids'],attention_mask=t['mask'],pixel_values=t['pixels'],
                           image_grid_thw=t['grid'],use_cache=False).logits[0,-1]
                        assert torch.equal(fresh,native)
                    rd.checks.append(dict(name=arm,index=k,native=arm=='full',top_match=int(fresh.argmax())==z['tokens'][0],
                       pair=float((fresh[rd.letter[:2]].float()-fresh.new_tensor(z['scores'][:2]).float()).abs().max())))
                out.append(dict(**r,**z,arm=arm,n=t['text']+len(ix)))
    save('responses.json',out)
    save('summary.json',dict(inputs=parents(),n=len(out),template=PROMPT,checks=rd.checks,repairs=repairs,
         side=SIDE,lock=e.lock,batch=4,cap=4,prefill={k:sum(r['n'] for r in out if r['arm']==k) for k in ARMS},
         generated={k:sum(len(r['tokens']) for r in out if r['arm']==k) for k in ARMS},visual_checks=2*len(notes)))
if __name__=='__main__':main()
