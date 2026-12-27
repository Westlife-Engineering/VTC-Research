"""Single-item responses before options. Frozen pairing is used only for membership."""
import json
import time
import torch
from PIL import Image
from engine import Engine,tensor_hash
from common import expired,save,OUT,sha
from scorecard import parents,read
from multitask.panel import panel,rgb
from multitask.read import recover,selectors,SIDE
from multitask.vqa import Answer

QUESTION="There is a defect in the object. What is the appearance of the defect?"

@torch.inference_mode()
def main():
    images=panel(parents()[0])
    indexes=sorted(x for ij in read(parents()[2])['pairs'] for x in ij)
    assert len(set(indexes))==len(indexes)==86
    e=Engine()
    reader=Answer(e)
    s=time.monotonic()
    cap=32
    repairs=[]
    stats={k:dict(prefill=0,generated=0,limit=0) for k in ['full','mean']}
    with (OUT/'records.jsonl').open('x') as f:
        for j,i in enumerate(indexes):
            expired()
            im=rgb(images[i]).resize((SIDE,SIDE),Image.Resampling.BICUBIC)
            p=e.prepare(im,SIDE,taps=(16,),prompt=QUESTION)
            rep=recover(e,p)
            if rep:repairs.append(dict(index=i,**rep))
            p['template']=sha(p['prompt_text'].encode())
            v=p['visual']
            ids,tiles,grid,_,_=selectors(v.new_zeros(196))
            row=dict(index=i,rgb=sha(im.tobytes()),id=images[i]['id'],template=p['template'])
            for k,u,ix in [('full',v,ids),('mean',v[tiles].float().mean(1).half(),grid)]:
                result,=reader.run(p,[p],u,ix,k,check=(0,) if j==0 else (),cap=cap)
                if not j and k=='full':
                    direct_args=dict(input_ids=p['ids'],attention_mask=p['mask'],pixel_values=p['pixels'],
                        image_grid_thw=p['grid'],do_sample=False,max_new_tokens=cap,use_cache=True)
                    default=e.model.generate(**direct_args)
                    direct=e.model.generate(**direct_args,repetition_penalty=1.0)
                    pre=p['ids'].shape[-1]
                    native=dict(default_penalty=e.model.generation_config.repetition_penalty,
                        default=default[0,pre:].tolist(),greedy=direct[0,pre:].tolist(),replay=result['tokens'])
                    save('pilot.json',native)
                    assert torch.equal(p['ids'],direct[:,:pre]) and result['tokens']==direct[0,pre:].tolist()
                row[k]=dict(raw=result['raw'],tokens=result['tokens'],stop=result['stop'],vis=tensor_hash(u),prefill=p['text']+len(u))
                stats[k]['prefill']+=row[k]['prefill']
                stats[k]['generated']+=len(result['tokens'])
                stats[k]['limit']+=int(result['stop']=='cap')
            print(json.dumps(row,ensure_ascii=False),file=f,flush=True)
            if j%8==0:print(j+1,len(indexes),round(time.monotonic()-s,2),flush=True)
    save('summary.json',dict(inputs=parents(),question=QUESTION,n=len(indexes),side=SIDE,stats=stats,
          cap=cap,batch=1,repair=repairs,checks=reader.checks,native_first_trajectory=True,default_same=native["default"]==native["greedy"],
          digest=sha((OUT/'records.jsonl').read_bytes()),lock=e.lock,seconds=time.monotonic()-s))
if __name__=='__main__':main()
