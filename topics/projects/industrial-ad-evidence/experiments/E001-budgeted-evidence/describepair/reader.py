"""No vision in this pass. Each item is one frozen record, two previously unseen descriptions."""
import torch
from common import save,expired,sha
from engine import Engine,IMAGE_TOKEN
from scorecard import parents
from describepair.score import locked,ARMS
from multitask.vqa import Answer

PROMPT=("An inspector recorded this observation about a defect:\n{note}\n"
        "Which description better matches the observation?\nA. {left}\nB. {right}\n"
        "Answer with only the letter A or B.")

def form(e,prompt):
    text=e.processor.apply_chat_template([dict(role='user',content=[dict(type='text',text=prompt)])],
            tokenize=False,add_generation_prompt=True)
    ids=e.tokenizer.encode(text,add_special_tokens=False)
    assert not set(ids)&{151652,151653,IMAGE_TOKEN}
    x=torch.tensor([ids],device=e.device)
    mask=torch.ones_like(x)
    pos=e.model.get_rope_index(x,attention_mask=mask)[0]
    assert torch.equal(pos,torch.arange(len(ids),device=e.device)[None,None].expand_as(pos))
    return dict(ids=x,mask=mask,text=len(ids),pos=pos,bare=e.model.get_input_embeddings()(x),template=sha(text.encode()))

@torch.inference_mode()
def main():
    data,pairs,notes=locked()
    e=Engine()
    reader=Answer(e)
    ix=torch.empty(0,dtype=torch.long,device=e.device)
    empty=torch.empty((0,e.width),dtype=torch.float16,device=e.device)
    result=[]
    checks=0
    for a,b in pairs:
        expired()
        for arm in [*ARMS,'gold','blank']:
            ts=[];meta=[]
            for i in [a,b]:
                record='No further details.' if arm=='blank' else (data[i]['describe'] if arm=='gold' else notes[i][arm]['raw'])
                for first,second in [(a,b),(b,a)]:
                    text=PROMPT.format(note=record,left=data[first]['describe'],right=data[second]['describe'])
                    t=form(e,text)
                    ts.append(t)
                    meta.append(dict(a=a,b=b,arm=arm,i=i,first=first,second=second,n=t['text'],template=t['template']))
            outs=reader.run(None,ts,empty,ix,'text',cap=4)
            for t,q,v in zip(ts,meta,outs,strict=True):
                if a==pairs[0][0]:
                    direct=e.model(input_ids=t['ids'],attention_mask=t['mask'],use_cache=False).logits[0,-1]
                    replay=e.model(inputs_embeds=t['bare'],attention_mask=t['mask'],position_ids=t['pos'],
                                   use_cache=False).logits[0,-1]
                    assert torch.equal(direct,replay)
                    q['first_match']=int(direct.argmax())==v['tokens'][0]
                    q['error']=float((direct[reader.letter[:2]].float()-direct.new_tensor(v['scores'][:2]).float()).abs().max())
                    checks+=1
                result.append(dict(**q,**v))
    save('responses.json',result)
    save('summary.json',dict(inputs=parents(),n=len(result),template=PROMPT,checks=checks,
        exact=sum(r.get('first_match',0) for r in result),max_err=max(r.get('error',0) for r in result),
        prefill=sum(r['n'] for r in result),generated=sum(len(r['tokens']) for r in result),
        cap=4,lock=e.lock,tokens=reader.ids,batch=4))
if __name__=='__main__':main()
