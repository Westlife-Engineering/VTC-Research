"""MA03. Independent presence question per type, with a fixed B20 window."""
import torch
from F01.read import WORDS
from engine import Engine
from localwords.pair import Reader,main

class YesNo(Reader):
    def __init__(self):
        self.e=e=Engine()
        self.prompts=['Does this surface patch show the following defect?\n'+w+'\nAnswer Yes or No only.' for w in WORDS[:8]]
        self.config=None
        self.native=None
        self.keys=[e.tokenizer.encode(k,add_special_tokens=False) for k in ('Yes','No')]
        assert self.keys==[[9454],[2753]]
        self.cols=torch.tensor([9454,2753],device=e.device)
        self.lengths=[]

    def setup(self,image):
        e=self.e
        self.config=[]
        for prompt in self.prompts:
            p=e.inputs(image,224,prompt=prompt)
            ids=e.tokenizer.encode(p['prompt_text'],add_special_tokens=False)
            for j,c in enumerate(('Yes','No')):
                assert e.tokenizer.encode(p['prompt_text']+c,add_special_tokens=False)==ids+self.keys[j]
            t=e.model.get_input_embeddings()(p['ids'])
            pos=e.model.get_rope_index(p['ids'],p['grid'],attention_mask=p['mask'])[0]
            pre=p['prefix']
            assert p['n']==64
            self.config.append(dict(p,pos=pos,before=t[:,:pre],after=t[:,pre+64:]))

    def batch(self,images,masks):
        e=self.e
        assert len(masks)==1
        xy=torch.as_tensor(masks[0],device=e.device)
        data=[e.assemble(c,x[xy],xy) for x in images for c in self.config]
        sizes=[v['inputs_embeds'].shape[1] for v in data]
        maxlen=max(sizes)
        if len(self.lengths)<2: self.lengths.append(maxlen)
        # Right padding is strictly in the causal future. Read the last real token of every row.
        b=torch.cat([torch.nn.functional.pad(v['inputs_embeds'],(0,0,0,maxlen-n)) for v,n in zip(data,sizes)])
        pos=torch.cat([torch.nn.functional.pad(v['position_ids'],(0,maxlen-n)) for v,n in zip(data,sizes)],1)
        out=e.lm(inputs_embeds=b,position_ids=pos,attention_mask=None,use_cache=False).last_hidden_state
        end=out[torch.arange(len(data),device=e.device),torch.tensor(sizes,device=e.device)-1]
        if not hasattr(self,'verified'):
            self.verified=[]
        if len(self.verified)<2:
            alt=b.clone()
            for j,n in enumerate(sizes):
                alt[j,n:]=b[j,0]
            test=e.lm(inputs_embeds=alt,position_ids=pos,attention_mask=None,use_cache=False).last_hidden_state
            assert torch.equal(end,test[torch.arange(len(data),device=e.device),torch.tensor(sizes,device=e.device)-1])
            self.verified.append(sizes[:8])
        logits=e.model.lm_head(end).float()
        assert torch.isfinite(logits).all()
        return torch.cat([logits[:,self.cols],logits.argmax(-1,keepdim=True).float()],1).cpu().numpy().reshape(1,2,8,3)

if __name__=='__main__':
    main(YesNo,True)
