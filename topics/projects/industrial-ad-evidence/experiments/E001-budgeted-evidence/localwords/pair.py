"""MA03. Direct two-word comparison. Freeze the B20 side and MA01 content selections."""
import sys,time
import numpy as np
import torch
from PIL import Image
from common import OUT,expired,parent_file,read_jsonl,save,sha
from contrast.score import P
from engine import Engine
from roles.data import load_rgb
from scorecard import parents,read
from semanticpair.cards import crop
from shiftphase.design import sources
from F01.lock import load

# Rows indexed (word order, letter assigned to pit), each factor zero or one.
def prompts():
    for first in (0,1):
        for a in (0,1):
            lines=['AB'[i^a]+'. '+('pit','scratch')[i] for i in (first,1-first)]
            yield 'Which option best describes the visible defect in this surface patch?\n'+'\n'.join(lines)+'\nAnswer with one letter only.'

class Reader:
    def __init__(self):
        self.e=e=Engine()
        self.prompts=list(prompts())
        self.config=None
        self.native=None
        self.keys=[e.tokenizer.encode(k,add_special_tokens=False) for k in ('A','B')]
        assert self.keys==[[32],[33]]
        self.cols=torch.tensor([32,33],device=e.device)
        self.lengths=[]

    def setup(self,image):
        e=self.e
        self.config=[]
        for prompt in self.prompts:
            p=e.inputs(image,224,prompt=prompt)
            ids=e.tokenizer.encode(p['prompt_text'],add_special_tokens=False)
            for j,c in enumerate(('A','B')):
                assert e.tokenizer.encode(p['prompt_text']+c,add_special_tokens=False)==ids+[32+j]
            t=e.model.get_input_embeddings()(p['ids'])
            pos=e.model.get_rope_index(p['ids'],p['grid'],attention_mask=p['mask'])[0]
            pre=p['prefix']
            assert p['n']==64
            self.config.append(dict(p,pos=pos,before=t[:,:pre],after=t[:,pre+64:]))
        assert all(torch.equal(v['pos'],self.config[0]['pos']) for v in self.config)

    def encode(self,patch,expected):
        image=patch.resize((224,224),Image.Resampling.BICUBIC)
        assert sha(image.tobytes())==expected['sha']
        if self.config is None:
            self.setup(image)
        e=self.e
        p=e.prepare(image,224,prompt=self.prompts[0])
        assert torch.equal(p['ids'],self.config[0]['ids'])
        if self.native is None:
            native=e.model(input_ids=p['ids'],attention_mask=p['mask'],pixel_values=p['pixels'],
                          image_grid_thw=p['grid'],use_cache=False).logits[0,-1]
            replay=e.model(**e.assemble(p,p['visual'],torch.arange(64,device=e.device))).logits[0,-1]
            assert torch.equal(native,replay)
            self.native=native[self.cols].float().tolist()
        return p['visual']

    def batch(self,images,masks):
        e=self.e
        data=[]
        for ix in masks:
            xy=torch.as_tensor(ix,device=e.device)
            for x in images:
                for context in self.config:
                    data.append(e.assemble(context,x[xy],xy))
        b=torch.cat([v['inputs_embeds'] for v in data])
        pos=torch.cat([v['position_ids'] for v in data],dim=1)
        if len(self.lengths)<2:
            self.lengths.append(int(b.shape[1]))
        out=e.lm(inputs_embeds=b,position_ids=pos,attention_mask=None,use_cache=False).last_hidden_state
        logits=e.model.lm_head(out[:,-1]).float()
        assert torch.isfinite(logits).all()
        return torch.cat([logits[:,self.cols],logits.argmax(-1,keepdim=True).float()],1).cpu().numpy().reshape(len(masks),2,4,3)

@torch.inference_mode()
def main(reader_type=Reader,yn=False):
    shard=int(sys.argv[1])
    chain=parents()
    f=chain[shard]
    raw={v['id']:v for v in read_jsonl(parent_file(f,'observations.jsonl'))}
    bank={v['key']:v for v in read_jsonl(parent_file(f,'templates.jsonl'))}
    panel=sources(chain[2])
    side=read(chain[3])['methods'].index('b20')
    a=reader_type()
    start=time.monotonic()
    total=0; warm=0
    for product in P[shard::2]:
        rows,refs=panel[product]
        rows=rows[16:]
        ref=[load_rgb(r).resize((392,392),Image.Resampling.BICUBIC) for r in refs]
        old=load(chain[3],product+'.npz')
        first=load(chain[4+shard],product+'.npz')
        ids=[r['id'] for r in rows]
        np.testing.assert_array_equal(ids,first['ids'])
        np.testing.assert_array_equal(ids,old['ids'][16:16+len(ids)])
        choice=old['choice'][16:16+len(ids),side]
        out=[]; cache={}
        for i,r in enumerate(rows):
            expired()
            k=choice[i]
            item=raw[r['id']]
            w=item['win'][k]
            o=item['obs'][k]
            np.testing.assert_array_equal(w,first['win'][i,k])
            q=a.encode(crop(load_rgb(r),w),o)
            key=o['ref']
            if key not in cache:
                j=int(np.argmin(o['rgb']))
                assert key==f'{product}.{w[0]}.{j}'
                y,x=divmod(w[0],14)
                n=ref[j].crop((28*x,28*y,28*(x+2),28*(y+2)))
                cache[key]=a.encode(n,bank[key])
                warm+=1
            pair=(q,cache[key])
            high=a.batch(pair,[np.arange(64)])
            low=a.batch(pair,first['sel'][i,k,:1 if yn else 3])
            if not total:
                assert a.lengths[0]-a.lengths[1]==48
                delta=float(abs(high[0,0,0,:2]-a.native).max())
            out.append(np.concatenate([high,low],0))
            total+=1
            if total%25==1: print(product,total,warm,round(time.monotonic()-start,2),flush=True)
        np.savez(OUT/(product+'.npz'),ids=ids,choice=choice,answer=np.stack(out))
    save('summary.json',dict(inputs=chain,shard=shard,products=P[shard::2],n=total,templates=warm,
         questions=a.prompts,arms=['full','hot'] if yn else ['full','hot','spread','other'],
         outputs=['Yes','No','argmax'] if yn else ['A','B','argmax'],keys=a.keys,
         lengths=a.lengths,verified=getattr(a,'verified',[]),native=a.native,batch_diff=delta,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()))

if __name__=='__main__':
    main()
