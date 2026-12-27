"""F01L. One fixed ontology with nine cyclic letter keys. No defect labels enter inference."""
import json
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from common import OUT, expired, parent_file, product_rows, read_jsonl, save, sha
from contrast.score import P
from engine import Engine
from evidence.verify import load_map
from roles.data import load_rgb
from scorecard import parents,read
from semanticpair.cards import crop
from semanticpair.choice import candidates

CODES=("AK","BX","CH","HS","PS","QS","YW","ZW","OK")
WORDS=("pit","deformation","abrasion","scratch","damage","missing parts","foreign objects","contamination","no defect")
KEY="ABCDEFGHI"


def question(i):
    options="\n".join(KEY[(i+j)%9]+". "+word for j,word in enumerate(WORDS))
    return ("Which option best describes the visible defect in this surface patch?\n"+options+
            "\nAnswer with one letter only.")


class Single:
    def __init__(self):
        self.engine=e=Engine()
        self.letters=[e.tokenizer.encode(a,add_special_tokens=False) for a in KEY]
        assert all(len(x)==1 for x in self.letters)
        self.ids=[x[0] for x in self.letters]
        self.order=np.array([[(i+j)%9 for j in range(9)] for i in range(9)])
        self.live=None
        self.count=0
        self.check=[]
        self.j=torch.tensor(self.ids,device=e.device)
        self.feat=lambda x:F.normalize(x.float(),dim=-1)

    def init(self,image):
        e=self.engine
        initial=[e.inputs(image,224,prompt=question(i)) for i in range(9)]
        for b in initial:
            assert torch.equal(b["pixels"],initial[0]["pixels"]) and b["n"]==64
            q=e.tokenizer.encode(b["prompt_text"],add_special_tokens=False)
            for u,y in zip(KEY,self.ids):
                assert e.tokenizer.encode(b["prompt_text"]+u,add_special_tokens=False)==q+[y]
        ids=torch.cat([p["ids"] for p in initial],0)
        mask=torch.cat([p["mask"] for p in initial],0)
        pos=torch.cat([e.model.get_rope_index(p["ids"],p["grid"],attention_mask=p["mask"])[0]
                       for p in initial],1)
        assert torch.equal(pos,pos[:,:1].expand_as(pos))
        ch=ids[:,(ids!=ids[:1]).any(0)]
        np.testing.assert_array_equal(ch.cpu().numpy(),np.array(self.ids)[self.order])
        self.live=e.model.get_input_embeddings()(ids)
        self.pos=pos
        self.prefix=initial[0]["prefix"]
        self.ids0=ids[:1]
        self.meta=dict(keys=self.ids,prompts=[question(i) for i in range(9)],codes=CODES,
                       changing=torch.where((ids!=ids[:1]).any(0))[0].tolist(),
                       order=self.order.tolist(),n=64,tokens=ids.shape[1])

    def run(self,patch):
        image=patch.resize((224,224),Image.Resampling.BICUBIC)
        if self.live is None:
            self.init(image)
        e=self.engine
        p=e.prepare(image,224,taps=(20,),prompt=question(0))
        assert torch.equal(p["ids"],self.ids0)
        self.live[:,self.prefix:self.prefix+64]=p["visual"]
        # All nine sequences have the same valid length. Only the last row uses the vocabulary.
        y=e.lm(inputs_embeds=self.live,position_ids=self.pos,attention_mask=None,use_cache=False).last_hidden_state
        logits=e.model.lm_head(y[:,-1,:]).float()
        z=logits[:,self.j]
        assert torch.isfinite(logits).all()
        if self.count<2:
            data=e.assemble(p,p["visual"],torch.arange(64,device=e.device))
            assert torch.equal(data["inputs_embeds"],self.live[:1])
            full=e.model(**data).logits[0,-1].float()
            via=e.model(input_ids=p["ids"],attention_mask=p["mask"],pixel_values=p["pixels"],
                        image_grid_thw=p["grid"],use_cache=False).logits[0,-1].float()
            assert torch.equal(via,full)
            self.check.append(dict(native=True,vocab_diff=float((full-logits[0]).abs().max()),
                      key_diff=float((full[self.j]-z[0]).abs().max()),single=full[self.j].tolist()))
        self.count+=1
        return dict(z=z.tolist(),mode=logits.argmax(-1).tolist(),mass=logits.softmax(-1)[:,self.j].sum(-1).tolist(),
                    sha=sha(image.tobytes())),self.feat(p["blocks"][20])


@torch.inference_mode()
def main():
    shard=int(sys.argv[1])
    products=P[shard::2]
    c12=parents()[0]
    prior=read(c12)
    data={q["id"]:q for q in read_jsonl(parent_file(c12,"predictions.jsonl"))}
    assert len(data)==506
    reader=Single()
    start=time.monotonic()
    total=0; warm=0; hits=0
    with (OUT/"observations.jsonl").open("x") as out,(OUT/"templates.jsonl").open("x") as bank:
        for product in products:
            src=prior["sources"][P.index(product)]
            assert src in parents()
            name,side,rows,h,g,channels,maps=load_map(src)
            assert name==product and side==392 and g["nfit"]==16
            templates=product_rows(product,"extra",roles=("extra",))["extra"]
            ref=[load_rgb(x).resize((392,392),Image.Resampling.BICUBIC) for x in templates]
            cache={}
            for idx,r in enumerate(rows+h):
                expired()
                assert r["role"] in ("trainfit","dev","hidden")
                heat=maps[idx,channels.index("16.raw.eight")]
                windows=candidates(heat).tolist()
                if r["role"]=="dev":
                    assert data[r["id"]]["win"]==windows
                rgb=load_rgb(r)
                obs=[]
                for w in windows:
                    mainpatch=crop(rgb,w)
                    y,x=divmod(w[0],14)
                    box=(28*x,28*y,28*(x+2),28*(y+2))
                    patches=[im.crop(box) for im in ref]
                    td=np.stack([np.asarray(t,np.int32) for t in patches])-np.asarray(mainpatch,np.int32)
                    d=(td*td).sum((1,2,3))
                    select=int(d.argmin())
                    key=f"{product}.{w[0]}.{select}"
                    if key not in cache:
                        refout,vec=reader.run(patches[select])
                        print(json.dumps(dict(key=key,**refout),allow_nan=False),file=bank)
                        cache[key]=vec
                        warm+=1
                    pred,query=reader.run(mainpatch)
                    z=(1-query.flatten(0,1)@cache[key].flatten(0,1).T).min(-1).values
                    obs.append(dict(ref=key,rgb=d.tolist(),local=z.tolist(),**pred))
                print(json.dumps(dict(id=r["id"],product=product,win=windows,obs=obs),allow_nan=False),file=out)
                total+=1
                if total%25==0:
                    print(product,total,warm,reader.count,round(time.monotonic()-start,2),flush=True)
    assert reader.count==warm+2*total
    save("summary.json",dict(inputs=parents(),products=products,shard=shard,n=total,templates=warm,
          calls=reader.count,questions=reader.meta,checks=reader.check,seconds=time.monotonic()-start,
          peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()
