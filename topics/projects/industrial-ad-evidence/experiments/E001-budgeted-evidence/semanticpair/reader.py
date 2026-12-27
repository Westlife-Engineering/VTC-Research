"""Replay all question variants using a shared, unmodified Qwen image embedding."""
import torch
from engine import Engine,IMAGE_TOKEN,tensor_hash
from semanticpair.cards import COLOUR,QUALITY,CODES,LABELS,TEMP,prompt


class Reader:
    def __init__(self):
        self.e = Engine()
        self.cache = {}
        self.labels = {w:self.token(w) for w in ("A","B","Left","Right")}
        assert self.labels==dict(A=32,B=33,Left=5415,Right=5979)

    def token(self,text):
        ans = self.e.tokenizer.encode(text,add_special_tokens=False)
        assert len(ans)==1
        return ans[0]

    def process(self,image,word,code):
        e = self.e
        side = image.height
        assert image.width==2*side
        question = prompt(word,code)
        text = e.processor.apply_chat_template([dict(role="user",content=[
            dict(type="image",image=image),dict(type="text",text=question)])],
            tokenize=False,add_generation_prompt=True)
        data = e.processor(text=[text],images=[image],return_tensors="pt")
        ids = data["input_ids"].to(e.device)
        grid = data["image_grid_thw"].to(e.device)
        mask = data["attention_mask"].to(e.device)
        pixels = data["pixel_values"].to(e.device,torch.half)
        assert grid.tolist()==[[1,side//14,2*side//14]]
        n = 2*(side//28)**2
        assert pixels.shape==(n*4,1176) and mask.all()
        ix = torch.where(ids[0]==IMAGE_TOKEN)[0]
        pre = int(ix[0])
        assert ix.tolist()==list(range(pre,pre+n))
        assert int(ids[0,pre-1])==151652 and int(ids[0,pre+n])==151653
        position,_ = e.model.get_rope_index(ids,grid,attention_mask=mask)
        return dict(input_ids=ids,attention_mask=mask,image_grid_thw=grid,pixel_values=pixels,
                    position_ids=position,use_cache=False)

    def cache_text(self,image,word,code,base):
        e = self.e
        p = self.process(image,word,code)
        assert torch.equal(base["pixel_values"],p["pixel_values"])
        ids = p["input_ids"]
        emb = e.model.get_input_embeddings()(ids)
        pos = p["position_ids"]
        key = image.height,word,code
        data = dict(input_ids=ids,position_ids=pos,inputs_embeds=emb,
                    attention_mask=p["attention_mask"],use_cache=False)
        self.cache[key] = data
        if word!=COLOUR[0]:
            prev = self.cache[image.height,COLOUR[0],code]
            assert torch.equal(pos,prev["position_ids"])
            assert int((ids!=prev["input_ids"]).sum())==1 and int((ids==self.token(" "+word)).sum())==1
        if code=="BA":
            prev = self.cache[image.height,word,"AB"]
            assert torch.equal(pos,prev["position_ids"]) and int((ids!=prev["input_ids"]).sum())==2
        return p

    alphabet = LABELS

    def measure(self,logits,code):
        z = logits.float()
        assert torch.isfinite(z).all()
        a,b = (self.labels[c] for c in self.alphabet[code])
        norm = z.logsumexp(0)
        vals,ix = z.topk(3)
        return dict(first=int(ix[0]),top=ix.tolist(),top_logits=vals.tolist(),
                    logits=z[[a,b]].tolist(),logsum=float(norm),
                    logprob=(z[[a,b]]-norm).tolist(),gap=float(z[a]-z[b]))

    @torch.inference_mode()
    def observe(self,image,words=COLOUR,codes=CODES):
        e = self.e
        base = self.process(image,words[0],codes[0])
        pixels = base["pixel_values"]
        visual = e.vi(pixels,grid_thw=base["image_grid_thw"])
        observations = {}
        verified = []
        for w in words:
            for code in codes:
                key = image.height,w,code
                check = key not in self.cache
                if check:
                    native = self.cache_text(image,w,code,base)
                p = self.cache[key]
                embeds = p["inputs_embeds"].clone()
                embeds[p["input_ids"]==IMAGE_TOKEN] = visual
                ans = e.model(inputs_embeds=embeds,position_ids=p["position_ids"],
                              attention_mask=p["attention_mask"],use_cache=False).logits[0,-1]
                label = w+"."+code
                observations[label] = self.measure(ans,code)
                if check:
                    orig = e.model(**native).logits[0,-1]
                    assert torch.equal(ans,orig)
                    verified.append(dict(label=label,logits=tensor_hash(ans),positions=tensor_hash(p["position_ids"]),
                                         ids=p["input_ids"].tolist()[0]))
        return observations,verified

    def protocol(self,words=COLOUR,codes=CODES):
        return dict(labels=self.labels,temperatures=TEMP,questions={w+"."+c:prompt(w,c) for w in words for c in codes})
