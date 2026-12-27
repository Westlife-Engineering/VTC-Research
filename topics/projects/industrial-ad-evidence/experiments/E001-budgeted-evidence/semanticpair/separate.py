"""Bind each candidate label immediately before its own native Qwen image."""
import torch
from engine import IMAGE_TOKEN
from semanticpair.cards import COLOUR,QUALITY,CODES,LABELS,TEMP
from semanticpair.reader import Reader


def separate_prompt(word,code):
    labels = LABELS[code] if code=="LR" else tuple(code)
    return dict(first=labels[0]+" patch:\n",second="\n"+labels[1]+" patch:\n",
        question="\nWhich surface patch looks more "+word+"? Respond with "+" or ".join(LABELS[code])+" only.")


class Separate(Reader):
    question = staticmethod(separate_prompt)

    def process(self,image,word,code):
        e = self.e
        s = image.height
        assert image.width==2*s
        left = image.crop((0,0,s,s))
        right = image.crop((s,0,2*s,s))
        q = self.question(word,code)
        text = e.processor.apply_chat_template([dict(role="user",content=[
            dict(type="text",text=q["first"]),dict(type="image",image=left),
            dict(type="text",text=q["second"]),dict(type="image",image=right),
            dict(type="text",text=q["question"])])],tokenize=False,add_generation_prompt=True)
        data = e.processor(text=[text],images=[left,right],return_tensors="pt")
        ids = data["input_ids"].to(e.device)
        grid = data["image_grid_thw"].to(e.device)
        mask = data["attention_mask"].to(e.device)
        pixels = data["pixel_values"].to(e.device,torch.half)
        assert grid.tolist()==[[1,s//14,s//14]]*2
        n = (s//28)**2
        assert pixels.shape==(n*8,1176) and mask.all()
        ix = torch.where(ids[0]==IMAGE_TOKEN)[0]
        assert ix.numel()==n*2
        for i in (0,n):
            pre = int(ix[i])
            assert ix[i:i+n].tolist()==list(range(pre,pre+n))
            assert int(ids[0,pre-1])==151652 and int(ids[0,pre+n])==151653
        position,_ = e.model.get_rope_index(ids,grid,attention_mask=mask)
        return dict(input_ids=ids,attention_mask=mask,image_grid_thw=grid,pixel_values=pixels,
                    position_ids=position,use_cache=False)

    def protocol(self,words=COLOUR,codes=CODES):
        return dict(layout="twophoto",labels=self.labels,temperatures=TEMP,
            questions={w+"."+c:separate_prompt(w,c) for w in words for c in codes})
