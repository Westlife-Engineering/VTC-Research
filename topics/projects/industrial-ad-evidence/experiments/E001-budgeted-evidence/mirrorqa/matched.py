"""Use the exact nonempty-token validation from the MH02 read snapshot.

Copied method from multitask/vqa.py at MH02-read. The new text-only k=0
validation is inapplicable here. All scoring and generation remain shared.
"""
import torch
from engine import tensor_hash
from multitask.vqa import Answer

class Matched(Answer):
    def check(self,p,ts,v,ix,name,x,pos,mask,z,idx):
        e = self.e
        for i in idx:
            u = v if v.ndim==2 else v[i]
            ids = ix if ix.ndim==1 else ix[i]
            t = ts[i]
            select = torch.cat([torch.arange(t["prefix"],device=e.device),t["prefix"]+ids,
                                torch.arange(t["prefix"]+t["n"],t["ids"].shape[1],device=e.device)])
            n = len(select)
            assert n==len(ids)+t["text"] and mask[i,:n].all() and not mask[i,n:].any()
            assert torch.equal(pos[:,i,:n],t["pos"][:,0,select])
            assert torch.equal(x[i,t["prefix"]:t["prefix"]+len(ids)],u)
            data = e.assemble(t,u,ids)
            fresh = e.model(**data).logits[0,-1].float()
            if name=="full":
                direct = e.model(input_ids=t["ids"],attention_mask=t["mask"],pixel_values=p["pixels"],
                                 image_grid_thw=p["grid"],use_cache=False).logits[0,-1].float()
                assert torch.equal(fresh,direct)
            err = (fresh.to(self.head)-z[i]).abs()
            self.checks.append(dict(name=name,index=i,native=name=="full",b1=tensor_hash(fresh),
                                    pair=float(err[self.letter].max()),diff=float(err.max()),
                                    top_match=bool(fresh.argmax().item()==z[i].argmax().item()),
                                    pos=tensor_hash(pos[:,i,:n]),template=t["template"],length=n))
