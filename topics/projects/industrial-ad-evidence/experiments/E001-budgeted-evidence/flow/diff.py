"""DINO22c. Trace local batch-shape sensitivity on identical inputs from single paths."""
import torch
from torch.nn import functional as F

from common import save
from evidence.verify import groups
from fastpixels import prepare, device_rgb, resize
from roles.data import load_rgb
from scorecard import parents, read, table
from smalltower.encoder import Small


def compare(tower,side,rgbs,rows):
    net = tower.network
    px = torch.cat([tower.normalize(resize(q,side)) for q in rgbs])
    def both(op,*xx):
        return torch.cat([op(*seq) for seq in zip(*(x.chunk(2) for x in xx),strict=True)])
    def measure(k,name,op,*xx):
        one = both(op,*xx)
        two = op(*xx)
        rows.append(dict(side=side,k=k,operation=name,different=int((one!=two).sum()),
                         n=one.numel(),maximum=float((one-two).abs().max())))
        return one
    x = measure(0,"embedding",net.embeddings,px)
    measure(0,"patch",net.embeddings.patch_embeddings,px)
    for k,layer in enumerate(net.encoder.layer,1):
        ref = both(lambda x:layer(x)[0],x)
        h = measure(k,"norm1",layer.norm1,x)
        att = layer.attention.attention
        q,k0,v = [measure(k,key,getattr(att,key),h) for key in ("query","key","value")]
        def sdpa(*seq):
            args = [att.transpose_for_scores(t).contiguous() for t in seq]
            z = F.scaled_dot_product_attention(*args,is_causal=att.is_causal,scale=att.scaling)
            return z.transpose(1,2).contiguous().view(seq[0].shape)
        a = measure(k,"sdpa",sdpa,q,k0,v)
        b = measure(k,"proj",layer.attention.output.dense,a)
        h = x+layer.layer_scale1(b)
        z = measure(k,"norm2",layer.norm2,h)
        z = measure(k,"fc1",layer.mlp.fc1,z)
        z = measure(k,"gelu",layer.mlp.activation,z)
        z = measure(k,"fc2",layer.mlp.fc2,z)
        x = h+layer.layer_scale2(z)
        assert torch.equal(x,ref)
    measure(13,"norm",net.layernorm,x)


@torch.inference_mode()
def main():
    source = parents()[0]
    img = groups("bottle_cap")[0][16:18]
    assert [r["id"] for r in img]==read(source,"bottle_cap.json")["ids"][:2]
    model = Small(read(source)["asset"])
    prepare((280,784))
    rgbs = [device_rgb(load_rgb(r)) for r in img]
    rows = []
    for side in (280,784):
        compare(model,side,rgbs,rows)
    table("ops.csv",rows)
    save("summary.json",dict(source=source,product="bottle_cap",indices=[0,1],
         changed={s:sorted({r["operation"] for r in rows if r["side"]==s and r["different"]}) for s in (280,784)}))


if __name__=="__main__":
    main()
