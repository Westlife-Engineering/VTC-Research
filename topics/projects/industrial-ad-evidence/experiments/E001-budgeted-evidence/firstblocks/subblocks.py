"""I08. Separate pre-normed attention and feed-forward exchanges in the local blocks."""
from itertools import product
import torch
from common import save,expired
from kernels import packed
from evidence.verify import groups
from firstblocks.run import Engine,SIDE,DEPTHS,evaluate
from firstblocks.score import load
from firstblocks.fill import ORIGINAL
from scorecard import parents,read
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision


def step(left,right,x,rotary,schedule):
    # As in kernels.packed._step, with the two residual sources selectable.
    mod=left.attn
    q,k,v=mod.qkv(left.norm1(x)).reshape(len(x),3,mod.num_heads,-1).unbind(1)
    q,k=apply_rotary_pos_emb_vision(q,k,*rotary)
    y=x+mod.proj(packed.attention(q,k,v,schedule).reshape(len(x),-1))
    return y+right.mlp(right.norm2(y))


class Split(Engine):
    arms=tuple(map("".join,product("37",repeat=3)))

    def forward(self):
        output=[]
        for anchor,a,m in self.arms:
            base=self.towers[anchor]
            st=base.state()
            schedule=packed.dense_masks(SIDE,st.x.device)[0]
            for j in range(7):
                att=self.towers[a].e.vi.blocks[j]
                ff=self.towers[m].e.vi.blocks[j]
                st.x=step(att,ff,st.x,st.rotary,schedule)
                st.layer+=1
            for d in DEPTHS:
                output.append(base.advance(st,d).raster())
        return torch.stack(output)


@torch.inference_mode()
def main():
    i07,i06=parents()
    cfg=read(i06)
    products=cfg["products"]
    engine=Split(cfg["source"])
    details={}
    for p in products:
        expired()
        assert read(i07)["index"][p]==i06
        rows,h,g,ref=groups(p)
        base=load(cfg["first"],p)
        more=load(i06,p)
        assert (rows,h)==base[:2]==more[:2]
        target={}
        for d in DEPTHS:
            for anchor,local in product("37",repeat=2):
                k=anchor+local+anchor*2
                z=base[3][d][ORIGINAL[k]] if k in ORIGINAL else more[3][d][k]
                target[anchor+local*2,d]=z
        assert len(target)==12
        details[p]=evaluate(engine,p,target,rows,h,ref)
    save("summary.json",dict(i07=i07,i06=i06,source=cfg["source"],arms=engine.arms,side=SIDE,depths=DEPTHS,
                             products=products,details=details,n=sum(v["n"] for v in details.values()),
                             key="xyz = x for E G R, y for norm1+attention, z for norm2+MLP in L",
                             max_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
