"""Synthetic layout, membership, tie, pairing and residual checks."""
import torch
import torch.nn.functional as F
from common import save
from paircells.coupling import plan,Group,PATTERNS,PHASES,group_ids,selector,arrange,fold,restore,legacy
from reexpand.core import Layout


def run():
    tests=0
    for seed in (1,791,792):
        g=torch.Generator().manual_seed(seed)
        x=torch.randn(1,3137,384,generator=g).half()
        h=F.normalize(torch.randn(784,4,384,generator=g),dim=-1)
        value=torch.rand(784,generator=g)
        rank=value.argsort(stable=True,descending=True)
        cells=torch.arange(3136).view(28,2,28,2).transpose(1,2).reshape(784,4)
        patterns=torch.tensor(PATTERNS)
        phase_counts=torch.zeros(784,dtype=torch.long)
        for r in plan()+[Group(k,"base") for k in (98,196,392)]:
            a,b,c=group_ids(r,rank)
            assert (len(a),len(b),len(c))==(r.full,r.pairs,784-r.full-r.pairs)
            assert torch.equal(torch.cat((a,b,c)).sort().values,torch.arange(784))
            if r.method in PHASES:
                phase_counts[a]+=1
            order=arrange(r,rank,h,cells,patterns)
            fine,pairs,rest,choice=order
            assert torch.equal(torch.cat((fine,pairs.flatten(),rest.flatten())).sort().values,torch.arange(3136))
            assert len(fine)+len(pairs)+len(rest)==r.length
            z,old=fold(x,r,order)
            assert torch.equal(restore(z,order,old),x)
            test=torch.randn(z.shape,generator=g).half()
            y=restore(test,order,old)
            assert torch.equal(y[:,0],test[:,0])
            if r.method=="base":
                layout=Layout(legacy(r.k).design,"cpu")
                idx,outer,phase=layout.indices(value)
                target,past=layout.fold(x,idx,outer,phase)
                assert torch.equal(target,z)
                assert torch.equal(y,layout.unfold(test,past,idx,outer))
            elif r.pairs:
                m=h[b.sort().values]
                score=torch.stack([((m[:,i]*m[:,j]).sum(1)+(m[:,k]*m[:,l]).sum(1)) for i,j,k,l in PATTERNS],1)
                indices=choice.roll(len(choice)//2) if r.method=="rotate" else choice
                chosen=score.gather(1,indices[:,None]).squeeze(1)
                if r.method in ("same","rotate","tail"):
                    torch.testing.assert_close(chosen,score.amax(1),rtol=0,atol=1.e-6)
                if r.method=="opposite":
                    torch.testing.assert_close(chosen,score.amin(1),rtol=0,atol=1.e-6)
                if r.method=="repeat":
                    assert torch.equal(old[1][:,::2],old[1][:,1::2])
            tests+=1
        assert torch.equal(phase_counts[rank],torch.tensor([3]*98+[1]*294+[0]*392))
        assert not selector(torch.ones_like(h),"same").any()
    return tests


if __name__=="__main__":
    save("summary.json",dict(checks=run(),note="Synthetic data, three seeds, zero input images."))
