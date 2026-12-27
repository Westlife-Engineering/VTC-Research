"""Shape can change cuBLAS reduction order. Require bit equality first."""
import torch
import torch.nn.functional as F
from common import save
from scorecard import table


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(4401)
    stats=[]
    for n in (1078,1960):
        keys=F.normalize(torch.randn(8*n,384,device="cuda").half().float(),dim=1)
        q=F.normalize(torch.randn(n,384,device="cuda").half().float(),dim=1)
        full=(q@keys.T)
        for width in (18,32,48,64,80,96,112,128,144,160,192,224,256,288,320,384,448,512,576,640,768,896,1024,n):
            ix=torch.randperm(n,device="cuda")[:width]
            sub=q.index_select(0,ix)@keys.T
            gold=full.index_select(0,ix)
            err=abs(sub-gold)
            stats.append(dict(n=n,width=width,different=int(torch.count_nonzero(err)),
                       worst=float(err.max()),peak_changes=int((sub.amax(1)!=gold.amax(1)).sum())))
    table("shape.csv",stats)
    save("summary.json",dict(seed=4401,dtype="fp32",n=len(stats),purpose="shape regression, simulated data only"))


if __name__=="__main__":
    main()
