"""PJ03. Independent window and parser audit against the free-generation raw outputs."""
from collections import Counter
from transformers import AutoTokenizer
import torch

from amend.panel import SETS
from common import parent_file,read_jsonl,save
from contrast.assets import directory
from reporttime.read import mask_for
from reporttime.replay import find
from scorecard import parents

def main():
    source=parents()[0]
    tok=AutoTokenizer.from_pretrained(directory("7B"),local_files_only=True)
    counts=Counter()
    for r in read_jsonl(parent_file(source,"outputs.jsonl")):
        for arm in ("full","mean"):
            a=r["arms"][arm]
            z=a["answers"]["last_all"]
            note=find(tok,SETS[r["category"]][0],z)
            if not note:
                counts[arm+"-missing"]+=1
                continue
            n=note["n"]
            assert tok.decode(z["tokens"][:n])==note["prefix"]
            assert tok.decode(z["tokens"][n])==" "+note["pair"][note["words"].index(note["actual"])]
            assert note["prefix"].splitlines()[-1].startswith("Position:")
            counts[arm]+=1
            k=a["k"]
            s=a["start"]
            pad=torch.ones(5,s+n,dtype=torch.long)
            windows=torch.tensor([(0,n),(0,0),(0,1),(n-2,n-1),(n-1,n)])
            m=mask_for(pad,1,k,s,windows,n)[:,0,:,1:1+k]
            assert (m==0).sum((1,2)).tolist()==[n*k,0,k,k,k]
            assert (m[2,0]==0).all() and (m[3,-2]==0).all() and (m[4,-1]==0).all()
            assert (m[3,-1]<0).all()
    assert sum(counts.values())==48
    save("summary.json",dict(source=source,counts=counts))

if __name__=="__main__":
    main()
