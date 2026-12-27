"""PJ00. Check exact timing, tokenization, and direction scorer on artificial cases."""
import torch
from transformers import AutoTokenizer

from amend.panel import SETS
from common import save
from contrast.assets import directory
from reporttime.design import A,B,STEM,bounds,prompt
from reporttime.read import mask_for
from reporttime.score import grade,location

def main():
    tok=AutoTokenizer.from_pretrained(directory("7B"),local_files_only=True)
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    for c in SETS:
        assert len(enc(prompt(c)))==len(enc(prompt(c,True)))
    assert len(enc(A))==21 and len(enc(B))==54 and len(enc(STEM))==7
    assert tok.decode(enc(B)[26:28])=="Review:"
    assert tok.decode(enc(B)[27:34])==": The inspector should examine this item"
    pad=torch.ones(5,77,dtype=torch.long)
    pad[:,75]=0
    modes=("early","review","late","off","all")
    ranges=torch.tensor([bounds(m,61) for m in modes])
    m=mask_for(pad,2,5,15,ranges,77)
    assert torch.equal(m[:,:,-1:],mask_for(pad,2,5,15,ranges,1))
    assert (m[:,:,:15,:]==0).eq(torch.arange(77)[None,:]<=torch.arange(15)[:,None]).all()
    assert (m[:,0,15:76,2:7]==0).sum((1,2)).tolist()==[35,35,35,0,305]
    assert (m[:,0,75,2]==0).tolist()==[False,False,True,False,True]
    assert (m[:,:,:,75]<0).all() and (m[:,:,76,73]==0).all()
    assert not (m[:,0,76,2]==0)[:-1].any()
    a=dict(raw="Appearance: A flaw.\nReview: Inspect lower rim.\nPosition: Left of center.",tokens=[2,3],stop="eos")
    assert location(a["raw"])[0]=="Left of center."
    t=dict(category="bottle",where=0)
    assert grade(a,t,"last_all",True)["hit"] and grade(a,t,"last_all",True)["correct_format"]
    for extra in (" or right", "\nPosition: left"):
        assert not grade(dict(a,raw=a["raw"]+extra),t,"last_all",True)["hit"]
    assert not grade(dict(a,stop="cap"),t,"last_all",True)["hit"]
    save("summary.json",dict(mask=True,tokenization=True,parser=True))
if __name__=="__main__":
    main()
