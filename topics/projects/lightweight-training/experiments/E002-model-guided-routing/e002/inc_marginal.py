"""C8. Do U rows need distinct source distributions over the normal image?"""
import argparse
from pathlib import Path

import torch

from . import inc_decode_path as base,inc_marginal_op as op
from .config import digest,EXP
from .inc_fuse import require

DONORS = "abcd"
FILES = sorted(set(base.FILES+["e002/inc_marginal.py","e002/inc_marginal_op.py","e002/lm.py"]))


class Study:
    name = "marginal"
    stage = "marginal01"
    tests = len(DONORS)*len(op.ARMS)

    @staticmethod
    def choices(sample):
        return {i:{k:d[k] for k in DONORS} for i,d in base.choices(sample).items()}

    @staticmethod
    def header(source,pairs,s,model,files=None):
        return dict(schema="C8-v1",parent=base.header(source,pairs,s,model,files),model=model,anchor=s,
                    arms=list(op.ARMS),donors=DONORS,c2=digest(source.parent/"summary/decode-path/audit.json"),
                    layers=28,measures=list(op.MEASURES),tf32=False,
                    files={k:digest(EXP/k) if files is None else files[k] for k in FILES})

    @staticmethod
    def one_grid(host,model,q,anchor,same,choice,refs,pixels,cells,ids,pos,region,a,first,fp,ledger,store):
        rows = torch.arange(576,device=host.device)
        links = {}
        for k in DONORS:
            ref,hashes = refs[k]
            inp = ref,rows,pixels,cells,{}
            s = base.SUP[k]
            info = dict(support=s,support_view_id=choice[k],ref_pixels=hashes[0],row_hashes=base.inc_native.identity(inp))
            pack,sel = base.packed_input(host,q,ids,pos,inp,info)
            require(torch.equal(pack.embeds[0].index_select(0,pack.query_rows),pixels) and
                    torch.equal(pack.embeds[0].index_select(0,pack.ref_rows),ref),"packed values")
            links[k] = dict(selection=sel,interventions={})
            for arm in op.ARMS:
                src = "new" if arm!="a" else "replay" if first else "reuse"
                ledger.add(**{src:1})
                if src=="reuse":
                    continue
                with op.mixed(host.lm,pack,arm,first) as report:
                    row = base.answer_record(host.lm,pack,q,sel,a,s)
                    require(row["answer"]["decode_ok"],"generation positions")
                links[k]["interventions"][arm] = report
                row.update(test="inc-marginal",model=model,arm=arm,region=region,donor=k,origin=src,fingerprint=fp)
                store.put((region,a,k,arm,q["question_id"]),row)
                ledger.add(generations=1,tokens=row["answer"]["steps"])
        return links


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    p.add_argument("--model",choices=base.MODELS,required=True)
    base.run(**vars(p.parse_args()),study=Study())
