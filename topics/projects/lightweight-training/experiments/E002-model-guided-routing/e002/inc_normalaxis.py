"""C3. At fixed language support, steer an actual U change along healthy controls.

All three donor forward pairs reuse the same region and the current reference
as prefix. No states from a second query or a second model enter these probes.
"""
import argparse
from pathlib import Path

import torch

from . import inc_recipient as base, inc_normal_axis_op as op, inc_camera_inputs as views
from .cohort import Sample,SIDES
from .config import digest,EXP
from .images import load
from .inc_fuse import require
from .inc_resume import history
from .runlog import tensor_digest

FILES = sorted(set(base.FILES+["e002/"+k+".py" for k in (
    "inc_normalaxis","inc_normal_axis_op","inc_camera_inputs","inc_source_swap","inc_cross")]))
# C6 imports FILES to reconstruct its archived header. Only C3 uses this extra dependency.
C3_FILES = FILES + ["e002/inc_resume.py"]
ASSIGN = {"R1":dict(a="a",o="c",w="b"),"R2":dict(a="c",o="a",w="d")}


def inventory(entries):
    refs = {}
    for (m,s,v),entry in entries.items():
        key = m,entry["ref"]
        fp = entry["ref_pixels"],entry["ref_z_sha"]
        require(refs.setdefault(key,fp)==fp,"normal identity")
    require(len(refs)==360,"normal coverage")
    return refs


def sites(i,s,choices):
    donors = {k:choices[i][tag] for k,tag in ASSIGN[s].items()}
    require(len(set(donors.values()))==3,"normal collision")
    return donors


def reads(ad,trial,multiplier):
    return {k:n*multiplier for k,n in base.vision.counts(ad,[trial["placebo"]]).items()}


def endpoints(host,pixels,image,ad,trial):
    ref,(states,),trace = base.vision.encode(host,pixels,image,ad,trial["truth"],[trial["placebo"]])
    ids = torch.tensor(trial["readable"],device=image[0].device)
    by = {g:tuple(states[k].index_select(0,ids) for k in (g,"r"+g)) for g in base.REGIONS}
    return ref,by,trace["trials"][0]


class NormalAxis:
    name = "normalaxis"
    arms = ("x","r",*op.ARMS)
    fields = ("cos",)

    def __init__(self,root):
        self.sample = Sample(root/"dataset")
        self.choices = views.allocation(self.sample)
        self.refs = inventory(base.b8.index(history(root))[0])
        self.proof = {}
        self.cached = self.previous = None
        self.digest_index = {}

    def header(self,source,pairs,s,model,files=None):
        return dict(schema="C3-v1",manifest=base.X_MANIFEST,model=model,support=s,source=str(source),
                    pairs=digest(pairs),arms=list(self.arms),regions=list(base.REGIONS),assign=ASSIGN[s],
                    parent=base.header(history(source.parent)/"dataset",pairs,s,model,files),
                    files={k:digest(EXP/k) if files is None else files[k] for k in C3_FILES})

    def reference(self,host,pixels,ad,trial,entry):
        i,s,m = trial["pair_id"],entry["support"],entry["model"]
        sources,cert = {},{}
        for k,rid in sites(i,s,self.choices).items():
            obj = self.sample.support_rows[rid]
            path = self.sample.support_image(rid)
            require(digest(path)==obj["image_sha256"],"normal content")
            image = pixels if k=="a" else load(path,host.device)
            _,by,trace = endpoints(host,pixels,image,ad,trial)
            px,z = tensor_digest(image[0]),trace["hashes"]["a"]["z"]
            require((px,z)==self.refs[m,rid],"same normal in query position")
            require(trace["ref_z"]==(entry["ref_z_sha"] if ad else None),"frozen reference in donor pair")
            sources[k] = by
            cert[k] = dict(ref=rid,image=obj["image_sha256"],pixels=px,visual=trace,
                           rows={g:dict(x=tensor_digest(x),y=tensor_digest(y)) for g,(x,y) in by.items()})
        return sources,cert

    def tower(self,host,pixels,query,ad,trial,entry):
        key = trial["pair_id"],entry["support"],entry["model"]
        first = self.sample.items[entry["view_id"]]["role"]==SIDES[0]
        if first:
            require(self.cached is None,"donor lifetime")
            self.cached = key,self.reference(host,pixels,ad,trial,entry)
        require(self.cached[0]==key,"different donors")
        donors,cert = self.cached[1]
        if not first:
            self.cached = None
        ref,states,trace = endpoints(host,pixels,query,ad,trial)
        require(trace["hashes"]["a"]["z"]==entry["query_sha"],"stock replay")
        inputs = {}
        for g,(x,y) in states.items():
            extra,proof = op.build(x,y,trial["readable"],{k:d[g] for k,d in donors.items()})
            require(proof["donors"]=={k:d["rows"][g] for k,d in cert.items()},"donor U")
            inputs[g] = dict(x=x,r=y,**extra),proof
        evidence = dict(s9=trace,donors=cert,reuse=not first,counts=reads(ad,trial,4 if first else 1))
        return ref,inputs,evidence

    def physical(self,z,entry,trial,old,item,role,fp):
        from . import inc_recipient_check as c
        i,s,m = trial["pair_id"],entry["support"],entry["model"]
        ad = m=="ad"
        frame = z["trace"]
        first = role==SIDES[0]
        cert = frame["donors"]
        require(frame["reuse"]==bool(not first) and frame["counts"]==reads(ad,trial,4 if first else 1)
                and set(cert)==set(ASSIGN[s]),"donor ledger")
        if first:
            require(self.previous is None,"donor order")
            self.previous = (m,s,i,cert)
        else:
            require(self.previous==(m,s,i,cert),"inconsistent normal probes")
            self.previous = None
        for k,rid in sites(i,s,self.choices).items():
            donor = cert[k]
            t = donor["visual"]
            base.vision.check_trace(dict(trials=[t],counts=reads(ad,trial,1)),ad,trial["truth"],[trial["placebo"]])
            require(donor["ref"]==rid and donor["image"]==self.sample.support_rows[rid]["image_sha256"]
                    and (donor["pixels"],t["hashes"]["a"]["z"])==self.refs[m,rid]
                    and t["ref_z"]==(entry["ref_z_sha"] if ad else None) and set(donor["rows"])==set(base.REGIONS),
                    "normal provenance")
            # Same actual source and partition must produce identical U with either fixed prefix.
            key = m,rid,tuple(trial["truth"]),tuple(trial["placebo"])
            require(self.digest_index.setdefault(key,donor["rows"])==donor["rows"],"prefix-dependent donor U")
        c.verify_item(dict(z,trace=dict(trials=[frame["s9"]],counts=reads(ad,trial,1))),
                      entry,trial,old,item,role,fp)
        for g in base.REGIONS:
            require(z["regions"][g]["witness"]["donors"]=={k:d["rows"][g] for k,d in cert.items()},
                    "rows fed to operator")
        return frame["counts"]

    def validate(self,witness,cells,x,y,q,m,s,region):
        d = op.validate(witness,cells,x,y)
        require(set(d)==set(op.ARMS),"dose keys")
        return dict(x=dict(sha=x,cos=0.),r=dict(sha=y,cos=0.),
                    **{a:dict(z,cos=z["natural_cos_mean"]) for a,z in d.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    p.add_argument("--model",choices=base.MODELS,required=True)
    args=p.parse_args()
    base.run(**vars(args),study=NormalAxis(args.source.parent),parent=history(args.source.parent))
