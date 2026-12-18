"""Compare conditional policies. Decompose jointly complete cells at fixed image gates."""
from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path
from contextlib import contextmanager
import os
import sys

import numpy as np

import expanded_actions as expanded
import action_inventory as inv
import action_statics as static
import action_slices as slices
import paired_panels as pp
from common6 import hashfile,require

STUDIES={'P55':('joint_switch','js'),'P56':('policy_range','pr'),'P57':('peak_balance','pkb')}
HERE=Path(__file__).resolve().parent


@contextmanager
def source(stage):
    expanded.CROSSINGS[stage]=STUDIES[stage]
    expanded.install()
    prior=inv.load_context
    # P26c owns the original import name pr_run. P56 has a privately loaded scanner.
    def load_context(key):
        if key!='P56':return prior(key)
        require(stage==key,'one inventory per process')
        sys.path.insert(0,str(HERE.parent/STUDIES[key][0]))
        ix=import_module('pr_index')
        points,replay=[import_module(n)for n in ('pr_points','pr_replay')]
        ix.install()
        from verification.archived import install
        install()
        from sr_results import locate,recount
        return (ix.u,ix.scan,ix,points,replay),locate,recount
    inv.load_context=load_context
    try:
        yield
    finally:
        inv.load_context=prior


def discrete(self,i):
    r=self.risk[i]
    t=self.axes[r][self.pop.state[i]]
    t=float(t)if np.isfinite(t)else '+inf'
    return dict(risk=self.u.RISK[r],mask_index=int(self.mask[i]),line=int(self.pop.line[i]),
                t_sample=t,t_closed=t)


class Study(expanded.Expanded):
    def __init__(self,stage):
        super().__init__(stage)
        self.sources.update(policy_report=hashfile(Path(__file__)))
        if stage=='P55':
            self.name=discrete.__get__(self)

    def spans(self):
        for row in super().spans():
            if self.stage=='P55':row['last_sample']=row.pop('t_closed')
            yield row


def gain(x):
    return dict(up=int((x>0).sum()),down=int((x<0).sum()),tie=int((x==0).sum()),
                mean=float(np.mean(x))if len(x)else '',median=float(np.median(x))if len(x)else '')


def align(study,lines):
    p=study.pop
    ids=[study.by_line.get(line,p.pos[:0])for line in lines]
    keys=[study.key[idx]for idx in ids]
    shared=keys[0]
    for v in keys[1:]:
        shared=np.intersect1d(shared,v,assume_unique=True)
    out=np.asarray([i[np.searchsorted(k,shared)]for i,k in zip(ids,keys)])
    require((study.key[out]==shared[None,:]).all(),'same risk, u, t')
    return out


class Comparison(slices.View):
    def __init__(self,stage):
        super().__init__(stage)
        self.src.update(implementation=hashfile(Path(__file__)),slices=hashfile(Path(slices.__file__)))
        if stage=='P55':
            self.study.name=discrete.__get__(self.study)

    def groups(self):
        yield from super().groups()
        p=self.pop
        vals=[]
        for lo,up,other in self.u.TRIPLES:
            l=lo.startswith('NSL')
            u=up not in ('X_OO_8_FR','X_OO_8_FO')
            vals.append('both'if l and u else 'L'if l else 'U'if u else 'fixed')
        for label in ('fixed','U','L','both'):
            sub=p.pos[np.asarray(vals)[p.line]==label]
            yield dict(scope='deployable',family='policy',value=label,**self.summary(sub))

    def support(self):
        for row in super().support():
            if self.stage=='P55':row['last_sample']=row.pop('t_closed')
            yield row

    def probes(self):
        if self.stage=='P55':
            entries=(('TM0177',1.30),('TM0190',1.32),('MS0298',1.1663),('TM0711',1.2085))
            for risk,t in entries:
                for masks in ([4],[3,4,5]):
                    yield from self.probe('fixed', (risk,),masks,t,t)
        elif self.stage=='P56':
            entries=(('primary','TM0177',1.298,1.301),('primary','TM0190',1.31,1.33),
                     ('primary','TM0711',1.205,1.2085),('secondary','TM0175',1.295,1.31),
                     ('secondary','TM0160',1.25,1.30),('secondary','TM0177',1.26,1.295),
                     ('secondary','TM0190',1.305,1.33))
            for role,risk,lo,hi in entries:
                for masks in ([3],[4],[5],[3,4,5]):
                    yield from self.probe(role,(risk,),masks,lo,hi)
        else:
            for risk in self.u.RISK:
                yield from self.probe('reference', (risk,),[0,1,2],1.2142807092517547,1.2626618306740796)

    def join_masks(self):
        p=self.pop
        s=self.study
        ts=self.u.TRIPLES
        lo0,up0,b0=ts[0]
        for line,(lo,up,b) in enumerate(ts):
            a=(lo,up0,b0)
            b1=(lo0,up,b0)
            if lo==lo0 or up==up0 or a not in ts or b1 not in ts: continue
            quartet=[0,ts.index(a),ts.index(b1),line]
            ids=align(s,quartet)
            # These are comparisons of positions, including repeated scores.
            out=dict(line=line,lower_only=quartet[1],upper_only=quartet[2],L=lo,U=up,
                     total=len(self.u.RISK)*self.study.w*self.study.s,common=ids.shape[1],
                     strong_four=int(p.strong[ids].all(0).sum()))
            for j in range(4):
                alone=s.by_line.get(quartet[j],p.pos[:0])
                out['complete_'+str(j)]=len(alone)
                out['alone_primary_'+str(j)]=int((p.weak[alone]>1000).sum())
                out['alone_public_'+str(j)]=int(self.strict[alone].sum())
            for tag,weak,rates,legal in [('primary',p.weak,p.rates,np.ones(p.n,bool)),
                                        ('public',self.weak,self.rates,self.observed)]:
                eligible=ids[:,legal[ids].all(0)]
                out[tag+'_n']=eligible.shape[1]
                for key,values in [('floor',weak)]+[(d,rates[:,j])for j,d in enumerate(pp.DS)]:
                    matrix=values[eligible].astype(np.int32)
                    x,y,z,v=matrix
                    for mode,gap in [('interaction',v-y-z+x),('above_singles',v-np.maximum(y,z))]:
                        out.update({f'{tag}_{key}_{mode}_{k}':value for k,value in gain(gap).items()})
                majority=weak[eligible]>1000
                for j in range(4):
                    out[tag+'_over_'+str(j)]=int(majority[j].sum())
                alone=majority[-1]&~majority[:3].any(0)
                out[tag+'_new']=int(alone.sum())
                out[tag+'_new_strong']=int((alone&p.strong[eligible[-1]].astype(bool)).sum())
                out[tag+'_lost']=int((~majority[-1]&majority[:3].any(0)).sum())
            yield out


def main():
    p=ArgumentParser()
    p.add_argument('stage',choices=STUDIES)
    p.add_argument('command',choices=('primary','common','summary'))
    p.add_argument('dataset',nargs='?',choices=pp.DS)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==''and 1<=a.workers<=8,'CPU only')
    with source(a.stage):
        if a.command=='primary':Study(a.stage).export(a.verify)
        elif a.command=='common':static.run(a.stage,a.dataset,a.verify,a.workers)
        else:Comparison(a.stage).export(a.verify)


if __name__=='__main__':
    main()
