"""P52. Same-gate comparisons with both constant choices and the fixed six."""
from argparse import ArgumentParser
from pathlib import Path
from types import FunctionType
import os
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'operations'))
import expanded_actions as ea
import action_inventory as inv
import action_statics as st
import action_slices as join
import paired_panels as pp
from common6 import hashfile,require

STAGE='P52'
ea.CROSSINGS[STAGE]=('coverage_choice','cc')
ea.install()


def pairs(lines,count):
    require(len(lines)==256 and count==2,'P52 triples')
    for a,b in inv.combinations(lines,count):
        x,y=a%128,b%128
        if (a//128==b//128 and (x<=1 or x//2==y//2))or(x==y):
            yield a,b


def discrete(study,i):
    r=study.risk[i]
    value=study.axes[r][study.pop.state[i]]
    return dict(risk=study.u.RISK[r],mask_index=int(study.mask[i]),line=int(study.pop.line[i]),
                t_sample=float(value)if np.isfinite(value)else '+inf',
                t_closed=float(value)if np.isfinite(value)else '+inf')


class Study(ea.Expanded):
    def __init__(self):
        super().__init__(STAGE)
        self.sources.update(report=hashfile(Path(__file__)),adapter=hashfile(HERE/'cc_resume.py'),
                            dispatch=hashfile(self.u.ROOT/'dispatch.json'))

    name=discrete
    line_changes=FunctionType(inv.Study.line_changes.__code__,dict(vars(inv),combinations=pairs))

    def spans(self):
        for row in super().spans():
            row['last_sample']=row.pop('t_closed')
            yield row


class View(join.View):
    def __init__(self):
        super().__init__(STAGE)
        self.study.name=discrete.__get__(self.study)
        self.src['joint_program']=hashfile(Path(__file__))
        self.src['slices']=hashfile(Path(join.__file__))
        self.rules=self.u.labels()

    def groups(self):
        yield from super().groups()
        p=self.pop
        for k in ('feature','q','choose_fo','label'):
            levels=['fixed'if x['feature']=='fixed'else 'adaptive' if k=='label'else str(x[k])for x in self.rules]
            for level in dict.fromkeys(levels):
                ids=p.pos[(np.array(levels)[p.line]==level)]
                yield dict(scope='deployable',family=k,value=level,**self.summary(ids))

    def probes(self):
        for t,k in ((1.30,'TM0177'),(1.205,'TM0711'),(1.2085,'TM0711'),(1.26,'TM0133'),(1.26,'TM0148')):
            for m in ([4],[3,4,5]):
                yield from self.probe('measured', (k,),m,t,t)

    def support(self):
        for row in super().support():
            row['last_sample']=row.pop('t_closed')
            yield row

    def join_masks(self):
        p,s=self.pop,self.study
        keys={i:s.by_line.get(i,p.pos[:0])for i in range(256)}
        for l in range(2):
            fr,fo=keys[l*128],keys[l*128+1]
            i,j=inv.matched(s.key[fr],s.key[fo])
            fr,fo=fr[i],fo[j]
            for v in range(2,128):
                b=l*128+v
                ids=keys[b]
                i,j=inv.matched(s.key[fr],s.key[ids])
                post=ids[j]
                ans=dict(line=b,low=self.rules[b]['low'],feature=self.rules[b]['feature'],
                    q=self.rules[b]['q'],choose_fo=self.rules[b]['choose_fo'],complete=len(ids),
                    distinct=len(np.unique(p.shared[ids])),fixed_both=len(fr),all_three=len(post),
                    different_fr=int((p.shared[post]!=p.shared[fr[i]]).sum()),
                    different_fo=int((p.shared[post]!=p.shared[fo[i]]).sum()))
                for name,w,observed in [('primary',p.weak,np.ones(p.n,bool)),('public',self.weak,self.observed)]:
                    h=observed[fr[i]]&observed[fo[i]]&observed[post]
                    y=np.maximum(w[fr[i[h]]],w[fo[i[h]]]).astype(int)
                    x=w[post[h]].astype(int)
                    z=x-y
                    for field,val in dict(retained=len(z),up=int((z>0).sum()),tie=int((z==0).sum()),
                            down=int((z<0).sum()),median=float(np.median(z))if len(z)else '',
                            maximum=int(z.max())if len(z)else '',new_over=int(((x>1000)&(y<=1000)).sum()),
                            lost_over=int(((x<=1000)&(y>1000)).sum()),
                            sole_over=int(((x>1000)&(y<=1000)&(p.strong[post[h]]>0)).sum())).items():
                        ans[name+'_'+field]=val
                yield ans


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('command',choices=('primary','common','summary'))
    p.add_argument('dataset',nargs='?',choices=pp.DS)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==''and 1<=a.workers<=8,'CPU only')
    if a.command=='primary':Study().export(a.verify)
    elif a.command=='common':st.run(STAGE,a.dataset,a.verify,a.workers)
    else:View().export(a.verify)
