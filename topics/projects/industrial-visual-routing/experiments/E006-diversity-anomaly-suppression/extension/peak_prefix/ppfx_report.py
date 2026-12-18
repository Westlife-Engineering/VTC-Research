"""P61 summaries. Treat prefix length, rule polarity, and integer cutoff separately."""
from argparse import ArgumentParser
from pathlib import Path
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

STAGE='P61'
ea.CROSSINGS[STAGE]=('peak_prefix','ppfx')
ea.install()
import ppfx_grid as grid
require(grid.WIDTH == 1 and grid.mask_labels()[0]['index'] == 0, 'one unconditional mask')
grid.LEVELS = (0,)  # Legacy inventory placeholder. Actual CP31 is encoded in each line.


def name(study,i):
    line,h=int(study.pop.line[i]),int(study.pop.state[i])
    k=int(study.risk[i])+1
    z,t,c,l=study.u.SETTINGS[line//2]
    return dict(risk=study.u.RISK[k-1],mask_index=0,line=line,k=k,h=h,gate=line//2,
                choose_fo='lt'if line%2 else 'ge',signal=z,t=t,u=c,
                low_id=l,other=study.u.BACKGROUND,t_closed=h)


def categories(study):
    p=study.pop
    return [('h',p.state,range(15)),('direction',p.line%2,('ge','lt')),
            ('gate',p.line//2,range(36))]


def ordinal(study):
    p=study.pop
    out=np.full((192,72,15),-1,np.int64)
    out[study.risk,p.line,p.state]=p.pos
    require((out>=0).sum()==p.n,'P61 unique archive mapping')
    for line in range(0,72,2):
        for h in (0,14):
            a=out[:,line,h]
            b=out[:,line+1,14-h]
            require(np.array_equal(a>=0,b>=0)and (np.all(a<0)or np.all(a>=0)),'control support')
            if np.all(a>=0):
                require(len(np.unique(p.shared[np.r_[a,b]]))==1,'fixed endpoints identical')
    return out


class Study(ea.Expanded):
    def __init__(self):
        super().__init__(STAGE)
        self.sources['report']=hashfile(Path(__file__))

    name=name

    def line_changes(self):
        by=ordinal(self)
        p=self.pop
        for line in range(0,72,2):
            x,y=by[:,line].ravel(),by[:,line+1].ravel()
            ok=(x>=0)&(y>=0)
            yield dict(gate=line//2,left=line,right=line+1,states=len(x),
                left_only=int(((x>=0)&(y<0)).sum()),right_only=int(((x<0)&(y>=0)).sum()),
                both=int(ok.sum()),**inv.paired_difference(x[ok],y[ok],p,self.metric))


class View(join.View):
    def __init__(self):
        super().__init__(STAGE)
        self.study.name=name.__get__(self.study)
        self.src.update(joint_program=hashfile(Path(__file__)),slices=hashfile(Path(join.__file__)))
        self.by=ordinal(self.study)

    def groups(self):
        yield from super().groups()
        for family,codes,levels in categories(self.study):
            for j,value in enumerate(levels):
                yield dict(scope='deployable',family=family,value=value,**self.summary(self.pop.pos[codes==j]))

    def probes(self):
        # Entire measured t × u group, including any incomplete positions.
        p=self.pop
        z=self.u.SIGNAL
        for low_id,ts in [(0,(1.24,1.255,1.26,1.27)),(119,(1.24,1.255,1.26,1.27)),
                          *((j,(1.255,1.26))for j in (0,119,16,28))]:
            lines=np.array([i*2 for i,x in enumerate(self.u.SETTINGS) if x[0]==z and x[1]in ts and x[3]==low_id])
            require(len(lines)==len(ts)*3,'all three cuts')
            for side in (0,1):
                for h in range(15):
                    vals=self.by[:,lines+side,h]
                    for length in (1,3):
                        for begin in range(len(vals)-length+1):
                            ix=vals[begin:begin+length].ravel()
                            ids=ix[ix>=0]
                            row=dict(signal=z,low_id=low_id,t_first=ts[0],t_last=ts[-1],choose_fo='lt'if side else 'ge',
                                h=h,k_first=begin+1,k_last=begin+length,length=length,
                                states=len(ix),complete=len(ids),distinct=len(np.unique(p.shared[ids])),
                                strong=int(p.strong[ids].sum()),strict=int((p.weak[ids]>1000).sum()),
                                public_over=int(self.strict[ids].sum()),primary_floor='',public_floor='',
                                VisA_primary='',VisA_public='',MVTec_primary='',MVTec_public='',
                                KSDD2_primary='',KSDD2_public='',primary_intersection='',public_intersection='')
                            if len(ix)==len(ids):
                                row.update(primary_floor=int(p.weak[ids].min()),public_floor=int(self.weak[ids].min()),
                                           **self.intersection(ids))
                            yield row

    def join_masks(self):
        p=self.pop
        for line in self.u.LINES:
            left,right=self.by[0,line,[0,14]]
            for h in range(1,14):
                x=self.by[:,line,h]
                z=x[x>=0]
                ans=dict(line=line,gate=line//2,choose_fo='lt'if line%2 else 'ge',h=h,complete=len(z),
                    distinct=len(np.unique(p.shared[z])),left=int(left),right=int(right))
                for tag,w,o in [('primary',p.weak,np.ones(p.n,bool)),('public',self.weak,self.observed)]:
                    eligible=z[o[z]]
                    valid=left>=0 and right>=0 and o[left]and o[right]
                    ref=max(w[left],w[right])if valid else None
                    selected=w[eligible].astype(int)
                    for key,value in dict(reference=int(ref)if valid else '',retained=len(selected),
                            over=int((selected>1000).sum()),up=int((selected>ref).sum())if valid else '',
                            down=int((selected<ref).sum())if valid else '',
                            peak=int(selected.max()) if len(selected) else '',
                            median=float(np.median(selected))if len(selected)else '').items():
                        ans[tag+'_'+key]=value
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
