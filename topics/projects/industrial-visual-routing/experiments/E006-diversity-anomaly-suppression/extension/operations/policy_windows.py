"""Exact post hoc interval search. Only reuse fully signed positions and their paired masks."""
from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
import os
import numpy as np
import paired_panels as pp
from common6 import require,hashfile,digest,load
import action_slices as comparison
import policy_report as report

CUTS={'P56':(3,4,5),'P57':(0,1,2),'P58':(0,)}
LEVELS=(1000,1050,1100,1150,1200)
TARGETS=(.005,.01,.02,.04,.06,.1)


def count(bits):
    return pp.POPCOUNT[bits].sum(-1,dtype=np.int32)


def scores(a):
    return count(a).min(-1)


def solve(bits,low,high,levels=LEVELS,targets=TARGETS):
    """For each possible left end, binary lift maximal passing or first wide-enough interval."""
    n=len(low)
    require(bits.ndim==3 and bits.shape[0]==n==len(high)>0 and np.isfinite(low).all()
            and np.isfinite(high).all() and (low<high).all() and np.array_equal(high[:-1],low[1:]),
            'finite adjacent states')
    # Runs with identical per-library intersections can be treated as a single interval.
    change=np.r_[0,np.flatnonzero(np.any(bits[1:]!=bits[:-1],axis=(1,2)))+1,n]
    first,last=change[:-1],change[1:]-1
    lo,hi=low[first],high[last]
    table=[bits[first]]
    m=len(first)
    while 2**len(table)<=m:
        half=2**(len(table)-1)
        table.append(table[-1][:-half]&table[-1][half:])
    initial=np.arange(m)
    def put(kind,threshold,starts,stops,acc):
        if not len(starts):return
        width=hi[stops]-lo[starts]
        value=scores(acc)
        if kind=='widest':
            best=np.lexsort((starts,-value,-width))[0]
        else:
            best=np.lexsort((starts,width,-value))[0]
        i,j=first[starts[best]],last[stops[best]]
        direct=np.bitwise_and.reduce(bits[i:j+1],axis=0)
        require(np.array_equal(acc[best],direct),'interval intersection')
        yield kind,threshold,int(i),int(j),count(direct)
    for cut in levels:
        stops=initial.copy()
        acc=np.full_like(table[0],255)
        for power in range(len(table)-1,-1,-1):
            size=2**power
            valid=np.flatnonzero(stops+size<=m)
            if not len(valid):continue
            candidate=acc[valid]&table[power][stops[valid]]
            ok=scores(candidate)>cut
            accept=valid[ok]
            stops[accept]+=size
            acc[accept]=candidate[ok]
        good=initial<stops
        yield from put('widest',cut,initial[good],stops[good]-1,acc[good])
    for t in targets:
        # Fix the binary64 comparison to hi - lo >= t even at an exact endpoint.
        left=initial.copy()
        right=np.full(m,m,int)
        while (left<right).any():
            ids=np.flatnonzero(left<right)
            mid=(left[ids]+right[ids])//2
            meets=hi[mid]-lo[ids]>=t
            right[ids[meets]]=mid[meets]
            left[ids[~meets]]=mid[~meets]+1
        ids=np.flatnonzero(left<m)
        if not len(ids):continue
        j=left[ids]
        length=j-ids+1
        acc=np.empty_like(table[0][ids])
        for k,base in enumerate(table):
            segment=1<<k
            ok=(segment<=length)&(length<segment*2)
            if ok.any():
                acc[ok]=base[ids[ok]]&base[j[ok]-segment+1]
        valid=scores(acc)>1000
        yield from put('minimum_width',t,ids[valid],j[valid],acc[valid])


def plan(view,cuts):
    p=view.pop
    u=view.u
    s=view.study
    require(sum(int(x in cuts)for x in range(s.w))==len(cuts),'axis masks')
    for label,mode in [('primary',p.weak>1000),('public',view.strict)]:
        selected=p.pos[(p.strong>0)&np.isin(view.mask,cuts)&mode]
        bits=s.packed if label=='primary'else view.bits
        key=view.risk[selected].astype(np.int64)*s.l+p.line[selected]
        by_line={k:selected[ids] for k,ids in pp.groups(key)}
        for risk,z in enumerate(u.RISK):
            axis=s.axes[risk]
            for line in range(s.l):
                cover=by_line.get(risk*s.l+line,p.pos[:0])
                matrix=np.full((len(cuts),s.s),-1,np.int32)
                for j,mask in enumerate(cuts):
                    ids=cover[view.mask[cover]==mask]
                    matrix[j,p.state[ids]]=ids
                active=(matrix>=0).all(0)
                active[[0,-1]]=False
                states=np.flatnonzero(active)
                best={}
                if len(states):
                    rows=matrix[:,states]
                    joint=np.stack([np.bitwise_and.reduce(bits[d][p.slots[rows,j]],axis=0)
                                    for j,d in enumerate(pp.DS)],axis=1)
                    for group in np.split(np.arange(len(states)),np.flatnonzero(np.diff(states)!=1)+1):
                        c=states[group]
                        for kind,target,i,j,counts in solve(joint[group],axis[c-1],axis[c]):
                            a,b=int(c[i]),int(c[j])
                            minimum=int(counts.min())
                            width=float(axis[b]-axis[a-1])
                            rank=(width,minimum,-a) if kind=='widest'else(minimum,-width,-a)
                            if (kind,target)not in best or best[kind,target][0]<rank:
                                best[kind,target]=(rank,a,b,minimum,width,counts)
                for kind,thresholds in [('widest',LEVELS),('minimum_width',TARGETS)]:
                    for target in thresholds:
                        item=best.get((kind,target))
                        result=dict(risk=z,line=line,panel=label,cut_ids=' '.join(map(str,cuts)),rule=kind,
                                  threshold=target,passing_positions=len(cover),passing_states=len(states),
                                  found=int(item is not None),first='',last='',start='',stop='',width='',
                                  states='',positions='',different_scores='',minimum='',VisA='',MVTec='',KSDD2='')
                        if item is not None:
                            _,a,b,minimum,width,counts=item
                            sel=matrix[:,a:b+1].ravel()
                            require((sel>=0).all() and (p.strong[sel]>0).all(),'no holes')
                            result.update(first=a,last=b,start=float(axis[a-1]),stop=float(axis[b]),width=width,
                                    states=b-a+1,positions=len(sel),different_scores=len(np.unique(p.shared[sel])),
                                    minimum=minimum,**dict(zip(pp.DS,map(int,counts))))
                        yield result


def run(stage,verify):
    if stage=='P58':
        report.STUDIES[stage]=('linked_concentration','lk')
    with report.source(stage):
        view=comparison.View(stage)
        u=view.u
        source=load(u.ROOT/'common_summary.json')
        require(source['stamp']==digest(source['report']) and source['report']['stage']==stage and
            source['report']['totals']==view.summary(view.select),'signed aggregates')
        result=list(plan(view,CUTS[stage]))
        require(len(result)==2*(len(LEVELS)+len(TARGETS))*len(u.RISK)*len(u.TRIPLES),'table coverage')
        tables={}
        pp.public(u.HERE/'results'/'breadth','windows',result,verify,tables,part=5000)
        doc=dict(stage=stage,sources=view.src,program=hashfile(Path(__file__)),
              summary=hashfile(u.ROOT/'common_summary.json'),rows=len(result),tables=tables)
        view.study.ix.draw.fixed(u.ROOT/'breadth.json',dict(stamp=digest(doc),report=doc),verify)
        print('accepted breadth',stage,verify,digest(doc),len(result),sum(v['found'] for v in result))


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('stage',choices=CUTS)
    cli.add_argument('--verify',action='store_true')
    args=cli.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    run(args.stage,args.verify)
