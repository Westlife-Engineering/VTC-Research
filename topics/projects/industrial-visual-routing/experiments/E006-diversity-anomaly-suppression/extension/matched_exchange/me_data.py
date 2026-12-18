"""P60 visual switching and matched alternatives. Inputs must predate any language decision."""
from pathlib import Path
import sys
from functools import lru_cache
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/k) for k in ('policy_range','operations')]
import pr_index as ix
import pr_replay as replay
import action_statics as fixed
from pr_index import DS,STATIC,REF,u,scan,draw,require,R,digest,hashfile,run_dir
from common6 import load,sha
from authority import AUTH,END,allocate

ROOT=R/'extension'/HERE.name
TAG='matched-exchange'
CONTEXTS=(('TM0148',1.26,119),('TM0177',1.2972,28),('TM0177',1.3,0),('TM0177',1.28,119),
          ('TM0190',1.32,119),('MS0298',1.1663,119),('TM0175',1.3,119),('TM0711',1.205,16))
RULES=('96ge2','96ge3','96ge4','96lt2','96eq2','96eq3','96eq4','96in23',
       '180ge4','41lt1','170ge3','15ge1','154ge4','density')
HISTORICAL=('FR','FO','96ge3','180ge4','41lt1','170ge3','15ge1','154ge4')
FR,FO,B=map(ix.COLUMNS.index,STATIC[2:5])
MODES=('joint','cal','test')
REPS=127
SEED=6020261218
FORMAT=('micro','fp','AUROC','AP','primary_obs','public_obs','primary','public')
require(len(RULES)==14 and len(set(CONTEXTS))==8 and len(set(STATIC+tuple(REF)))<=30
        and (FR,FO)==tuple(ix.COLUMNS.index(x)for x in u.UPPER[:2]),'scope')
fixed.STAGES['P56']=('policy_range','pr')


def methods(prefix,density):
    v=prefix[:,95]
    return np.stack((v>=2,v>=3,v>=4,v<2,v==2,v==3,v==4,(v==2)|(v==3),
                     prefix[:,179]>=4,prefix[:,40]<1,prefix[:,169]>=3,prefix[:,14]>=1,
                     prefix[:,153]>=4,density>=.0625))


def assignments(d):
    a=u.kb.observed()
    cols=[]
    for ph in ('cal','test'):
        v=u.visual.subset(a,ph,d,u.base.cohort(d,ph)[1])
        out=methods(v['prefix'],v['values'][:,list(v['feature_names']).index('delta_density_r2')])
        require(np.array_equal(out[[RULES.index(x) for x in HISTORICAL[2:]]].T,
                               u.choose(v['prefix'])),'six P56 rules')
        cols.append(out)
    return np.column_stack(cols)


@lru_cache(maxsize=None)
def labels(reps):
    rows=[('FR','joint','real',0),('FO','joint','real',0)]
    for rule in RULES:
        rows.extend((rule,mode,kind,j) for kind,n in [('real',1),('product',reps),('strata',reps)]
                    for j in range(n)for mode in MODES)
    require(len(rows)==2+len(RULES)*(1+2*reps)*3,'all diagnostics')
    return rows


def real_index(reps):
    return {k:i for i,(k,m,t,_)in enumerate(labels(reps))if t=='real' and m=='joint'}


def permuted(d,g,idx,cal,risk,cp,active,reps):
    """Create one exchange map per replicate, shared across visual conditions."""
    x=np.flatnonzero(active)
    moves=np.broadcast_to(x,(2*reps+1,len(x))).copy()
    for side in (0,1):
        ids=np.flatnonzero(cal[x]==bool(side))
        if not len(ids): continue
        group=(risk[x[ids]]>=np.median(risk[x[ids]])).astype(int)
        group+=2*(cp[x[ids]]>=np.median(cp[x[ids]]))
        for layer in range(2):
            rng=np.random.default_rng(np.random.SeedSequence([SEED,DS.index(d),g,idx,side,layer]))
            for subset in ([ids] if layer==0 else [ids[group==j]for j in range(4)]):
                if not len(subset):continue
                order=np.argsort(rng.random((reps,len(subset))),axis=1,kind='stable')
                moves[1+layer*reps:1+(layer+1)*reps,subset]=x[subset][order]
    require(np.array_equal(np.sort(moves,axis=1),np.broadcast_to(x,moves.shape))and
            (cal[moves]==cal[x]).all(),'valid stratified exchange')
    return x,moves


def design(d,g,i,part,risks,cp,prefix,reps):
    z,t,lo=CONTEXTS[g]
    risk=risks[u.RISK.index(z),part.seq]
    c=cp[part.seq]
    choose=prefix[:,part.seq]
    cal=np.arange(len(part.seq))<part.n
    low=risk<t
    active=(~low)&(c>=u.CP31[4])
    x,moves=permuted(d,g,i,cal,risk,c,active,reps)
    which=choose[:,moves]
    split=np.stack((np.ones(len(x),bool),cal[x],~cal[x]))
    switched=np.zeros((len(labels(reps)),len(x)),bool)
    switched[1]=True
    switched[2:]=(which[:,:,None,:]&split).reshape(len(switched)-2,len(x))
    for side in (cal[x],~cal[x]):
        n=which[:,:,side].sum(-1)
        require((n==n[:,0:1]).all(),'product and phase counts')
    lower=ix.COLUMNS.index(u.LOWER[u.LOW_ID.index(lo)])
    codes0=np.where(low,part.reps[lower],np.where(active,part.reps[FR],part.reps[B]))
    variants=np.broadcast_to(codes0,(len(switched),len(codes0))).copy()
    variants[:,x]=np.where(switched,part.reps[FO,x],part.reps[FR,x])
    real=real_index(reps)
    for j,k in enumerate(HISTORICAL):
        expected=np.where(active,part.reps[ix.COLUMNS.index(u.UPPER[j])],codes0)
        require(np.array_equal(variants[real[k]],expected),'P56 endpoint '+k)
    # Every switched image is restored individually, including equal-score alternatives.
    rule,site=np.where(which[:,0])
    ids=np.array([real[k]for k in RULES],np.int32)[rule]
    subset=variants[ids].copy()
    cols=x[site]
    subset[np.arange(len(cols)),cols]=part.reps[FR,cols]
    action=np.column_stack((ids,np.full(len(ids),i),part.seq[cols],cal[cols].astype(int),
                            (part.reps[FR,cols]!=part.reps[FO,cols]).astype(int))).astype(np.int32)
    meta=dict(category=part.category,images=int(len(x)),cal=int(cal[x].sum()),switches=int(len(cols)),
              indices=sha(part.seq[x].tobytes()),order=sha(moves.tobytes()),
              assignment=sha(np.packbits(switched,axis=1).tobytes()))
    observed=np.column_stack((switched[:,cal[x]].sum(1),switched[:,~cal[x]].sum(1),
             (switched^switched[[0,1]+[real[key]for key,*_ in labels(reps)[2:]]]).sum(1))).astype(np.int32)
    return variants,subset,action,observed,meta


def grid_context(d):
    ix.install()
    u.verify_archive()
    grid=scan.open_grid()
    ix.check(grid)
    cal,test,order,parts,risk,mask=ix.library(d,grid)
    cp=np.concatenate([grid[2]['CP31-'+phase+'-'+d]for phase in ('cal','test')])
    require(np.array_equal(mask[:,4],cp>=u.CP31[4]),'selected gate')
    choices=assignments(d)
    require(choices.shape==(len(RULES),len(cp)),'aligned inputs')
    return grid,parts,risk,cp,choices


def point_ids(d,grid):
    result={}
    idx=0
    for j,z in enumerate(u.RISK):
        row=scan.read(grid,(z,0,8))
        for g,(key,t,lo)in enumerate(CONTEXTS):
            if key!=z:continue
            st=int(np.searchsorted(row['shared'],t))
            base=u.LOW_ID.index(lo)*8
            sel=np.flatnonzero((row['u']==4)&(row['state']==st)&
                (row['line']>=base)&(row['line']<base+8))
            for v in sel:
                result[g,HISTORICAL[int(row['line'][v])-base]]=(int(idx+v),row[d+'_counts'][v],row[d+'_rank'][v])
        idx+=len(row['line'])
    require(idx==ix.total(grid),'full P56 inventory')
    return result
