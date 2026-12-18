"""Independent numerical upper bounds on the possible U53 dose for each query."""
import argparse
import time
import numpy as np
import scipy

from analysis6 import checked_csv
from common6 import hashfile,keyset,load,require,run_dir
import equal_replay as p
from authority import AUTH,allocate
from normal_support import stable_array
from policy_run import fixed


def tag(ph,ds):
    return p.tag(ph,ds)+'-bounds'


def audit(ph,ds,stamp,verify):
    start,cpu=time.time(),time.process_time()
    name=p.tag(ph,ds)
    ref=run_dir(name)
    desc=dict(stamp=stamp,parent=hashfile(ref/'accepted.json'),numpy=np.__version__,scipy=scipy.__version__)
    here=run_dir(tag(ph,ds)) if verify else allocate(tag(ph,ds),[ref.name],**desc)
    cfg=load(here/'config.json')
    require(cfg['scope']==desc and cfg['authorization']==AUTH and cfg['parents']==[ref.name]
            and cfg['created']>=load(ref/'accepted.json')['sealed'],'LP metadata')
    q,_,m=p.data(ph,ds,stamp)
    refs,_=p.cohort(ds,ph)
    cats=np.array([r['category'] for r in q])
    micro=np.array([bool(r.get('micro')) for r in q])
    result={}
    for cat in sorted(refs):
        j=np.flatnonzero(cats==cat)
        h=p.prev.nuisance(p.normal_response(ds,cat)[:,p.KEEP])
        audits=p.math.lp_bounds(m['utility'][j],m['cost'][j],h,2*m['delta'][j])
        for k,v in audits.items():
            if k not in result:
                result[k]=np.empty((len(q),*v.shape[1:]),v.dtype)
            result[k][j]=v
        print(ph,ds,cat,len(j),round(time.time()-start,2),flush=True)
    free=result['upper_bound']
    require(len(free)==len(q) and (np.diff(free,axis=1)<=2*p.math.BALANCE_TOL).all()
            and free.min()>=-p.math.BALANCE_TOL and free.max()<=1+p.math.BALANCE_TOL,'LP nesting')
    rows=[]
    for cat in ['ALL',*sorted(refs)]:
        j=(cats==cat) if cat!='ALL' else np.ones(len(q),bool)
        for pop,ix in [('all',j),('micro',j&micro)]:
            if not ix.any() or (ph!='test' and pop!='all'):
                continue
            for z,g in enumerate(p.GROUP):
                delta=2*m['delta'][ix]
                row=dict(phase=ph,dataset=ds,category=cat,population=pop,images=len(delta),group=g,
                         degenerate=int((delta==0).sum()),group_degenerate=int(m['group_degenerate'][ix,z].sum()),
                         rank_min=m['rank'][ix,z].min(),rank_max=m['rank'][ix,z].max(),
                         projection=delta.mean(),group_own=2*m['group_delta'][ix,z].mean(),
                         mean_cost=192*m['cost_center'][ix].mean(),
                         base_utility=m['utility_center'][ix].mean())
                for k in ('mass_error','center_error','cost_error','utility_error','nuisance_error'):
                    row[k]=float(m[k][ix,z].max())
                for label in ('projection','free_center','uniform_center'):
                    if label=='projection':
                        a=delta
                    else:
                        a=free[ix,z,p.math.LP_KINDS.index(label)]
                        row[label]=float(a.mean())
                        row[label+'_near_zero']=int((a<1.e-7).sum())
                    for v,x in zip(('min','q10','q50','q90','max'),np.quantile(a,[0,.1,.5,.9,1]),strict=True):
                        row[label+'_'+v]=x
                row['lp_retries']=result['presolve_retry'][ix,z].sum()
                for k,v in result.items():
                    if k.endswith(('_error','_gap')) and k!='primal_gap':
                        row['lp_'+k]=abs(v[ix,z]).max()
                rows.append(row)
    arrays={k:stable_array(here/(k+'.npy'),v,verify) for k,v in result.items()}
    info=checked_csv(here/'bounds.csv',rows,verify)
    require(stamp==p.check(),'changed LP')
    fixed(here/'accepted.json',dict(**desc,run=here.name,order=keyset(q),
        registration=hashfile(here/'config.json'),arrays=arrays,bounds=info,solved=free.size),verify)
    print('verified' if verify else 'accepted',name,here.name,free.size,'wall',time.time()-start,
          'cpu',time.process_time()-cpu,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    p.install()
    study=p.check()
    for ph,ds in p.SPLITS:
        audit(ph,ds,study,args.verify)
