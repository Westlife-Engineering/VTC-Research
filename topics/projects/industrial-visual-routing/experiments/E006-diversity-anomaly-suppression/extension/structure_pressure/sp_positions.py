"""P35. Reconstruct every selected sequential action on the same E006 image groups."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import os, sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'signal_range'))
import sr_run as signals
import sr_index as prior
from sr_data import (h,DS,REF,R,AUTH,SPLITS,TRIPLES,LINES,V,M,K,digest,keyset,load,s,
                     hashfile,require,run_dir,install,csv_rows,checked_csv,allocate,rd)
from su_index import fold,draw,COLUMNS
import paired_panels as pp

XR=R/'extension'
ROOT=XR/'structure_pressure'
OUT=HERE/'results'
TAG='structure-paths'
STUDIES=('P31','P33','P34','P37')
OLD=('risk_crossing','tri_everywhere')
COUNT=(878,20,250202,4760)
ORDER=tuple((p,d) for d in DS for p in ('cal','test'))
CP=('CP30','CP31')
MARKS=(XR/'risk_crossing/paired_summary.json',XR/'tri_everywhere/paired_summary.json',
       XR/'threshold_surface/ranges/accepted.json',XR/'signal_range/summary/accepted.json')
FILES=('PLAN.md','sp_positions.py','test_sp_positions.py','../signal_range/sr_data.py','../signal_range/sr_run.py',
       '../signal_range/sr_index.py','../threshold_surface/su_index.py','../threshold_surface/su_grid.py',
       '../operations/axis_draw.py','../operations/axis_fold.py','../authority.py','../operations/control.py')
LABELS=('W','W2','W2B','GU','GB','Rev','ST','A1','A5','L','U','B','Bm','STm','A5m',
        'ST_cal','ST_test','A5_cal','A5_test')
LOCK=ROOT/'positions.json'


def spec():
    return dict(code={f:hashfile(HERE/f) for f in FILES},parents={x:hashfile(p)for x,p in zip(STUDIES,MARKS,strict=True)},
        sources={k:hashfile(run_dir(k)/'accepted.json') for k in (h.g.cd.TAG,h.TAG,signals.TAG)},
        authorization=AUTH,roles=list(LABELS),counts=list(COUNT),studies=list(STUDIES),reference=list(REF),
        cp=list(CP),axes=['study','position','risk','cp','line','drop_fp','drop_both'],order=list(map(list,ORDER)))


def evidence():
    return [run_dir(k).name for k in (h.g.TAG,'three-actions',h.TAG,signals.TAG)]


def layers(grids):
    for k,name in enumerate(OLD):
        proof=load(MARKS[k])
        path=HERE.parent/name/'results/paired/strict.csv'
        require(hashfile(path)==proof['tables']['strict']['sha256'],'old strict locations')
        rows=csv_rows(path)
        loc=[]; cuts=[]; best=[]
        for row in rows:
            if k==0:
                line=LINES.index(int(row['line']))
                require(row['rule']=='absolute' and row['side']=='concentrated','fixed P31')
                cp,u,t=row['cp'],row['value'],row['right']
            else:
                require(row['side']=='concentrated' and row['trial']=='TR03418','P33 full route')
                line,cp,u,t=2,row['concentration'],row['right'],row['z']
            require(TRIPLES[line]==tuple(row[v] for v in ('low','upper','other')),'historical controls')
            loc.append((k,int(row['position']),signals.RISK.index(row['risk']),CP.index(cp),line,
                       int(row['drop_fp']),int(row['drop_both'])))
            cuts.append((float(t),float(u)))
            best.append([int(row[d+'_best24'])for d in DS])
        yield np.array(loc,np.int32),np.array(cuts,np.float64),np.array(best,np.uint16)
    for k,risks in ((2,h.RISK),(3,signals.RISK)):
        file=MARKS[k]
        params=load(file)
        keys=['loc','counts','weak'if k==2 else 'score']
        x=draw.reopen(file.parent,{q:params['files'][q]for q in keys})
        rates=x['counts'][:,:,0]
        if k==3:
            rates=rates[x['score']]
        else:
            require(np.array_equal(rates.min(1),x['weak']),'P34 rates')
        ids=np.flatnonzero(np.all(rates>1000,axis=1))
        axis,line,t,fp,strong=x['loc'][ids].T
        grid=grids[k-2][2]
        code,u=np.divmod(axis,len(grid['CP31']))
        risk=np.array([signals.RISK.index(r) for r in risks],np.int32)[code]
        loc=np.column_stack((np.full(len(ids),k),ids,risk,np.ones(len(ids),int),line,fp,strong)).astype(np.int32)
        z=np.empty(len(t),np.float64)
        for j in np.unique(code):
            active=code==j
            z[active]=grid[risks[j]][t[active]]
        yield loc,np.column_stack((z,grid['CP31'][u])),rates[ids].astype(np.uint16)


def visual(grids,risks):
    x=grids[1][2]
    bank=run_dir(h.g.cd.TAG)
    inputs=load(bank/'inputs.json')
    require(load(bank/'accepted.json')['inputs']==hashfile(bank/'inputs.json')
            and inputs['indicators']==hashfile(bank/'inputs.npz'),'CP inputs')
    loc=load(grids[1][0]/'inputs.json')['datasets']
    cuts={}; lengths=[]; halves=[]
    with np.load(bank/'inputs.npz',allow_pickle=False)as source:
        for phase,d in ORDER:
            q=h.g.cohort(d,phase)[1]
            require(keyset(q)==inputs['order'][phase+'-'+d]==loc[d][phase],'split map')
            suffix=phase+'-'+d
            lengths.append(len(q))
            block=source[suffix+'-values'][:,[h.g.cm.NAMES.index(v)for v in CP]]
            require(block.shape==(len(q),2) and np.array_equal(block[:,1],x['CP31-'+suffix]),'CP31')
            halves.append(block)
        for j in risks:
            code=signals.RISK[j]
            pieces=[x[f'{code}-{phase}-{d}']for phase,d in ORDER]
            if code in h.RISK:
                require(all(np.array_equal(a,grids[0][2][f'{code}-{p}-{d}'])for a,(p,d)in
                            zip(pieces,ORDER,strict=True)),'P34 risk')
            cuts[j]=np.concatenate(pieces)
    return cuts,np.concatenate(halves).T,np.cumsum(lengths)


def encode_routes(loc,values,risk,cp):
    """Exact identity is (L/U background, high set, concentrated-high set)."""
    n=cp.shape[1]
    w=(n+7)//8
    registry={}
    slot=np.empty(len(loc),np.uint32)
    for group,ids in pp.groups(2*loc[:,2]+loc[:,3]):
        z=risk[group//2]; c=cp[group%2]
        for start in range(0,len(ids),512):
            selected=ids[start:start+512]
            high=z>=values[selected,0,None]
            up=high&(c>=values[selected,1,None])
            masks=np.stack((np.packbits(high,axis=1),np.packbits(up,axis=1)),axis=1)
            for j,index in enumerate(selected):
                key=(int(loc[index,4]),masks[j].tobytes())
                slot[index]=registry.setdefault(key,len(registry))
    owner=np.full(len(registry),len(loc),np.int32)
    np.minimum.at(owner,slot,np.arange(len(loc),dtype=np.int32))
    require(np.array_equal(slot[owner],np.arange(len(owner))),'path inverse')
    keys=np.array([key for key,_ in registry],np.int16)
    mask=np.frombuffer(b''.join(raw for _,raw in registry),np.uint8).reshape(len(registry),2,w)
    require(np.all(loc[:,4]==keys[slot]) and np.all((mask[:,0]&mask[:,1])==mask[:,1]),'active arms')
    return slot,owner,keys,mask


def generate():
    grids=[hgrid(),signals.open_grid()]
    rows=list(layers(grids))
    require(tuple(len(x[0]) for x in rows)==COUNT,'complete per-study coverage')
    loc,cuts,rates=map(np.concatenate,zip(*rows,strict=True))
    require(np.isfinite(cuts).all()and rates.shape==(sum(COUNT),3) and np.all(rates>1000)
            and np.all(np.isin(loc[:,4],[2,6])) and
            all(np.all(np.diff(x[0][:,1])>0) for x in rows),'ordered P35 population')
    z,cp,ends=visual(grids,np.unique(loc[:,2]))
    slot,owner,line,mask=encode_routes(loc,cuts,z,cp)
    require(np.array_equal(rates[owner][slot],rates)and np.array_equal(loc[owner,5:][slot],loc[:,5:]),
            'rate and safety equivalence')
    high,upper=pp.POPCOUNT[mask].sum(2).T
    require((high<ends[-1]).all() and (upper>0).all() and (high>upper).all(),'all three arms active')
    print('routes',len(loc),len(owner),np.unique(line,return_counts=True),ends.tolist(),flush=True)
    return dict(loc=loc,cuts=cuts,rates=rates,slot=slot,owner=owner,line=line,mask=mask,ends=ends)


def hgrid():
    return signals.t.parent.open_grid()


def run(verify):
    params=spec()
    data=generate()
    mark=digest(params)
    dest=run_dir(TAG)if verify else allocate(TAG,evidence(),protocol=mark)
    files={k:s.rs.stable_array(dest/(k+'.npy'),v,verify)for k,v in data.items()}
    require(params==spec(),'positions changed')
    row=dict(spec=params,digest=mark,files=files,run=dest.name,config=hashfile(dest/'config.json'),
             paths=len(data['owner']),risks=[signals.RISK[i]for i in np.unique(data['loc'][:,2])])
    s.rs.fixed(dest/'accepted.json',row,verify)
    print('accepted',verify,mark,len(data['owner']),flush=True)


def read(fields):
    dest=run_dir(TAG)
    row=load(dest/'accepted.json')
    require(row['run']==dest.name and row['config']==hashfile(dest/'config.json') and row['spec']==spec()
            and row['digest']==digest(row['spec']),'P35 routes')
    return row,draw.reopen(dest,{k:row['files'][k]for k in fields})


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU')
    install()
    ROOT.mkdir(exist_ok=True,parents=True)
    run(args.verify)
