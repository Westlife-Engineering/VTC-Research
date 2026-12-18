"""P60 summarize unconditional exchange and one-image restoration, including observed failures."""
from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
import numpy as np
import me_run as r
from me_run import q,DS,CONTEXTS,RULES,MODES,FORMAT,REPS,ROOT,HERE,hashfile,digest,require
import paired_panels as pp

PANELS=('primary','public')
KINDS=('product','strata')
LABELS=q.labels(REPS)
INDEX={v:i for i,v in enumerate(LABELS)}
ROOT_OUT=HERE/'results'


def transitions(start,stop):
    return int(pp.POPCOUNT[~start&stop].sum()),int(pp.POPCOUNT[start&~stop].sum())


def compare(sample,actual):
    below,equal=int((sample<actual).sum()),int((sample==actual).sum())
    return dict(real=int(actual),lower=below,ties=equal,higher=int(len(sample)-below-equal),
                median=int(np.median(sample)),p05=int(np.sort(sample)[6]),p95=int(np.sort(sample)[120]),
                minimum=int(sample.min()),maximum=int(sample.max()),over=int((sample>1000).sum()))


def load_context(g,stamp):
    x=[]
    for d in DS:
        receipt,data=r.read(d,g,stamp)
        require(receipt['positions']==len(LABELS) and len(receipt['products'])==len(data['selection']),
                'P60 product dimensions')
        for src,key in (('main','bits'),('individual','individual_bits')):
            a,b=data[src],data[key]
            require(a.shape==(len(b),8) and b.shape[1:]==(2,250) and
                    np.array_equal(a[:,6:],pp.POPCOUNT[b].sum(2)) and
                    (a[:,4]>=a[:,5]).all() and np.all((b[:,1]&b[:,0])==b[:,1]),'aligned counts')
        x.append((receipt,data))
    return x


def one_context(g,x):
    z,t,low=CONTEXTS[g]
    prefix=dict(context=g,signal=z,t=t,low_id=low)
    rows=defaultdict(list)
    a=np.stack([e['main'] for _,e in x],1)
    obs=a[:,:,4:6].min(1).astype(int)
    rate=a[:,:,6:8].astype(int)
    floor=rate.min(1)
    sel=np.stack([e['selection'].sum(0) for _,e in x],1)
    for i,(rule,mode,kind,rep) in enumerate(LABELS):
        key=dict(**prefix,rule=rule,mode=mode,kind=kind,rep=rep,position=i)
        row=dict(key)
        for j,k in enumerate(PANELS):
            row[k+'_obs']=int(obs[i,j])
            row[k]=int(floor[i,j])
            for d,v in zip(DS,rate[i,:,j],strict=True):
                row[d+'_'+k]=int(v)
        if kind!='real':
            rows['permuted'].append(row)
            continue
        for ix,(d,(rec,e)) in enumerate(zip(DS,x,strict=True)):
            value=a[i,ix]
            for m in ((0,1,2)if ix<2 else(3,)):
                row[d+'_'+FORMAT[m]]=float(value[m])
            for m,k in enumerate(('cal','test','off_joint')):
                row[d+'_'+k]=int(sel[i,ix,m])
            for j,k in enumerate(PANELS):
                tag=d+'_'+k
                row[tag+'_obs']=int(value[4+j])
                row[tag+'_up_FR'],row[tag+'_down_FR']=transitions(e['bits'][0,j],e['bits'][i,j])
                require(row[tag]-rate[0,ix,j]==row[tag+'_up_FR']-row[tag+'_down_FR'],'FR swap arithmetic')
        rows['observed'].append(row)
    for rule in RULES:
        joint=INDEX[rule,'joint','real',0]
        for mode in MODES:
            real=INDEX[rule,mode,'real',0]
            for kind in KINDS:
                ix=np.asarray([INDEX[rule,mode,kind,i] for i in range(REPS)])
                require(np.all(sel[ix,:,:2]==sel[real,:,:2]),'P60 count preservation')
                for j,k in enumerate(PANELS):
                    target=rate[real,:,j]
                    key=dict(**prefix,rule=rule,mode=mode,panel=k,kind=kind)
                    for dim,d in enumerate((*DS,'floor')):
                        if d=='floor':
                            sample=floor[ix,j]
                            actual=floor[real,j]
                            passed=obs[:,j]
                            moves=sel[ix,:,2].sum(1)
                        else:
                            sample=rate[ix,dim,j]
                            actual=target[dim]
                            passed=a[:,dim,4+j]
                            moves=sel[ix,dim,2]
                        rows['matched'].append(dict(key,group=d,**compare(sample,actual),
                            real_obs=int(passed[real]),random_obs=int(passed[ix].sum()),
                            random_valid_over=int((passed[ix].astype(bool)&(sample>1000)).sum()),
                            move_from_joint=float(np.median(moves))))
        for j,k in enumerate(PANELS):
            parent=int(floor[joint,j])
            for dim,(d,(rec,e)) in enumerate(zip(DS,x,strict=True)):
                loc=e['loc']
                eligible=(loc[:,0]==joint)
                for iscal in (0,1):
                    ix=np.flatnonzero(eligible&(loc[:,3]==iscal))
                    phase='cal' if iscal else 'test'
                    key=dict(**prefix,rule=rule,panel=k,dataset=d,phase=phase)
                    require(len(ix)==sel[joint,dim,1-iscal],'single-image restoration coverage')
                    v=e['individual'][ix]
                    local=v[:,6+j].astype(int)
                    other=int(np.delete(rate[joint,:,j],dim).min())
                    combined=np.minimum(local,other)
                    valid=(v[:,4+j]>0)&np.delete(a[joint,:,4+j],dim).all()
                    up=pp.POPCOUNT[~e['bits'][joint,j]&e['individual_bits'][ix,j]].sum(1).astype(int)
                    lost=pp.POPCOUNT[e['bits'][joint,j]&~e['individual_bits'][ix,j]].sum(1).astype(int)
                    require(np.array_equal(up-lost,local-rate[joint,dim,j]),'restoration paired moves')
                    def boundary(array,fn):
                        return int(fn(array))if len(array)else ''
                    rows['restored'].append(dict(key,parent=parent,parent_obs=int(obs[joint,j]),
                        switches=len(ix),changed_raw=int(loc[ix,4].sum()),changed_bits=int(((up+lost)>0).sum()),
                        higher=int((combined>parent).sum()),lower=int((combined<parent).sum()),
                        minimum=boundary(combined,min),maximum=boundary(combined,max),
                        observed=int(valid.sum()),over=int((combined>1000).sum()),
                        valid_over=int((valid&(combined>1000)).sum()),
                        break_majority=int(((combined<=1000)&(parent>1000)).sum()),
                        recover_majority=int(((combined>1000)&(parent<=1000)).sum()),
                        local_before=int(rate[joint,dim,j]),local_min=boundary(local,min),local_max=boundary(local,max),
                        max_gain=boundary(up,max),max_loss=boundary(lost,max)))
                    for col in np.flatnonzero(((combined>1000)!=(parent>1000))|(valid!=bool(obs[joint,j]))):
                        item=int(ix[col])
                        _,slot,row,_,change=loc[item]
                        rows['flips'].append(dict(key,slot=int(slot),category=rec['products'][int(slot)]['category'],
                            image=int(row),parent_index=joint,restore_index=item,changed=int(change),
                            before=parent,after=int(combined[col]),observed_before=int(obs[joint,j]),
                            observed_after=int(valid[col]),local_before=int(rate[joint,dim,j]),local_after=int(local[col]),
                            up=int(up[col]),lost=int(lost[col])))
    return rows


def publish(verify):
    q.ix.install()
    q.u.verify_archive()
    stamp=r.check()
    src=dict(protocol=stamp,program=hashfile(Path(__file__)),read=hashfile(Path(pp.__file__)))
    for d in DS:src[d]=hashfile(q.run_dir(q.TAG+'-'+d)/'accepted.json')
    rows=defaultdict(list)
    overlaps=0
    for g in range(len(CONTEXTS)):
        x=load_context(g,stamp)
        overlap=x[0][0]['prior']
        require(all(v['prior']==overlap for v,_ in x),'cross-dataset alignment')
        overlaps+=len(overlap)
        for key,values in one_context(g,x).items():rows[key].extend(values)
        print('P60',g,{k:len(v)for k,v in rows.items()},flush=True)
    sizes={k:len(v)for k,v in rows.items()}
    require(sizes['observed']==8*44 and sizes['permuted']==8*14*127*6 and overlaps==62 and
            sizes['restored']==8*14*2*3*2 and sizes['matched']==8*14*3*2*2*4,'all cells')
    files={}
    for k,v in rows.items():pp.public(ROOT_OUT,k,v,verify,files,part=4000)
    report=dict(inputs=src,tables=files,sizes=sizes,overlap=overlaps,
                events=sum(rec['switches'] for rec in rows['restored'] if rec['panel']=='public'))
    q.draw.fixed(ROOT/'summary.json',dict(stamp=digest(report),report=report),verify)
    print('accepted P60',verify,digest(report),report['sizes'],report['events'])


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    publish(args.verify)
