"""P29b: compare assigned levels, their reversals and all 27 midpoint policies on identical draws."""
from argparse import ArgumentParser
import numpy as np

from ll_run import (ROOT,OUT,DS,V,M,K,REF,ROLES,REPS,RAW,METRICS,ts,tri,p,s,run_dir,source,tag,require,
                    digest,load,hashfile,checked_csv,install,keyset,check,inputs,reconcile,csv_rows,cohort)
import tri_stats as base
from tri_stats import cp

FOLDER=ROOT/'paired'
QUALITY=tri.freq.QUALITY
FLAGS=tri.freq.FLAGS
KEYS=('micro_tp','fp','tp','auc','ap','micro05','raw','stable','spare','iso','omit','full',
      'AP192','best21','best24')


def signed(d,names,stamp):
    path=run_dir(source(d))
    meta=load(path/'accepted.json')
    require(meta['stamp']==stamp and meta['columns']==list(names) and meta['run']==path.name
            and meta['dataset']==d and meta['config']==hashfile(path/'config.json')
            and meta['archive']==hashfile(path/'readout.npz'),'source '+d)
    v,bycat,cats=s.rs.read_draws(tag(d),d,names,stamp,[source(d)])
    with np.load(path/'readout.npz',allow_pickle=False)as f:
        x={k:f[k]for k in f.files if k!='cal'}
    test=cohort(d,'test')[1]
    require(cats==meta['products'] and keyset(test)==meta['test'] and
            np.array_equal(x['products'],np.stack([bycat[k]for k in RAW],axis=1)),'paired sources')
    prod=np.asarray([cats.index(a['category'])for a in test])
    x['threshold']=x['cuts'][prod]
    x['alarm']=x['test']>x['threshold']
    with np.load(ROOT/'paths.npz',allow_pickle=False)as f:
        start,stop=np.r_[0,f['stops']][ts.ORDER.index(('test',d)):ts.ORDER.index(('test',d))+2]
        x['route']=f['instructions'][:,start:stop]
    require(x['route'].shape==x['test'].T.shape and all(np.array_equal(v[k][0],x['alarm'][mask].sum(0))
           for k,mask in [('micro_tp',x['labels']==1),('fp',x['labels']==0),('tp',x['labels']>0)]),
           'observed events')
    return x,cats,v


def emit(label,rows,verify,receipts):
    for first in range(0,len(rows),5000):
        dest=label+('' if len(rows)<=5000 else '-%03d'%(1+first//5000))+'.csv'
        receipts[dest]=checked_csv(OUT/'paired'/dest,rows[first:first+5000],verify)


def one(d,items,stamp,verify,receipts):
    rows,cols,names,ix=items
    x,cats,v=signed(d,names,stamp)
    aux=cp.basic(d,names,v)
    mask,beat,fields=base.compare(d,v,ix,x,len(rows))
    require(np.array_equal(x['raw'],aux['point']) and np.array_equal(beat[:,:24].all(1),beat[:,-1])
        and np.array_equal(beat[:,-1,1:].sum(1),aux['best24'][ix['W']]),'unreduced 24 and envelope')
    proof=p.compress(FOLDER/(d+'.npz'),mask,verify)
    quality=[]
    for j,a in enumerate(names):
        entry=dict(column=j,arm=a,**dict(zip(QUALITY,x['quality'][j],strict=True)),
             **{k:int(x[k][j])for k in FLAGS},**{k:int(z[j])for k,z in aux.items()if k!='point'})
        if d!=K:
            entry.update({k:float(z)for k,z in zip(('min_micro','min_fp','min_auc'),
                         x['omissions'][j].min(0),strict=True)})
        quality.append(entry)
    summary,omissions,contrast=[],[],[]
    simple=('W2','W2B','GU','GB','L','U','B')
    for i,row in enumerate(rows):
        w=ix['W'][i]
        point=dict(case=row['case'],**quality[w])
        q=[quality[ix[a][i]]['best24']for a in simple]
        point.update(simpler_max=max(q),beats_simpler_max=int(max(q)<point['best24']),
                     simpler_winners='|'.join(a for a,b in zip(simple,q,strict=True)if b==max(q)))
        for j,name in enumerate(base.CHANNELS):
            point['wins_'+name]=int(beat[i,j,1:].sum())
            if name in ROLES:
                point['over_'+name]=int(beat[i,j,0])
        for j,name in enumerate(base.COMPARE):
            vals=mask['differences'][i,j]
            contrast.append(dict(case=row['case'],target=name,wins=point['wins_'+name],
                           **{k+'_'+s0:value for k,y in zip(METRICS,vals,strict=True)
                              for s0,value in zip(fields[:4],y[:4],strict=True)}))
        if d!=K:
            for cat,(a,b,c)in zip(cats,x['omissions'][w],strict=True):
                omissions.append(dict(case=row['case'],omit=cat,micro=a,fp=b,auc=c))
        summary.append(point)
    for key,records in [('quality',quality),('summary',summary),('contrast',contrast),('omissions',omissions)]:
        emit(d+'/'+key,records,verify,receipts)
    rec=dict(file=proof,readout=hashfile(run_dir(source(d))/'accepted.json'),
             draws=hashfile(run_dir(tag(d))/'accepted.json'),intervals=list(fields))
    print('verified',d,len(summary),len(contrast),flush=True)
    return rec,quality,summary,{k:x[k]for k in (*FLAGS,'quality','omissions')}


def merge(items,parts):
    rows,cols,names,ix=items
    def profile(col):
        out={k:int(all(parts[d][1][col][k]for d in DS))for k in FLAGS}
        for d in DS:
            out.update({d+'_'+k:parts[d][1][col][k]for k in KEYS})
        out['smallest24']=min(out[d+'_best24']for d in DS)
        out['every_majority']=int(out['smallest24']>REPS//2)
        return out
    policies=[dict(**a,**profile(int(a['column'])))for a in csv_rows(OUT/'policies.csv')]
    require(len(policies)==108 and len({(a['cell'],a['pattern'])for a in policies})==108,'midpoint labels')
    overview=[]
    for i,r in enumerate(rows):
        q=dict(**{k:v for k,v in r.items()if k not in ts.PARTS},**profile(ix['W'][i]))
        if r['scope']!='midpoint':
            require(q['full']==int(r['spare_iso_omit'])and q['raw']==int(r['raw']),'signed flags')
        for k in ROLES[1:]:
            j=ix[k][i]
            for field in ('raw','full'):
                q[k+'_'+field]=int(all(parts[d][1][j][field]for d in DS))
            q['over_'+k]=int(all(parts[d][2][i]['over_'+k]for d in DS))
            q[k+'_smallest24']=min(parts[d][1][j]['best24']for d in DS)
            q[k+'_more_everywhere']=int(all(q[d+'_best24']>parts[d][1][j]['best24']for d in DS))
        for d in DS:
            for key in ('simpler_max','beats_simpler_max'):
                q[d+'_'+key]=parts[d][2][i][key]
        q['beats_simpler_all']=int(all(q[d+'_beats_simpler_max'] for d in DS))
        overview.append(q)
    require(sum(r['full']for r in overview[:945])==929,'expected full')
    return overview,policies


def main(verify):
    install()
    stamp=check()
    items=inputs()
    tables={}
    parts={d:one(d,items,stamp,verify,tables) for d in DS}
    reconcile(items,{d:parts[d][3]for d in DS})
    overview,policies=merge(items,parts)
    for key,rows in [('overview',overview),('policies',policies)]:
        emit(key,rows,verify,tables)
    meta=dict(stamp=stamp,code={a:hashfile(a)for a in (__file__,base.__file__,cp.__file__)},
              tables=tables,inputs={d:parts[d][0]for d in DS},channels=list(base.CHANNELS),
              comparisons=list(base.COMPARE),metrics=list(METRICS),events=list(base.TRANSITIONS),replicates=REPS)
    s.rs.fixed(FOLDER/'accepted.json',meta,verify)
    print('accepted',verify,len(overview),sum(a['full']for a in policies),max(a['smallest24']for a in overview))


if __name__=='__main__':
    arg=ArgumentParser()
    arg.add_argument('--verify',action='store_true')
    main(arg.parse_args().verify)
