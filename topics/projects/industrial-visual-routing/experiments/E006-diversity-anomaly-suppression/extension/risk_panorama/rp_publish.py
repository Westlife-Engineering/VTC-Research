"""P27. Full signal, direction, control and threshold inventories from accepted panels."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import time
import numpy as np
from rp_summary import (c, checked_csv, csv_rows, BUNDLE, MAIN, PANEL, OUT, DS, V, M, K,
                        DIRECTIONS, RISKS, REF, inventory, formula, read, install, require,
                        load, record, hashfile)
from rp_data import hf

DEST=OUT/'panorama'
NR=len(RISKS)
ND=len(DIRECTIONS)
NP=len(PANEL)
FORWARD=ND//2
KEY=PANEL.index(MAIN)
RAW=PANEL.index('raw')
TRACK=('raw','all12','spare','iso','omit27','all12_omit','spare_iso_omit','host21')


def panel(signal,direction,stamp):
    parent=inventory(stamp)
    meta=load(BUNDLE/'accepted.json')
    require(meta['spec']==formula(stamp),'panel signature')
    products={d:tuple(hf.load_products(d,hf.ARMS)[0]) for d in (V,M)}
    cat=[d+'_'+k for d in (V,M)for k in products[d]]
    names={'control':REF,'histogram':tuple(range(25)),'rules':tuple(range(13)),
           'retained':tuple(range(28)),'failed_omit':cat}
    sums={k:np.zeros((2,len(w)),np.int64)for k,w in names.items()}
    by={k:np.empty((NR,ND,NP),dtype=dtype) for k,dtype in
             (('counts',np.int32),('runs',np.int32),('longest',np.int32),('width',np.float64))}
    extra=[]
    sources=[]
    pieces=0
    start=time.time()
    for i,k in enumerate(RISKS):
        f=read(k,meta)
        size=int(signal[i]['shared'])
        require(k==signal[i]['arm'] and size==len(f['axis'])and f['counts'].shape==(ND,NP),'labels')
        for m,v in by.items():
            v[i]=f[m]
        n=f['counts'][:,RAW]
        require(np.array_equal(f['histogram'][:,-1],n) and
                np.array_equal(f['rules'].sum(1),n) and np.array_equal(f['retained'].sum(1),n)
                and np.all(f['histogram'].sum(1)==size)and
                np.array_equal(f['failed_omit'].sum(1),f['retained']@np.arange(27,-1,-1)),'histograms')
        for m,v in sums.items():
            v+=f[m].reshape(2,FORWARD,-1).sum(1)
        segments=f['segments']
        pieces+=len(segments)
        sources.append(dict(signal=k,first=signal[i]['first'],states=size,parts=len(segments),
              input_sha256=parent['signals'][k],panel_sha256=meta['files'][k]))
        for seg in segments[np.isin(segments[:,1],[PANEL.index('omit27'),PANEL.index('all12_omit'),KEY])]:
            extra.append(record(k,direction,f['axis'],seg))
        if i%300==0:
            print(i,k,pieces,round(time.time()-start,1),flush=True)
    require(pieces==meta['segments']==by['runs'].sum() and
            all(v==parent['stats'][k] for k,v in zip(PANEL[:-1],by['counts'].sum((0,1))[:-1],strict=True)),
            'panel totals')
    for i,s in enumerate(signal):
        if s['first']!=s['arm']:
            other=RISKS.index(s['first'])
            require(all(np.array_equal(x[i],x[other])for x in by.values()),'identical signal decisions')
    return by,names,sums,sources,extra


def individual(info,by,arms=False):
    output=[]
    for i,row in enumerate(info):
        if arms:
            item={k:row[k]for k in ('row','arm','origin','low','high','changes','p23')}
            weights={k:f[:,i] for k,f in by.items()}
        else:
            item={k:row[k] for k in ('index','arm','first','family','field','level','value','threshold',
                    'previous','focus','dev_auroc','dev_ap','shared')}
            weights={k:f[i]for k,f in by.items()}
        counts=weights['counts']
        for label,values in (('states',counts.sum(0)),('lines',(counts>0).sum(0)),
                             ('intervals',weights['runs'].sum(0)),('longest',weights['longest'].max(0)),
                             ('widest',weights['width'].max(0))):
            for rule,value in zip(PANEL,values,strict=True):
                item[rule+'_'+label]=value
        if not arms:
            for rule,rev in zip(PANEL,counts[FORWARD:].sum(0),strict=True):
                item[rule+'_reverse']=rev
        output.append(item)
    return output


def population(info,direction,by):
    keys={('all','labels'):np.ones(NR,bool),
          ('all','first'):np.array([v['arm']==v['first']for v in info]),
          ('subset','P26'):np.array([bool(v['previous'])for v in info]),
          ('subset','P9_focus'):np.array([int(v['focus'])==1 for v in info]),
          ('subset','P9_dev'):np.array([v['arm']in ('MS0739','MS0740')for v in info])}
    for d in ('family','field'):
        for k in dict.fromkeys(v[d]for v in info):
            keys[d,k]=np.array([v[d]==k for v in info])
    sizes=np.array([int(v['shared'])for v in info])
    require(keys['all','first'].sum()==1409 and len(direction)==ND,'distinct inputs')
    hosts=np.arange(ND)
    rows=[]
    for (dim,key),mask in keys.items():
        for mode,j in (('all',hosts),('forward',hosts[:FORWARD]),('reverse',hosts[FORWARD:])):
            w=mask.nonzero()[0]
            indices=np.ix_(w,j)
            n=by['counts'][indices]
            seen=n>0
            lines=seen.sum((0,1))
            total=n.sum((0,1))
            highest=n.max((0,1))
            distinct=seen.any(1).sum(0)
            dirs=seen.any(0)
            stats={'intervals':by['runs'][indices].sum((0,1)),
                   'longest':by['longest'][indices].max((0,1)),
                   'widest':by['width'][indices].max((0,1))}
            for b,rule in enumerate(PANEL):
                pos=j[dirs[:,b]]
                rows.append(dict(group=dim,name=key,origin=mode,rule=rule,signals=len(w),directions=len(j),
                  possible_lines=len(w)*len(j),possible_states=sizes[w].sum()*len(j),
                  active_signals=distinct[b],active_directions=len(pos),
                  low=len(set(direction[y]['low'] for y in pos)),high=len(set(direction[y]['high'] for y in pos)),
                  active_pairs=len(set(pos%FORWARD)),lines=lines[b],states=total[b],most_states=highest[b],
                  **{k:x[b]for k,x in stats.items()}))
    return rows


def endpoints(directions,by):
    records=[]
    for attr in ('low','high','low_family','high_family','changes'):
        groups=defaultdict(list)
        for j,spec in enumerate(directions):
            groups[spec[attr]or 'unassigned'].append(j)
        for tag,indices in groups.items():
            for name,first,last in (('forward',0,FORWARD),('reverse',FORWARD,ND)):
                pos=[j for j in indices if first<=j<last]
                if not pos:
                    continue
                n=by['counts'][:,pos]
                for k in TRACK:
                    j=PANEL.index(k)
                    rows=n[:,:,j]
                    keep=rows>0
                    records.append(dict(axis=attr,item=tag,origin=name,rule=k,directions=len(pos),
                       active_directions=keep.any(0).sum(),active_signals=keep.any(1).sum(),
                       lines=keep.sum(),intervals=by['runs'][:,pos,j].sum(),states=rows.sum()))
    return records


def split_hist(names,sums):
    out=[]
    for k in names:
        for j,u in enumerate(names[k]):
            out.append(dict(metric=k,item=u,forward=sums[k][0,j],reverse=sums[k][1,j],total=sums[k][:,j].sum()))
    return out


def run(verify):
    install()
    stamp=c.check()
    info=csv_rows(OUT/'signals.csv')
    directions=csv_rows(OUT/'directions.csv')
    require(tuple(int(r['index'])for r in directions)==DIRECTIONS,'direction order')
    by,names,sums,sources,extra=panel(info,directions,stamp)
    def save(k,rows):
        rec=checked_csv(DEST/(k+'.csv'),rows,verify)
        require(rec['bytes']<4900000,'oversize '+k)
        print(k,rec,flush=True)
    save('sources',sources)
    save('signals',individual(info,by))
    save('directions',individual(directions,by,True))
    save('populations',population(info,directions,by))
    save('endpoints',endpoints(directions,by))
    save('histograms',split_hist(names,sums))
    save('omission_intervals',extra)
    matches=[v for v in extra if v['rule']==MAIN]
    checked_csv(OUT/'segments/complete.csv',matches,True)
    require(stamp==c.check(),'P27 seal intact')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--verify',action='store_true')
    run(p.parse_args().verify)
