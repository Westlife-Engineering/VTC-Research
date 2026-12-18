"""Exact interval and negative-result tables for the five P25 signal readouts."""
from collections import defaultdict
from types import SimpleNamespace
import numpy as np

POOLS = ('all','lambda','state','joint','old','extended','both_out','low_out','high_out')


def pools(d):
    out = ['all',d['family'],'old' if d['old']>=0 else 'extended']
    low, high = (d[k]<2 or d[k]>8 for k in ('lam_low','lam_high'))
    if low: out.append('low_out')
    if high: out.append('high_out')
    if low and high: out.append('both_out')
    return out


def number(v):
    return float(v) if np.isfinite(v) else ('+inf' if v>0 else '-inf')


def bounds(z,a,b):
    left = z[a-1] if a else -np.inf
    right = z[b]
    return number(left),number(right),number(right-left)


def midpoint(z,a,b):
    l = z[a-1] if a else -np.inf
    r = z[b]
    t = l+(r-l)*.5 if np.isfinite(l) and np.isfinite(r) else (
        0. if not np.isfinite(l) and not np.isfinite(r) else
        r if np.isfinite(r) else np.nextafter(l,np.inf))
    if t<=l: t=r
    assert np.isfinite(t) and l<t<=r
    return float(t),int(np.searchsorted(z,t))


def spans(x,sig,z,q,spec):
    panel = x.h.PANEL
    key = q['line'].astype(np.int64)*x.SIZE+q['state']
    retained = np.zeros(len(key),np.int16)
    held = {}
    for d in (x.V,x.M):
        held[d] = x.hf.pr.rs.ok(q[d+'_held'])
        retained += held[d].sum(1).astype(np.int16)
    x.require(np.array_equal(retained==27,q['diagnoses'][:,panel.index('omit27')-2]),'omit results')
    for i,j,a,b in q['segments']:
        if j<2: continue
        ident = int(i)
        l,r,w = bounds(z,a,b)
        t,k = midpoint(z,a,b)
        row = np.searchsorted(key,ident*x.SIZE+k)
        first = np.searchsorted(key,ident*x.SIZE+a)
        last = np.searchsorted(key,ident*x.SIZE+b,side='right')
        x.require(last-first==b-a+1 and key[row]==ident*x.SIZE+k and
                  q['diagnoses'][first:last,j-2].all(),'P25 segments and midpoints')
        rec = dict(signal=sig,pair=ident,condition=panel[j],first=a,last=b,
                   left_open=l,right_closed=r,width=w,t=t,state=k,states=b-a+1,
                   pass_products=retained[row],min_products=retained[first:last].min(),
                   max_products=retained[first:last].max(),rules=int(q['rule'][row]).bit_count())
        for d in x.DS:
            for name,value in zip(('micro','fp','tp'),q[d+'_counts'][row,:3],strict=True):
                rec[d+'_'+name]=int(value)
            for name,value in zip(('auroc','ap','micro05'),q[d+'_rank'][row,:3],strict=True):
                rec[d+'_'+name]=float(value)
            if d!=x.K:
                rec[d+'_omitted_failed'] = ' '.join(np.array(spec[d]['cats'])[~held[d][row]])
        yield rec


def lines(x,z,q,sig,descriptions):
    for i,d in enumerate(descriptions):
        rec = dict(signal=sig,pair=i)
        rec.update(zip(x.h.AUX,q['summary'][i],strict=True))
        for j,condition in enumerate(x.h.PANEL):
            rec[condition]=int(q['counts'][i,j])
            rec[condition+'_segments']=int(q['runs'][i,j])
            rec[condition+'_width']=number(q['width'][i,j])
        rec.update({'vs_'+k:int(v) for k,v in zip(x.REF,q['control'][i],strict=True)})
        rec['raw_reverse']=int(q['counts'][d['reverse'],2])
        yield rec


def rankkey(row):
    return (-float(row['width']),row['pair'],int(row['first']))


def choose(records,descriptions):
    """One midpoint per predeclared category and signal, ties resolved by endpoint order."""
    selected = {}
    for pool,condition in [('all','raw'),('lambda','raw'),('lambda','omit27'),('all','omit27'),
                           ('both_out','raw'),('all','spare_iso_omit')]:
        sub = (r for r in records if r['condition']==condition and pool in pools(descriptions[r['pair']]))
        best = min(sub,key=rankkey,default=None)
        if best:
            pos = best['pair'],best['state']
            selected.setdefault(pos,(best,[]))[1].append(pool+'_'+condition)
    return selected.values()


def publish(scope,root,verify):
    x = SimpleNamespace(**scope)
    proof = x.validate(root)
    panels = x.h.PANEL
    tables = {}
    def emit(name,rows):
        if rows:
            tables[name] = x.checked_csv(x.OUT/(name+'.csv'),rows,verify)
    desc = [x.describe(i) for i in range(len(x.PAIRS))]
    emit('directions',desc)
    groups = defaultdict(list)
    for j,d in enumerate(desc):
        for key in pools(d):groups['pool',key].append(j)
        for tag in ('lam_low','lam_high','mode_low','mode_high','way'):
            groups[tag,d[tag]].append(j)
        groups['state_pair',d['mode_low']+'_'+d['mode_high']].append(j)
        groups['dose_pair',(d['lam_low'],d['lam_high'])].append(j)
    reps, summary, products, totals, pair_sets = [],[],[],defaultdict(int),defaultdict(set)
    for sig in x.SIGNALS:
        z,q = x.read(sig,proof)
        x.require(q['counts'].shape==(len(desc),len(panels)),'P25 lines')
        emit('lines_'+sig,list(lines(x,z,q,sig,desc)))
        records = list(spans(x,sig,z,q,proof['meta']))
        for start in range(0,len(records),5000):
            emit('intervals_'+sig+f'_{1+start//5000:03d}',records[start:start+5000])
        for r,uses in choose(records,desc):
            d = desc[r['pair']]
            reps.append(dict(code=f"RSW{len(reps)+1:02d}",signal=sig,low=d['low'],high=d['high'],
                             t=r['t'],uses=' '.join(uses),**{k:v for k,v in r.items()if k not in ('signal','t')}))
        for (family,value),indices in groups.items():
            arr = np.array(indices)
            tally = q['counts'][arr]
            stats = {'signal':sig,'family':family,'value':str(value),
                     'lines':len(arr),'positions':len(arr)*x.SIZE}
            for j,name in enumerate(panels):
                hit = tally[:,j]>0
                keep = arr[hit]
                stats[name]=int(tally[:,j].sum())
                stats[name+'_lines']=int(hit.sum())
                stats[name+'_segments']=int(q['runs'][arr,j].sum())
                stats[name+'_width']=number(q['width'][arr,j].max())
                if family=='pool' and value=='all':
                    totals[name]+=stats[name]
                    pair_sets[name].update(keep.tolist())
            summary.append(stats)
        for d in (x.V,x.M):
            held = q[d+'_held']
            passed = x.hf.pr.rs.ok(held)
            for j,cat in enumerate(proof['meta'][d]['cats']):
                c = held[:,j,:]
                products.append(dict(signal=sig,dataset=d,product=cat,passed=int(passed[:,j].sum()),
                  positions=len(c),micro_failure=int((c[:,0]<=0).sum()),fp_failure=int((c[:,1]<0).sum()),
                  auc_failure=int((c[:,2]<-x.TOL).sum())))
        print(sig,len(records),q['counts'].sum(0),flush=True)
    x.require(len(reps)<=30 and reps and all(totals[k]==proof['stats'][k]for k in panels if k in proof['stats']),
              'all P25 totals')
    emit('panels',summary)
    emit('products',products)
    emit('representatives',reps)
    all_rows = []
    for name in panels:
        hits = pair_sets[name]
        row = dict(condition=name,pairs=len(hits),both_directions=sum(desc[j]['reverse']in hits for j in hits),
                   positions=totals[name])
        for suffix in ('lines','segments','width'):
            v=[float(r[name+'_'+suffix]) for r in summary if r['family']=='pool' and r['value']=='all']
            row[suffix]=number(max(v))if suffix=='width' else int(sum(v))
        all_rows.append(row)
    emit('totals',all_rows)
    info = dict(stamp=proof['stamp'],source=x.hashfile(x.ROOT/'accepted.json'),tables=tables)
    x.s.rs.fixed(x.ROOT/'summary.json',info,verify)
    print('P25 switch report',verify,len(reps),x.digest(info),all_rows[2])
