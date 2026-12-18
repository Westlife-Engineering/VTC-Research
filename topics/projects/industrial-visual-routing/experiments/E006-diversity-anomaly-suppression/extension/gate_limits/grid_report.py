"""Public edge tables, curves and subgroups, from all verified P23 grid pieces."""
import argparse
from collections import Counter
import numpy as np
import witness_run as w
from witness_run import (KEYS,BASE,ROOT,SIGNALS,REF,piece,scan,run_dir,source,g,require,
                         hashfile,csv_rows,s,install)
from pathlib import Path
from limit_screen import write,string,FULL,COUNT,pop

METHOD=('signal','family','n_changed','axis','low','high','arm')
REQUIREMENTS=('AP192','previous','expanded')


def parts(rows):
    groups={'all':rows}
    for k in ('signal','family','n_changed','axis'):
        for a in sorted({str(v[k]) for v in rows}):
            groups[k+'='+a]=[v for v in rows if str(v[k])==a]
    for h,subset in groups.items():
        for panel in REQUIREMENTS:
            name=panel+'_'
            passed=[r for r in subset if int(r[name+'states'])]
            yield dict(group=h,panel=panel,lines=len(subset),active=len(passed),pairs=len({r['arm'] for r in passed}),
                    intervals=sum(int(r[name+'ranges']) for r in passed),
                    states=sum(int(r[name+'states']) for r in passed),
                    sync=sum(int(r[name+'sync']) for r in passed),
                    independent=sum(int(r[name+'independent']) for r in passed),
                    iso=sum(int(r[name+'iso']) for r in passed),
                    max_width=max((float(r[name+'max_width']) for r in passed),default=0.))


def extract(k,a,b,ref,z):
    root,rec=piece(k,a,ref)
    result={}
    for n,sha in rec['files'].items():
        if n in ('joint','VisA','MVTec','KSDD2'):
            require(hashfile(root/(n+'.npy'))==sha,'grid mask signature')
        else:
            require(hashfile(root/(n+'.csv'))==sha,'public source signature')
            result[n]=csv_rows(root/(n+'.csv'))
    masks=np.load(root/'joint.npy',allow_pickle=False,mmap_mode='r')
    require(masks.shape==(b-a,len(z)),'mask dimensions')
    lines=[]
    pair_counts=np.zeros((b-a,len(REF)),np.int32)
    hit=np.zeros((b-a,len(REF)),bool)
    nbits=8
    for start in range(0,len(REF),nbits):
        ids=np.arange(start,start+nbits)
        v=((masks>>start)&255).astype(np.uint8)
        for offset,j in enumerate(ids):
            pair_counts[:,j]=np.count_nonzero(v & (1<<offset),axis=1)
        hit[:,ids]=pair_counts[:,ids]>0
    at=np.searchsorted(z,2.)
    mask2=pop(masks[:,at])
    for j,r in enumerate(result['summary']):
        key=r['arm']
        q=g.PROBES[key]
        require(key==KEYS[a+j] and k==r['signal'] and q['group']==r['group'],'path')
        tag=q['changes'] or q['group']
        lines.append(dict(**r,family=q['group'],n_changed=q['n_changed'] or 'other',axis=tag,
            low=q['low'],high=q['high'],wins_at_two=int(mask2[j]),mask_at_two=string(masks[j,at]),
            each_ever=int(hit[j].sum())))
    return lines,result.get('intervals',[]),result.get('frontier',[]),pair_counts,rec


def publish(verify):
    sign=source()
    allrows=[]
    files={}
    diagnostics=[]
    gaps=[]
    axes=[]
    series=[]
    for k in SIGNALS:
        z=np.load(BASE/k/'right.npy',allow_pickle=False)
        require(hashfile(BASE/k/'right.npy')==sign['axes'][k],'axis changed')
        count=[]
        rows=[]
        periods=[]
        for a,b in scan.chunks():
            result,ranges,front,table,rec=extract(k,a,b,sign,z)
            rows.extend(result)
            periods.extend(ranges)
            count.append(table)
            gaps.extend(front)
            diagnostics.append(dict(signal=k,begin=a,end=b,native=hashfile(
                run_dir(scan.tag(k))/'pieces'/f'{a:05d}'/'accepted.json'),
                screen=sign['pieces'][k][str(a)],states=rec['states'],ties=rec['tests'],
                corrected=rec['changed'],max_wins=rec['peak'],passing=rec['selected']))
        allrows.extend(rows)
        files[k]=write(k,rows,verify)
        files['intervals_'+k]=write('intervals_'+k,periods,verify)
        x=np.concatenate(count)
        require(x.shape==(len(KEYS),24),'coverage')
        for j,ref in enumerate(REF):
            axes.append(dict(signal=k,control=ref,total=x.shape[0]*len(z),
                        winning_states=int(x[:,j].sum()),winning_lines=int((x[:,j]>0).sum()),
                        at_two=sum(r['mask_at_two'][j]=='1' for r in rows)))
        files['opponents_'+k]=write('opponents_'+k,[dict(arm=a,**dict(zip(REF,c,strict=True)))
                                  for a,c in zip(KEYS,x,strict=True)],verify)
        for group,label in [('all',rows),('grid',rows[:8010]),('other',rows[8010:])]:
            for axis in ('D','A','lambda','activation','beta','C','all'):
                leg=[r for r in label if axis=='all' or r['axis']==axis]
                if not leg:
                    continue
                events=[r for r in leg if int(r['expanded_states'])]
                inc=Counter(q['arm'] for q in events)
                reverse=sum(int(g.NAMES.get((r['high'],r['low'])) in inc) for r in events)
                series.append(dict(signal=k,scope=group,axis=axis,lines=len(leg),passing=len(events),
                       states=sum(int(r['expanded_states']) for r in events),both_directions=reverse,
                       at_two=sum(r['wins_at_two']==24 for r in leg),
                       sync=sum(int(r['expanded_sync'])>0 for r in events)))
    for tag,vals in [('slices',diagnostics),('frontier',gaps),('sources',axes),
                     ('families',list(parts(allrows))),('directions',series)]:
        files[tag]=write(tag,vals,verify)
    s.rs.fixed(ROOT/'published.json',dict(files=files,code=hashfile(Path(__file__)),
              reference=hashfile(BASE/'accepted.json')),verify)
    print('summary',len(allrows),sum(v['states'] for v in diagnostics),
         sum(v['ties'] for v in diagnostics),sum(v['corrected'] for v in diagnostics),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    cli=ap.parse_args()
    install()
    publish(cli.verify)
