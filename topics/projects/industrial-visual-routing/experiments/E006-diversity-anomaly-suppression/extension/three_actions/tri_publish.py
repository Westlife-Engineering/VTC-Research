"""P29. Publish all factor levels, route counts and consecutive intervals from the signed panels."""
from argparse import ArgumentParser
from collections import defaultdict
import time
import numpy as np
import tri_data as td
import tri_collect as panel
import tri_identify as ident
import tri_engine as te
from tri_collect import (DS,V,M,K,OUT,ROOT,HERE,NAMES,REF,COUNT,KEYS,FIRST,BASE,PANEL,TRACK,
                         TRIPLES,IDS,install,require,hashfile,load,checked_csv,s)
from tri_data import csv_rows,hf

DEST=OUT/'panorama'
SIDES=td.LABEL
FULL=PANEL.index('spare_iso_omit')
IDX=np.arange(FIRST)
TYPES=('counts','runs','middle','only_three')
ADDED=('over_W2B_all','drop_four')
LEVEL=(*TRACK,*ADDED)
INTEREST=('raw','all12','omit27','spare_iso_omit','drop_both','full_U_W2','full_all','drop_all')
BRIEF=('spare_iso_omit','drop_both','full_U_W2','full_all','drop_U_W2','drop_all')


def fourth():
    proof=load(ROOT/'fourth'/'accepted.json')
    w=proof['design']
    require(proof['stamp']==td.digest(w) and all(v['sha256']==hashfile(OUT/'fourth'/(k+'.csv'))
                    for k,v in w['tables'].items()),'fourth comparator')
    rows=csv_rows(OUT/'fourth/states.csv')
    assert len(rows)==w['states']
    items=defaultdict(list)
    for row in rows:
        items[row['cell']].append((int(row['row'])+SIDES.index(row['side'])*COUNT,
                                  int(row['state']),int(row['over_W2B_all'])))
    return items,w


def unpack(cuts,size,index):
    i,j,a,b=cuts[cuts[:,1]==index].astype(np.int64).T
    length=b+1-a
    cursor=length.cumsum()
    offsets=cursor-length
    return (np.arange(length.sum(),dtype=np.int64)+np.repeat(i*size+a-offsets,length))


def flags(cohort,f,wins):
    g=NAMES.index(cohort.split('-')[0])
    n=len(f['z'])
    a=unpack(f['cuts'],n,FULL)
    i,h=divmod(a,n)
    mask=f['mask']
    code,three=ident.codes((g,mask,f['used'],None),i,h)
    require(np.all((a[1:]>a[:-1])) and (code>=0).all() and
            int(three.sum())==int(f['only_three'][:,FULL].sum()),'three arm verification')
    flags=np.zeros(len(a),np.uint32)
    for t,key in enumerate(TRACK):
        indices=unpack(f['cuts'],n,PANEL.index(key))
        m=np.searchsorted(a,indices)
        require(np.array_equal(a[m],indices),'full subset '+key)
        flags[m]|=np.uint32(1<<t)
    ref=np.array(wins,dtype=np.int64).reshape(-1,3)
    ix=ref[:,0]*n+ref[:,1]
    require(np.array_equal(np.sort(ix),a[(flags&(1<<TRACK.index('full_all')))!=0]),'every fourth candidate')
    m=np.searchsorted(a,ix[ref[:,2]>0])
    flags[m]|=np.uint32(1<<len(TRACK))
    ext=m[(flags[m]&(1<<TRACK.index('drop_all')))!=0]
    flags[ext]|=np.uint32(1<<(len(TRACK)+1))
    flags|=three.astype(np.uint32)<<len(LEVEL)
    return code,flags


def distinct(pack,report,out):
    code,flags=[np.concatenate(x)for x in zip(*pack,strict=True)]
    order=code.argsort(kind='stable')
    code=code[order]
    flags=flags[order]
    hit=np.r_[0,np.flatnonzero(code[1:]!=code[:-1])+1]
    union=np.bitwise_or.reduceat(flags,hit)
    allhit=np.bitwise_and.reduceat(flags,hit)
    real=np.uint32(1<<len(LEVEL))
    require(np.all(((union^allhit)&(real|7))==0),'all W-only decisions constant for equal routes')
    rows=[]
    for t,key in enumerate(LEVEL):
        f=(flags&(1<<t))!=0
        a=(union&(1<<t))!=0
        b=(allhit&(1<<t))!=0
        three=(union&real)!=0
        if key in PANEL:
            require(int(f.sum())==report['columns']['counts'][PANEL.index(key)] and
                   int((f&((flags&real)>0)).sum())==report['columns']['only_three'][PANEL.index(key)],
                   'recovered full census '+key)
        if key in BASE:
            require(int(a.sum())==report['columns']['unique'][BASE.index(key)],'canonical census '+key)
        rows.append(dict(rule=key,states=f.sum(),any_variant=a.sum(),all_variants=b.sum(),
                     three_labels=(f&((flags&real)>0)).sum(),three_any=(a&three).sum(),three_all=(b&three).sum(),
                     other_any=(a&~three).sum(),other_all=(b&~three).sum()))
    out('distinct',rows)
    k=LEVEL.index('over_W2B_all')
    require(rows[k]['states']==out.fourth,'fourth total')
    print('assigned cases',len(flags),len(hit),rows[k:],flush=True)


def spans(key,f):
    axis=f['z']
    for i,_,a,b in f['cuts'][f['cuts'][:,1]==FULL]:
        y,r=divmod(int(i),COUNT)
        low='-inf' if a==0 else axis[a-1]
        high='inf' if b+1==len(axis) else axis[b]
        yield dict(cell=key,row=r,side=SIDES[y],first=a,last=b,states=b-a+1,left=low,right=high,
                   U_first=f['used'][y,a],U_last=f['used'][y,b],H=f['used'][0,0])


def groups(records):
    data=defaultdict(list)
    for n,r in enumerate(records):
        keys=[('all','all'),('design',r['family']),('B',r['B']),('other',r['other_group']),
              ('factor',r['factor'] or 'other'),('mix',int(bool(r['control']))),
              ('coordinates',r['varying'] or 'outside'),('anchor',r['anchor'])]
        for item in keys:
            data[item].append(n)
    return data


def summarize(doc,matrix,dimensions,where):
    z=matrix['counts']
    for j,rule in enumerate(PANEL):
        c=z[:,j]>0
        radius=matrix['only_three'][:,j]>0
        def n(k):
            return len({rec[k]for ok,rec in zip(c,dimensions,strict=True) if ok})
        yield dict(**where,rule=rule,states=z[:,j].sum(),lines_hit=c.sum(),trials_hit=n('row'),
            low=n('low'),upper=n('upper'),other=n('other'),anchors=n('anchor'),
            three_lines_hit=radius.sum(),runs=matrix['runs'][:,j].sum(),
            middle=matrix['middle'][:,j].sum(),only_three=matrix['only_three'][:,j].sum(),
            unique=doc['columns']['unique'][BASE.index(rule)] if rule in BASE and where['side']=='both' else '')


def run(verify):
    install()
    start=time.monotonic()
    doc=panel.check()
    encounter,proof=fourth()
    records=csv_rows(OUT/'trials.csv')
    require([r['row']for r in records]==list(map(str,range(COUNT))) and
            len(LEVEL)<31 and len(PANEL)==37,'roster')
    receipts={}
    def write(k,rows):
        require(k not in receipts,'no duplicate table')
        rec=checked_csv(DEST/(k+'.csv'),rows,verify)
        receipts[k]=rec
        require(rec['bytes']<4900000,k+' oversized')
        print('table',k,len(rows),rec['bytes'],flush=True)
    write.fourth=proof['over_W2B_all']
    common={k:np.zeros((FIRST,len(PANEL)),np.int64)for k in TYPES}
    agg=defaultdict(lambda:np.zeros((2,len(PANEL)),np.int64))
    audit={k:np.zeros((2,n),np.int64) for k,n in [('control',24),('histogram',25),('failed',27)]}
    cells=[]
    blocks=[]
    full=[]
    seq=0
    limit=18000
    seen=0
    for j,key in enumerate(KEYS):
        g,code=key.split('-')
        f=panel.read(key,doc)
        n=len(f['z'])
        seen+=n
        for metric in TYPES:
            old=f[metric]
            common[metric]+=old
            for field,level in [('gate',g),('signal',code)]:
                agg[field,level,metric]+=old.reshape(2,COUNT,-1).sum(1)
        for stat,v in audit.items():
            v+=f[stat].reshape(2,COUNT,-1).sum(1)
        for side,name in enumerate(SIDES):
            use=f['used'][side]
            bins=np.minimum(use,use[0]+use[-1]-use)
            scope=slice(side*COUNT,(side+1)*COUNT)
            cells.append(dict(key=key,side=name,axis=n,H=f['used'][0,0],states=n*COUNT,
                        three_states=(n-2)*f['eligible'][scope].sum(),middle_states=int((bins*20>=f['used'][0,0]).sum())*COUNT,
                        **{q+'_'+k:v for k in TYPES for q,v in zip(PANEL,f[k][scope].sum(0),strict=True)}))
        blocks.append(flags(key,f,encounter.get(key,[])))
        full.extend(spans(key,f))
        while len(full)>=limit:
            seq+=1
            write('complete/part-'+str(seq).zfill(3),full[:limit])
            del full[:limit]
        if (j+1)%15==0:
            print(j+1,len(KEYS),round(time.monotonic()-start,1),flush=True)
    if full:
        seq+=1
        write('complete/part-'+str(seq).zfill(3),full)
    require((len(KEYS)==117 and 2*seen*COUNT==doc['census']['states'])and
          sum(v['rows']for k,v in receipts.items()if k.startswith('complete/'))==doc['columns']['runs'][FULL]
          and all(np.array_equal(common[k].sum(0),doc['columns'][k])for k in TYPES),'totals')
    write('cells',cells)
    distinct(blocks,doc,write)
    del blocks
    summary=[]
    for j,side in enumerate(('both',*SIDES)):
        w=slice(None) if not j else slice(COUNT*(j-1),COUNT*j)
        summary.extend(summarize(doc,{k:v[w] for k,v in common.items()},(records*2)[w],
                         dict(side=side,possible=(2 if not j else 1)*COUNT*seen)))
    write('summary',summary)
    pairs=[]
    for j,side in enumerate(SIDES):
        cols=[]
        for i,r in enumerate(records):
            f=i+COUNT*j
            part=dict(row=i,trial=r['trial'],anchor=r['anchor'],side=side,**dict(zip(PANEL,common['counts'][f],strict=True)),
                **{q+'_'+k:common[k][f,PANEL.index(q)] for k in TYPES[1:] for q in BRIEF})
            cols.append(part)
        write('trials_'+side,cols)
    for (group,level),idx in groups(records).items():
        for y,side in enumerate(SIDES):
            t=np.asarray(idx)+y*COUNT
            vectors={k:v[t].sum(0)for k,v in common.items()}
            pairs.append(dict(group=group,level=level,side=side,trials=len(t),possible=seen*len(t),
                **dict(zip(PANEL,vectors['counts'],strict=True)),
                **{q+'_'+k:vectors[k][PANEL.index(q)] for k in TYPES[1:] for q in INTEREST}))
    write('factors',pairs)
    signals=[]
    for field,level,unit in agg:
        if unit!='counts':
            continue
        for y,side in enumerate(SIDES):
            scope=sum(x['states']for x in cells if x['side']==side and level in x['key'].split('-'))
            signals.append(dict(group=field,level=level,side=side,possible=scope,
                   **{q+'_'+k:v for k in TYPES for q,v in zip(PANEL,agg[field,level,k][y],strict=True)}))
    write('signals',signals)
    failures=[]
    cat=[d+'_'+k for d in (V,M)for k in hf.load_products(d,hf.ARMS)[0]]
    for k,items in [('control',REF),('histogram',range(25)),('failed',cat)]:
        for t,name in enumerate(items):
            x,y=audit[k][:,t]
            failures.append(dict(category=k,item=name,concentrated=x,diffuse=y,total=x+y))
    require(audit['histogram'].sum()==doc['census']['states'] and
           np.array_equal(audit['control'].sum(1),audit['histogram']@np.arange(25)),'baseline histogram')
    write('histograms',failures)
    design=dict(script=hashfile(__file__),panel=hashfile(panel.ROOTDIR/'accepted.json'),
             fourth=hashfile(ROOT/'fourth/accepted.json'),tables=receipts)
    require(panel.check()==doc,'same parent')
    s.rs.fixed(ROOT/'panorama/accepted.json',design,verify)
    print('published',verify,len(receipts),round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    run(cli.parse_args().verify)
