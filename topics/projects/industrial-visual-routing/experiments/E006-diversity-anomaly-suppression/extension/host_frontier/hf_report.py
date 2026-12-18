"""P26. Reassemble every control bit and each joint interval on its original risk axis."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
import multiprocessing as mp
import time
import numpy as np
import hf_compute as hc
from hf_compute import (hf,co,DS,SIGNALS,ARMS,PAIRS,install,hashfile,load,digest,run_dir,
       require,checked_csv,s,p,pr,scan,ROOT,OUT,HERE,LOCK,R,CHUNKS,REF)
from hf_inputs import ev,g,V,M,K,csv_rows,TOL,DEN
from common6 import put

PANEL=('AP192','previous',*co.FILTERS,'retain26','all12_26','spare_26','spare_iso_26')
AUX=('max_wins','at_max','retain_max','retain_min','rules_max','rules_min')
PRODUCTS=('VisA','MVTec')
BUNDLE=ROOT/'panels'
CTX=None
SIZE=16400


def signed(sig,mark):
    base=run_dir(hc.name(sig))
    h=load(base/'accepted.json')
    require(h['run']==base.name and h['stamp']==mark and h['axes']==hashfile(base/'axes.npz')
        and h['config']==hashfile(base/'config.json') and h['controls']==list(REF)and
        h['gate']==sig and h['states']==len(PAIRS)*SIZE and len(h['pieces'])==len(CHUNKS),'signal receipt')
    for k,item in h['tables'].items():
        require(hashfile(OUT/(k+'.csv'))==item['sha256'],'index signature')
    with np.load(base/'axes.npz',allow_pickle=False) as f:
        z=f['joint']
        ax={d:f[d]for d in DS}
        fixed={d:f[d+'_static']for d in DS}
    ix={d:np.searchsorted(ax[d],z)for d in DS}
    require(len(z)==SIZE and np.array_equal(np.unique(np.concatenate(list(ax.values()))),z)and
            np.isposinf(z[-1]),'shared axis')
    return base,h,z,ix,fixed


def verified(base,h,sig,a,b):
    sub=base/'pieces'/f'{a:05d}'
    record=sub/'accepted.json'
    require(h['pieces'][str(a)]==hashfile(record),'missing or changed piece')
    q=load(record)
    target=sub/'states.npz'
    require(q['signal']==sig and q['stamp']==h['stamp']and q['first']==a and q['stop']==b and
          hashfile(target)==q['sha256']and q['bytes']==target.stat().st_size,'piece signature')
    return q,np.load(target,allow_pickle=False)


def segments(where,starts,size):
    # Translate a run-length encoding into [start,stop) in flattened state order.
    n=where.shape[1]
    rows=starts//size
    first=starts%size==0
    end=np.r_[first[1:],True]
    prev=np.vstack([np.zeros(n,bool),where[:-1]])
    following=np.vstack([where[1:],np.zeros(n,bool)])
    j,a=np.where((where&(first[:,None]|~prev)).T)
    k,b=np.where((where&(end[:,None]|~following)).T)
    right=np.r_[starts[1:],(rows[-1]+1)*size]
    lo,hi=starts[a]%size,(right[b]-1)%size
    require(np.array_equal(j,k)and np.array_equal(rows[a],rows[b])and np.all(hi>=lo),'paired spans')
    return np.column_stack((rows[a],j,lo,hi)).astype(np.int32)


def raw_segments(index,state,checks):
    if not len(state):
        return np.empty((0,4),np.int32)
    key=index.astype(np.int64)*SIZE+state
    require(np.all(np.diff(key)>0),'sort raw wins')
    gap=np.diff(key)!=1
    gap|=np.diff(index)!=0
    left=checks.copy()
    right=checks.copy()
    left[1:]&=(~checks[:-1]|gap[:,None])
    right[:-1]&=(~checks[1:]|gap[:,None])
    j,a=np.where(left.T)
    k,b=np.where(right.T)
    require(np.array_equal(j,k)and np.array_equal(index[a],index[b])and np.all(b>=a),'success spans')
    return np.column_stack((index[a],j+2,state[a],state[b])).astype(np.int32)


def read_raw(f,ix,starts,panel):
    line=f['line'].astype(np.int32)
    state=f['state'].astype(np.int32)
    pos=line*SIZE+state
    at=np.searchsorted(starts,pos,side='right')-1
    require(np.all(panel[at,3]==ev.FULL),'winner labels')
    flags=panel[at,2]
    rules=ev.pop(flags)
    step=f['diagnoses']
    require(step.shape==(len(line),len(co.FILTERS))and step[:,0].all()and
            np.array_equal(step[:,1],rules==12),'robust tests')
    q=dict(line=line,state=state,rule=flags)
    retained=[]
    for d in DS:
        take=ix[d][state]
        if len(line):
            q[d+'_counts']=f[d+'_counts'][line,take]
            q[d+'_rank']=f[d+'_rank'][line,take]
        else:
            q[d+'_counts']=np.empty((0,len(co.DESCRIPTION)),np.int16)
            q[d+'_rank']=np.empty((0,len(co.RANKS)),np.float64)
        if d!=K:
            held=f[d+'_held']
            n=f[d+'_retained']
            require(np.array_equal(n,pr.rs.ok(held).sum(1)),'omission mask')
            q[d+'_held']=held
            retained.append(n)
    omit=sum(retained)
    require(np.array_equal(step[:,4],omit==27),'27 products')
    focus=omit>=26
    q['diagnoses']=np.column_stack((step,focus,step[:,1]&focus,step[:,2]&focus,step[:,7]&focus))
    return q,rules,omit


def compact(f,n,ix):
    starts=f['joint_first'].astype(np.int64)
    panel=f['joint_values']
    length=np.diff(starts,append=n*SIZE)
    loc=np.flatnonzero(starts%SIZE==0)
    require(np.all(length>0)and np.array_equal(starts[loc],np.arange(n)*SIZE),'start order')
    raw=panel[:,3]
    counts=ev.pop(raw)
    complete=np.column_stack([(raw&bit)==bit for bit in ev.GROUPS.values()])
    require(np.array_equal((panel[:,:3]&1)>0,complete),'raw masks')
    control=np.add.reduceat(((raw[:,None]&ev.BITS)>0)*length[:,None],loc,axis=0)
    scalar=starts//SIZE
    sizes=np.bincount(25*scalar+counts,weights=length,minlength=25*n).reshape(n,25).astype(np.int32)
    require(np.all(sizes.sum(1)==SIZE) and np.array_equal(control.sum(1),sizes@np.arange(25)),'opponent totals')
    top=np.maximum.reduceat(counts,loc)
    q,rules,omit=read_raw(f,ix,starts,panel)
    line=q['line']
    active=np.bincount(line,minlength=n)>0
    require(np.array_equal(np.bincount(line,minlength=n),sizes[:,24]),'every success present')
    def limit(v):
        best=np.full(n,-1,np.int32)
        worst=np.full(n,100,np.int32)
        np.maximum.at(best,line,v)
        np.minimum.at(worst,line,v)
        worst[~active]=-1
        return best,worst
    extra=np.column_stack((top,sizes[np.arange(n),top],*limit(omit),*limit(rules)))
    cuts=np.vstack((segments(complete[:,:2],starts,SIZE),raw_segments(line,q['state'],q['diagnoses'])))
    sums=np.zeros((n,len(PANEL)),np.int32)
    runs=np.zeros_like(sums)
    np.add.at(sums,(cuts[:,0],cuts[:,1]),cuts[:,3]-cuts[:,2]+1)
    np.add.at(runs,(cuts[:,0],cuts[:,1]),1)
    direct=np.add.reduceat(complete*length[:,None],loc,axis=0)
    require(np.array_equal(sums[:,:3],direct)and np.array_equal(sums[:,2:].sum(0),
            q['diagnoses'].sum(0)),'coverage')
    return dict(control=control.astype(np.int32),histogram=sizes,summary=extra,segments=cuts,
           counts=sums,runs=runs,**q)


def part(job):
    sig,a,b=job
    base,h,z,ix,_=CTX[sig]
    rec,fp=verified(base,h,sig,a,b)
    with fp as f:
        record=compact(f,b-a,ix)
    record['line']+=a
    record['segments'][:,0]+=a
    require(all(record['counts'][:,j].sum()==rec['stats'][k] for j,k in enumerate(PANEL)if k in rec['stats']),
            'receipt counts')
    return a,record


def catalog(meta):
    out=[]
    for i,name in enumerate(meta['columns']):
        group=hf.family(name) if name in ARMS else 'external_map'
        out.append(dict(index=i,arm=name,family=group,control=REF.index(name) if name in REF else ''))
    return out


def validate_spans(z,cuts,sums):
    # sort lexicographically by id, condition, first state
    cuts=cuts[np.lexsort((cuts[:,2],cuts[:,1],cuts[:,0]))]
    i,j,a,b=cuts.T
    require(np.all((a>=0)&(b<SIZE)&(b>=a))and np.all((i[1:]!=i[:-1])|(j[1:]!=j[:-1])|
        (b[:-1]+1<a[1:])),'maximal spans')
    require(np.all((j<2)|((a>0)&(b<SIZE-1))),'24 static end')
    # Widths in native signal units. Include exact state length independently.
    left=np.r_[-np.inf,z][a]
    right=z[b]
    width=right-left
    require(np.all(width>0),'right-closed')
    longest=np.zeros_like(sums,dtype=float)
    np.maximum.at(longest,(i,j),width)
    return cuts,longest


def join(sig,pool,verify,root=BUNDLE):
    base,h,z,ix,stat=CTX[sig]
    jobs=[(sig,a,b)for a,b in CHUNKS]
    pieces=list(pool.imap(part,jobs,chunksize=1))
    require([a for a,f in pieces]==[a for a,b in CHUNKS],'shard order')
    arrays={k:np.concatenate([f[k]for a,f in pieces])for k in pieces[0][1]}
    arrays['segments'],arrays['width']=validate_spans(z,arrays['segments'],arrays['counts'])
    require(np.array_equal(arrays['counts'][:,2],arrays['histogram'][:,24]),'joint identity')
    proof=p.compress(root/(sig+'.npz'),arrays,verify)
    print(sig,len(arrays['line']),len(arrays['segments']),proof,flush=True)
    return proof


def extract(workers,verify):
    global CTX
    mark=hc.check()
    CTX={sig:signed(sig,mark)for sig in SIGNALS}
    start=time.time()
    with mp.get_context('fork').Pool(workers)as pool:
        hashes={sig:join(sig,pool,verify) for sig in SIGNALS}
    require(hc.check()==mark,'input freeze')
    info=dict(stamp=mark,source=hashfile(HERE/'hf_report.py'),tables=hashes,
       reference=list(REF),conditions=list(PANEL),summary=list(AUX),
       parents={sig:hashfile(CTX[sig][0]/'accepted.json')for sig in SIGNALS})
    s.rs.fixed(BUNDLE/'accepted.json',info,verify)
    print(round(time.time()-start,2),'s',verify)


def read(mark,sig):
    base,h,z,ix,stat=signed(sig,mark)
    rec=load(BUNDLE/'accepted.json')
    path=BUNDLE/(sig+'.npz')
    require(rec['stamp']==mark and rec['parents'][sig]==hashfile(base/'accepted.json') and
        rec['source']==hashfile(HERE/'hf_report.py') and rec['tables'][sig]==hashfile(path),'compact receipt')
    with np.load(path,allow_pickle=False)as f:
        arrays={k:f[k]for k in f.files}
    return (base,h,z,ix,stat),arrays


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    install()
    extract(args.workers,args.verify)
