"""Whole-grid comparisons for 24 fixed controls. Values are counts out of 2,000, never p-values."""
from itertools import islice
import numpy as np
from common6 import require
from analysis6 import checked_csv

DS=('VisA','MVTec','KSDD2')
FIELDS=('best24','best21','AP192','pass_micro','pass_fp','pass_auc','only_fp','single_min')
FLOORS=(0,600,800,900,950,980,990,999,1000,1010,1020,1050,1100,1200,1400,1600,1800)
POPCOUNT=np.unpackbits(np.arange(256,dtype=np.uint8).reshape(-1,1),axis=1).sum(1,dtype=np.uint8)


def verify_counts(counts,against,masks,ap,ksdd=False):
    """Check every stored comparison and bitmap, incl. facets' intersections."""
    n=len(counts)
    require(counts.shape==(n,len(FIELDS)) and against.shape==(n,24) and masks.shape==(n,250),
            'outcome shapes')
    require(against.min()>=0 and against.max()<=2000 and counts.max()<=2000,'draw counts')
    c=counts.astype(np.int32)
    require(np.array_equal(c[:,7],against.min(1))and np.array_equal(c[:,2],against[:,ap])
       and np.all(c[:,0]<=c[:,7]) and np.all(c[:,0]<=c[:,1]) and np.all(c[:,1]<=c[:,2]),'reference sets')
    if ksdd:
        require(np.all(c[:,3:7]==-1),'AP-only facets')
    else:
        require(c.min()>=0 and np.all(c[:,0]<=c[:,3:6].min(1))and
            np.all(c[:,0]+c[:,6]<=np.minimum(c[:,3],c[:,5]))and
            np.all(c[:,6]<=2000-c[:,4]),'joint facets')
    for i in range(0,n,16384):
        q=slice(i,i+16384)
        require(np.array_equal(POPCOUNT[masks[q]].sum(1,dtype=np.uint16),c[q,0]),'joint bit count')


def groups(code):
    """Contiguous groups in a key-sorted array, original order retained among equals."""
    perm=np.argsort(code,kind='stable')
    seq=code[perm]
    for row in np.split(perm,np.flatnonzero(seq[1:]!=seq[:-1])+1):
        if len(row):
            yield int(code[row[0]]),row


def ranges(axis,line,state,points):
    """Find maximal contiguous paths in one axis and direction, never jumping missing states."""
    if not len(points):
        return np.array([],np.int64),np.array([],np.int64)
    cur=points[1:]
    prev=points[:-1]
    gaps=(cur!=prev+1)|(state[cur]!=state[prev]+1)|(axis[prev]!=axis[cur])|(line[prev]!=line[cur])
    cuts=np.flatnonzero(gaps)
    return np.r_[points[0],cur[cuts]],np.r_[prev[cuts],points[-1]]


def ordinal(slots):
    require(slots.ndim==2 and slots.shape[1]==3 and slots.dtype.kind in 'iu'and slots.min()>=0,'score keys')
    n=len(slots)
    o=np.lexsort(slots.T[::-1])
    x=slots[o]
    start=np.r_[True,(x[1:]!=x[:-1]).any(1)]
    back=np.empty(n,dtype=np.int32)
    back[o]=np.cumsum(start,dtype=np.int32)-1
    first=o[start]
    require(np.array_equal(slots[first][back],slots),'duplicate routes')
    return np.sort(first),back


def public(directory,key,rows,verify,registry,part=4000):
    rows=iter(rows)
    block=list(islice(rows,part))
    number=1
    while block:
        more=list(islice(rows,part))
        leaf=key if number==1 and not more else key+'-%03d'%number
        rec=checked_csv(directory/(leaf+'.csv'),block,verify)
        require(rec['bytes']<5*2**20 and leaf not in registry,'table partition')
        registry[leaf]=rec
        number+=1
        block=more


class Population:
    def __init__(self,loc,slots,counts):
        n=len(loc)
        require(n and loc.shape==(n,5)and slots.shape==(n,3)and counts.shape==(n,3,len(FIELDS)),'aligned draws')
        self.loc=loc
        self.n=n
        self.axis,self.line,self.state,self.fp,self.strong=loc.T
        require(np.all((self.strong<=self.fp)&(self.fp<=1)&(self.strong>=0)),'nested omission clauses')
        self.pos=np.arange(n,dtype=np.int32)
        self.slots=slots
        self.first,self.shared=ordinal(slots)
        self.counts=counts
        self.rates=counts[:,:,0]
        self.weak=self.rates.min(1)
        self.minima={FIELDS[k]:counts[:,:,k].min(1)for k in (0,1,2,7)}
        self.total=self.rates.sum(1,dtype=np.int32)
        self.worst=np.argmin(self.rates,axis=1)
        left,right=ranges(self.axis,self.line,self.state,self.pos)
        sizes=right-left+1
        self.segments=(left,right)
        self.length=np.repeat(sizes,sizes).astype(np.int32)
        self.radius=np.minimum(self.pos-np.repeat(left,sizes),np.repeat(right,sizes)-self.pos).astype(np.int32)
        require(len(self.length)==n and self.radius.min()==0 and
            np.all(self.minima['best24']<=self.minima['single_min']),'continuity')
        self.robust=np.zeros_like(self.radius)
        ok=self.pos[self.weak>1000]
        left,right=ranges(self.axis,self.line,self.state,ok)
        width=right-left+1
        self.majority=(left,right)
        self.robust[ok]=np.repeat(width,width)

    def best(self,indices):
        """One deterministic display choice. All ties must be reported separately."""
        q=indices
        for value in (self.weak,self.strong,self.robust,self.radius,self.length,self.total):
            t=value[q]
            q=q[t==t.max()]
            if len(q)==1:
                break
        return int(q.min())

    def summary(self,indices):
        if not len(indices):
            return dict(positions=0)
        best=self.best(indices)
        win=self.weak[indices]
        over=indices[win>1000]
        b=over[self.strong[over]>0]
        tie=indices[win==self.weak[best]]
        gaps=self.rates[indices]
        ans=dict(positions=len(indices),distinct=len(np.unique(self.shared[indices])),
             best_min=int(self.weak[best]),best_position=best,ties=len(tie),
             median_min=float(np.median(win)),p90_min=float(np.quantile(win,.9)),
             above_45=int((win>900).sum()),at_half=int((win==1000).sum()),
             strict=len(over),distinct_strict=len(np.unique(self.shared[over])),
             strict_drop_fp=int(self.fp[over].sum()),strict_drop_both=len(b),
             distinct_strict_drop_both=len(np.unique(self.shared[b])),above_55=int((win>1100).sum()),
             full_radius=int(self.radius[best]),strict_length=int(self.robust[best]),
             best_sum=int(self.total[best]),lowest_min=int(win.min()))
        for k,d in enumerate(DS):
            ans[d+'_wins']=int(self.rates[best,k])
            ans[d+'_strict']=int((gaps[:,k]>1000).sum())
            ans[d+'_minimum_incl_ties']=int((gaps[:,k]==win).sum())
        for name in ('best21','AP192','single_min'):
            bound=self.minima[name][indices]
            ans[name+'_strict']=int((bound>1000).sum())
            ans[name+'_peak']=int(bound.max())
        return ans

    def thresholds(self):
        for label,idx in [('labels',self.pos),('distinct',self.first)]:
            for k,win in self.minima.items():
                for floor in FLOORS:
                    q=idx[win[idx]>floor]
                    yield dict(sample=label,rule=k,strictly_over=floor,denominator=len(idx),passed=len(q),
                        drop_fp=int(self.fp[q].sum()),drop_both=int(self.strong[q].sum()))

    def record(self,i):
        return dict(position=int(i),score_code=int(self.shared[i]),state=int(self.state[i]),
          drop_fp=int(self.fp[i]),drop_both=int(self.strong[i]),full_length=int(self.length[i]),
          full_radius=int(self.radius[i]),strict_length=int(self.robust[i]),minimum=int(self.weak[i]),
          sum24=int(self.total[i]),**{k:int(v[i])for k,v in self.minima.items() if k!='best24'},
          **{d+'_'+field:int(self.counts[i,j,k])for j,d in enumerate(DS)for k,field in enumerate(FIELDS)
             if k in (0,1,2,7)or j<2})

    def facets(self,indices):
        for j,d in enumerate(DS[:2]):
            x=self.counts[indices,j].astype(np.int32)
            for feature,v in [('only_fp',x[:,6]),('fail_fp',2000-x[:,4]),
               ('fail_micro',2000-x[:,3]),('fail_auc',2000-x[:,5]),
               ('host_minus_all',x[:,1]-x[:,0]),('single_minus_all',x[:,7]-x[:,0]),
               ('AP192_minus_all',x[:,2]-x[:,0])]:
                yield dict(dataset=d,feature=feature,positions=len(v),
                   minimum=int(v.min()),median=float(np.median(v)),mean=float(v.mean()),maximum=int(v.max()))
