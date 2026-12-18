"""P34. Traverse the exact product grid of the two closed thresholds, with no discretization."""
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'risk_crossing'))
import rg_data as g
import rg_extract as pre
from rg_data import (require,co,ev,p,s,rd,hf,pr,scan,sha,load,digest,hashfile,run_dir,allocate,AUTH,
                   DS,V,M,K,R,REF,checked_csv,install,csv_rows,SPLITS)
import switch_kernel as sk

ROOT=R/'extension/threshold_surface'
LOCK=ROOT/'protocol.json'
OUT=HERE/'results'
TAG='two-thresholds'
RISK=('MS0296','MS0297','MS0298')
CP='CP31'
BACKGROUNDS=(('X_RO_2_LR','X_OO_8_FR'),('X_RO_2_FO','X_OO_8_FO'))
TRIPLES=tuple((a,b,c)for a,b in BACKGROUNDS for c in g.BKG)
LINES=tuple(g.ACTIONS.index((*row,'concentrated'))for row in TRIPLES)
ENDPOINTS=tuple(dict.fromkeys(k for row in TRIPLES for k in row))
EIDS=np.array([[ENDPOINTS.index(k)for k in row]for row in TRIPLES],np.int32)
LOW=np.arange(len(LINES),dtype=np.int32)
HIGH=len(LINES)+LOW
COUNT=(1,2,3,7,8,9,10)
RANK=(4,5,6)
BATCH=96
FIELDS=('AP192','previous','raw','host21','all12','spare','iso','omit27','adverse','spare_iso',
        'all12_iso_omit','spare_iso_omit','drop_fp','drop_both')
HOST=ev.FULL^sum(1<<REF.index(k)for k in ('DINO192','PC_MAP_1','PC_MAP_5'))
require(tuple(ev.GROUPS)==('AP192','previous','expanded')and LINES==(336,338,340,342,88,90,92,94),'P31 lines')


def labels():
    return [dict(index=i,**g.labels()[k])for i,k in enumerate(LINES)]


def inputs():
    data,_=g.support()
    cache,raw,meta,_,refs,exact=data
    signals={}
    grids={}
    for tag in (*RISK,CP):
        v={k:x[0][g.RISK.index(tag)]if tag in RISK else x[1][g.CODES.index(tag)]for k,x in cache.items()}
        grids[tag]=rd.grid({k:u[None]for k,u in v.items()},0)
        signals[tag]=v
    z,cp=signals[RISK[0]],signals[CP]
    source={d:{}for d in DS}
    for d in DS:
        columns=[meta[d]['columns'].index(k)for k in ENDPOINTS]
        for cat,(_,_,y,a,b,_,j,k)in raw[d].items():
            require(len(a)==len(j) and len(b)==len(k)==len(y),'input alignment')
            source[d][cat]=dict(indices=(j,k),y=y,scores=(a[:,columns],b[:,columns]),
                c=(cp['cal',d][j],cp['test',d][k]))
        require(sum(len(x['y'])for x in source[d].values())==len(z['test',d]),'group sizes')
    return source,signals,grids,refs,exact


def axis_arrays(data):
    _,signals,grids,_,_=data
    info={}
    for code in (*RISK,CP):
        info[code]=grids[code][0]
        for ph,d in SPLITS:
            info[code+'-'+ph+'-'+d]=signals[code][ph,d]
    return info


def combinations(scores,c,threshold):
    return np.ascontiguousarray(np.column_stack((scores[:,EIDS[:,0]],np.where(
        c[:,None]>=threshold,scores[:,EIDS[:,1]],scores[:,EIDS[:,2]]))))


def table(z,y,pair):
    right,v=sk.sweep(z[0],z[1],y,*pair,LOW,HIGH)
    rounded=tuple(p.merge(x)for x in pair)
    right2,w=sk.sweep(z[0],z[1],y,*rounded,LOW,HIGH)
    require(np.array_equal(right,right2)and np.array_equal(v[:,:,[9,10,7,8]],w[:,:,[1,2,7,8]])and
            np.array_equal(w[:,:,9:11],w[:,:,1:3]),'alarm identity')
    counts=np.ascontiguousarray(v[:,:,COUNT],np.int16)
    rank=np.ascontiguousarray(np.concatenate((v[:,:,4:7],w[:,:,4:7]),axis=-1))
    return right,counts,rank


def difference(x,kind):
    v=x.astype(kind,copy=True)
    v[:,1:]-=v[:,:-1]
    return v


class Product:
    def __init__(self,d,item,signal,native):
        self.y=item['y']
        self.scores=item['scores']
        self.c=item['c']
        self.z=tuple(signal[ph,d][j]for ph,j in zip(('cal','test'),item['indices'],strict=True))
        self.right=np.r_[np.unique(np.concatenate(self.z)),np.inf]
        self.changes=np.unique(np.concatenate(self.c))
        j=np.searchsorted(native,self.right[:-1])
        require(np.array_equal(native[j],self.right[:-1]),'product threshold membership')
        self.column=np.r_[0,j+1]
        self.old=-1

    def update(self,threshold,dc,dr):
        index=np.searchsorted(self.changes,threshold)
        if index==self.old:
            return False
        pair=tuple(combinations(x,c,threshold) for x,c in zip(self.scores,self.c,strict=True))
        right,count,rank=table(self.z,self.y,pair)
        require(np.array_equal(right,self.right),'native grid')
        inc=difference(count,np.int16)
        val=difference(rank,np.longdouble)
        if self.old<0:
            dc[:,self.column]+=inc
            dr[:,self.column]+=val
        else:
            dc[:,self.column]+=inc-self.dc
            dr[:,self.column]+=val-self.dr
        self.score=pair[1]
        self.old=index
        self.dc,self.dr=inc,val
        self.cnt=count
        self.rank=rank
        return True

    def contributions(self,line,cut):
        j=np.searchsorted(self.right,cut)
        return np.column_stack((self.cnt[line,j,:3],self.rank[line,j,:3]))


def greatest_omissions(parts,n_micro,reference,line,cut,need):
    total=np.zeros((len(line),6))
    margins=np.empty((len(line),len(parts),3))
    for j,part in enumerate(parts):
        w=part.contributions(line,cut)
        total+=w
        margins[:,j]=w[:,(0,1,3)]
    co.hf_omit._omit(total,margins,reference)
    total[:,3:5]/=len(parts)
    total[:,5]/=n_micro
    require(np.allclose(total,need,rtol=0.,atol=g.TOL),'omission reassembly')
    return margins.min(1)


class Library:
    def __init__(self,data,tag,d):
        source,signals,grids,refs,exact=data
        self.d=d
        self.grid=grids[tag][1][d]
        self.index=grids[tag][2][d]
        self.ref=refs[d]
        self.exact=exact
        self.parts=[Product(d,x,signals[tag],self.grid)for x in source[d].values()]
        self.micro=sum(int((x.y==1).sum())for x in self.parts)
        self.dc=np.zeros((len(LINES),len(self.grid),7),np.int16)
        self.dr=np.zeros((len(LINES),len(self.grid),6),np.longdouble)
        self.calls=0

    def update(self,cp):
        updated=sum(x.update(cp,self.dc,self.dr)for x in self.parts)
        if not updated:
            return 0
        self.calls+=updated
        self.c=np.cumsum(self.dc,axis=1,dtype=np.int16)
        total=np.cumsum(self.dr,axis=1)
        total[:,:,[0,1,3,4]]/=len(self.parts)
        total[:,:,[2,5]]/=self.micro
        self.r=total.astype(np.float64)
        require(np.isfinite(self.r).all()and self.r.min()>=-1e-13 and self.r.max()<=1+1e-13
            and self.c.min()>=0 and np.all(self.c[:,:,3:5]>=self.c[:,:,:2])
            and np.all(self.c[:,:,:2]>=self.c[:,:,5:7]),'native ranks')
        if self.d==K:
            part,=self.parts
            exact=[]
            for j,score in enumerate((part.score,p.merge(part.score))):
                ctx=self.exact[j]
                require(np.array_equal(ctx[0],part.y>0),'K AP labels')
                c=(ctx[0],part.z[1][:,None],score,*ctx[3:])
                mask,_,_=co.exact(self.ref['ap'][j],self.r[:,:,1+3*j],self.grid,LOW,HIGH,0,c)
                exact.append(mask)
            self.masks=np.stack(exact,axis=-1)
            raw=self.masks[:,:,0]
        else:
            self.masks=p.levels(self.ref,self.c,self.r[:,:,:3],self.r[:,:,3:])
            raw=self.masks[:,:,0]&self.masks[:,:,3]
        self.raw=raw[:,self.index]
        self.panel=p.pack(self.masks,self.d)[:,:,self.index]
        return updated

    def access(self,line,state):
        i=self.index[state]
        return self.c[line,i],self.r[line,i]


def triggers(row,products,thresholds,hit,packed):
    line,state=np.nonzero(hit==ev.FULL)
    merged=packed[2,line,state]==p.ALL
    spare=merged.copy()
    iso=np.ones(len(line),bool)
    adverse=iso.copy()
    omit=iso.copy()
    summaries={}
    for d in (V,M):
        lib=products[d]
        c,r=lib.access(line,state)
        ref=lib.ref['alarm']
        for j,(m,f)in enumerate(((0,1),(5,6),(3,4))):
            spare&=(c[:,m]>=2+ref[j,0].max())&(c[:,f]<ref[j,1].min())
        iso&=r[:,2]>lib.ref['iso'].max()
        adverse&=(c[:,5]>ref[:,0].max())&(c[:,4]<=ref[:,1].min())
        if len(line):
            x=greatest_omissions(lib.parts,lib.micro,lib.ref['omission'],line,thresholds[state],
                                 np.column_stack((c[:,:3],r[:,:3])))
        else:
            x=np.empty((0,3))
        omit&=pr.rs.ok(x)
        summaries[d+'_minimum']=x
    full=spare&iso&omit
    fp=full.copy()
    both=full.copy()
    for x in summaries.values():
        fp&=x[:,1]>=1
        both&=(x[:,0]>=2)&(x[:,1]>=1)
    subset=[merged,spare,iso,omit,adverse,spare&iso,merged&iso&omit,full,fp,both]
    encoded=np.zeros(hit.shape,np.uint16)
    if len(line):
        encoded[line,state]=sum(b.astype(np.uint16)<<j for j,b in enumerate(subset))
    point=dict(u=np.full(full.sum(),row,np.uint16),line=line[full].astype(np.uint8),
         state=state[full].astype(np.uint16),drop_fp=fp[full],drop_both=both[full],
         **{k:v[full]for k,v in summaries.items()})
    for d,lib in products.items():
        c,r=lib.access(line[full],state[full])
        point[d+'_counts']=c
        point[d+'_rank']=r
    checks=np.asarray([np.bincount(line[x],minlength=len(LINES))for x in subset]).T
    broad=np.column_stack([np.sum((hit&key)==key,axis=1)for key in (*ev.GROUPS.values(),HOST)])
    require(np.array_equal(broad[:,2],np.bincount(line,minlength=len(LINES)))and
       np.array_equal(broad[:,2],np.sum((packed[2]&1)>0,axis=1)),'intersection identity')
    return point,np.column_stack((broad,checks)).astype(np.uint16),encoded


def reduce_state(products,risk,u):
    raw=products[V].raw&products[M].raw&products[K].raw
    packed=products[V].panel&products[M].panel&products[K].panel
    points,counts,diagnosis=triggers(u,products,risk,raw,packed)
    # Three independent 12-reading tags and 24 original-control bits fit into 60 bits.
    values=raw.astype(np.uint64)
    for k,x in enumerate(packed):
        values|=x.astype(np.uint64)<<(24+12*k)
    gap=(values[:,1:]!=values[:,:-1])|(diagnosis[:,1:]!=diagnosis[:,:-1])
    pos=np.flatnonzero(np.column_stack((np.ones(len(LINES),bool),gap)))
    return dict(**points,counts=counts[None],change=pos.astype(np.uint32),
        decisions=values.ravel()[pos],conditions=diagnosis.ravel()[pos])
