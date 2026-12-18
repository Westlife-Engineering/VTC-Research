"""Reconstruct every new raw anomaly map without changing the locked selectors."""
import numpy as np

from common6 import HERE, csv_rows, require
from contract6 import unpack
from design import ADDED, AXES, NEW
from extra_routes import _rank_mix
from mechanism6 import auroc_rows
from routes import _ranks_twice, _stable_top, _a3_raw


def signal(arm):
    if arm in NEW:
        return NEW[arm]['a']
    return arm if AXES[arm][0] in ('M','P') else 'base'


SIGNALS=tuple(dict.fromkeys(signal(a) for a in ADDED))
REUSED=dict(base='a0',mid='a2_block16',late='a2_block24',ap='ap192',fusion='a3_weight0.75')


def reconstruct(row,maps):
    a0,_,mid,late,old=maps
    ref=unpack(row['features']['ref16'])
    anomaly=mid*(np.float32(.5)+np.float32(.5)*ref)
    require(np.array_equal(old,anomaly),'AP reconstruction')
    raw=dict(base=a0,mid=mid,late=late,ap=anomaly,fusion=_a3_raw(a0,mid,.75),
             norm=unpack(row['features']['residual10']))
    u,v=_ranks_twice(a0),_ranks_twice(mid)
    for arm,(axis,value) in AXES.items():
        if axis=='M':
            raw[arm]=_rank_mix(u,v,value)
        elif axis=='P':
            raw[arm]=mid*(np.float32(1-value)+np.float32(value)*ref)
            require(_stable_top(raw[arm],192).tolist()==row['outputs'][arm]['selection_order'],
                    'pure anomaly order '+arm)
    require(set(raw)==set(SIGNALS) and all(v.shape==(576,) and np.isfinite(v).all()
                                         for v in raw.values()),'signals')
    return np.stack([raw[a] for a in SIGNALS])


class Localization:
    def __init__(self,ds,q,maps):
        self.ds=ds
        self.q=q
        require(maps.shape==(len(q),5,576),'raw maps')
        self.maps=maps
        shape=(len(q),len(SIGNALS))
        self.cell=np.full(shape,np.nan)
        self.peak=np.full(shape,np.nan)
        self.top=np.zeros(shape,bool)
        self.ties=np.zeros(shape,np.int32)
        self.products=np.asarray([s['category'] for s in q])
        self.pos=np.asarray([bool(s['gold']) for s in q])
        self.small=np.asarray([bool(s.get('micro')) for s in q])
        self.i=0

    def update(self,row):
        i=self.i
        s=self.q[i]
        require(s['id']==row['id'] and row['image']==s['sha256'],'map order')
        x=reconstruct(row,self.maps[i])
        self.peak[i]=x.max(1)
        if s['gold']:
            occupied=np.zeros(576,bool)
            occupied[s['target'][0]]=True
            self.cell[i]=auroc_rows(x,occupied)
            self.top[i]=occupied[x.argmax(1)]
            eq=np.diff(np.sort(x,axis=1),axis=1)==0
            self.ties[i]=(np.pad(eq,((0,0),(1,0)))|np.pad(eq,((0,0),(0,1)))).sum(1)
        self.i+=1

    def tables(self,compare=True):
        require(self.i==len(self.q) and np.isfinite(self.peak).all(),'missing map')
        summary=[]
        products=[]
        rank={}
        for cat in sorted(set(self.products)):
            which=self.products==cat
            rank[cat]=auroc_rows(self.peak[which].T,self.pos[which])
            require(np.all(np.isfinite(rank[cat])),'product needs positives and normals')
        rank['ALL']=np.mean(list(rank.values()),axis=0)
        for cat,roc in rank.items():
            which=self.products==cat if cat!='ALL' else np.ones(len(self.q),bool)
            for key,mask in (('micro',self.small),('positive',self.pos)):
                use=which&mask
                for j,k in enumerate(SIGNALS):
                    valid=use&np.isfinite(self.cell[:,j])
                    n=int(use.sum())
                    row=dict(dataset=self.ds,category=cat,signal=k,subset=key,n=n,valid=int(valid.sum()),
                             cell_auroc=self.cell[valid,j].mean() if valid.any() else None,
                             max_in_target=int(self.top[use,j].sum()),
                             tied_cell_share=self.ties[use,j].mean()/576 if n else None,
                             max_auroc_all_classes=roc[j],mean_raw_max_positive=self.peak[which&self.pos,j].mean(),
                             mean_raw_max_normal=self.peak[which&~self.pos,j].mean())
                    if cat=='ALL':
                        row['arms']='|'.join(a for a in ADDED if signal(a)==k)
                        summary.append(row)
                    else:
                        products.append(row)
        if compare:
            historical={(r['signal'],r['subset']):r for r in
                        csv_rows(HERE/'results/mechanisms/localization.csv') if r['dataset']==self.ds}
            for r in summary:
                if r['signal'] in REUSED:
                    prior=historical[REUSED[r['signal']],r['subset']]
                    for k in ('valid','cell_auroc','max_in_target','tied_cell_share','max_auroc_all_classes'):
                        require(abs(float(prior[k])-r[k])<1.e-12,'map baseline drift '+k)
        return dict(factor_localization=summary,factor_maps_by_product=products)
