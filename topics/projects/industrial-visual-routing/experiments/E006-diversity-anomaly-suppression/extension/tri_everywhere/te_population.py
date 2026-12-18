"""Join all P33 locations with their per-dataset calibrated comparisons and all P29 contrasts."""
import sys
from pathlib import Path
import time
import numpy as np
import te_joint as joint
import te_index as ix
import te_extract as ex
from te_index import (DS,REF,HERE,ROOT,TOTAL,KEYS,t,s,hashfile,require,run_dir,load)
sys.path.insert(0,str(HERE.parent/'tri_frontier'))
import tf_extract as tf
import paired_panels as pp

OUT=HERE/'results/paired'
FIELDS=('actions','three','H','U','code','left','right','control','single_factor','full_all','over_W2B',
    'inside','inside_all','drop_all','drop_four','over_U','over_B','over_W2','inside_drop_all')
METRICS=('micro_tp','fp','tp','micro_inclusive','fp_inclusive','micro_strict','fp_strict',
            'auc','ap','micro05','rounded_auc','rounded_ap','rounded_micro05')


def outcomes():
    slots=np.empty((TOTAL,len(DS)),np.uint32)
    counts=np.empty((TOTAL,len(DS),len(pp.FIELDS)),np.int16)
    reports={}
    parents={}
    for j,d in enumerate(DS):
        begin=time.time()
        _,src=ix.read_index(d,('offsets','owners','slots'))
        info,r=joint.read(d,('counts','mask','against'))
        require(tuple(info['spec']['columns'])==pp.FIELDS and tuple(info['spec']['reference'])==tuple(REF),'labels')
        pp.verify_counts(r['counts'],r['against'],r['mask'],REF.index('AP192'),d==t.K)
        require(np.array_equal(src['slots'][src['owners']],np.arange(len(r['counts']))),'owners')
        if j==0:
            offset=src['offsets']
        else:
            require(np.array_equal(offset,src['offsets']),'same locations')
        require(offset[0]==0 and offset[-1]==TOTAL and len(offset)==len(KEYS)+1,'all points')
        slots[:,j]=src['slots']
        counts[:,j]=r['counts'][slots[:,j]]
        reports[d]=r
        parents[d]=hashfile(run_dir(joint.tag(d))/'accepted.json')
        print('paired outcomes',d,len(r['counts']),int(counts[:,j,0].max()),
              int((counts[:,j,0]>1000).sum()),round(time.time()-begin,1),flush=True)
    rates=counts[:,:,0]
    floor=rates.min(1)
    print('minimum',floor.max(),'ties',int((floor==floor.max()).sum()),
          'strict',int((floor>1000).sum()),'first',int(floor.argmax()),rates[floor.argmax()],flush=True)
    return slots,counts,reports,offset,parents


def locate(offset):
    _,signed=ex.check()
    previous=tf.check()
    loc=np.empty((TOTAL,5),np.int32)
    aux={k:np.empty(TOTAL,dtype=tf.SCALARS[k])for k in FIELDS}
    seen=0
    for j,key in enumerate(KEYS):
        begin,end=offset[j:j+2]
        require(signed['grid'][key]['states']==end-begin,'cell count')
        if begin==end:
            continue
        xs=ex.read(key,signed,('line','state','drop_fp','drop_both','joint','strict'))
        ys=tf.read(key,previous,('row','side','state','drop_fp','drop_both',*FIELDS))
        require(np.array_equal(xs['line'],ys['row']+ys['side'].astype(np.int32)*t.COUNT)and
            all(np.array_equal(xs[k],ys[k])for k in ('state','drop_fp','drop_both'))and
            np.array_equal(xs['joint'][xs['state']],ys['right']),'old location map')
        for k in ex.engine.EXTRA:
            if k in ys:
                i=ex.engine.EXTRA.index(k)
                require(np.array_equal(ys[k],(xs['strict']&(1<<i))!=0),'old flags '+k)
        pos=slice(begin,end)
        loc[pos]=np.column_stack([np.full(end-begin,j),xs['line'],xs['state'],xs['drop_fp'],xs['drop_both']])
        for k in FIELDS:
            aux[k][pos]=ys[k]
        seen+=end-begin
    require(seen==TOTAL and int(aux['full_all'].sum())==2347 and int((aux['over_W2B']>0).sum())==1315,
            'P29 consistency')
    return loc,aux,signed


def decimal(x):
    return float(x) if np.isfinite(x) else '-inf'if x<0 else '+inf'


class Report:
    def __init__(self,pop,aux,rec,readouts):
        self.pop=pop
        self.aux=aux
        self.rec=rec
        self.readouts=readouts
        self.trials=t.csv_rows(t.OUT/'trials.csv')
        self.h={r['gate']:r for r in t.csv_rows(t.OUT/'gates.csv')}
        require(len(self.trials)==t.COUNT and len(self.h)==13,'P29 factors')
        self.cell=''
        self.rows=None
        self.offset=np.searchsorted(pop.axis,np.arange(len(KEYS)+1))

    def terms(self,line):
        v=self.trials[line%t.COUNT]
        return dict(trial=v['trial'],side=t.LABEL[line//t.COUNT],
              **{k:v[k]for k in ['low','upper','other','anchor','family','factor','varying']})

    def point(self,i):
        p=self.pop
        key=KEYS[p.axis[i]]
        gate,cp=key.split('-')
        a=self.aux
        return dict(**p.record(i),cell=key,risk=self.h[gate]['risk'],z=self.h[gate]['threshold'],
            concentration=cp,**self.terms(p.line[i]),left=decimal(a['left'][i]),right=decimal(a['right'][i]),
            **{k:int(a[k][i])for k in FIELDS if k not in ('left','right')})

    def detail(self,i):
        row=self.point(i)
        key=row['cell']
        if self.cell!=key:
            self.rows=ex.read(key,self.rec,(*ex.READOUTS,*ex.MINIMA))
            self.cell=key
        q=i-self.offset[self.pop.axis[i]]
        for d in DS:
            y=np.r_[self.rows[d+'_counts'][q],self.rows[d+'_rank'][q]]
            row.update({d+'_'+k:float(v)for k,v in zip(METRICS,y,strict=True)})
            if d!=t.K:
                row.update({d+'_min_'+k:float(v)for k,v in zip(('micro','fp','auc'),self.rows[d+'_min'][q],strict=True)})
        return row

    def spans(self,ids):
        p=self.pop
        left,right=pp.ranges(p.axis,p.line,p.state,ids)
        for a,b in zip(left,right,strict=True):
            ix=p.pos[a:b+1]
            w=p.best(ix)
            yield dict(cell=KEYS[p.axis[a]],**self.terms(p.line[a]),first=a,last=b,size=b-a+1,
                left=decimal(self.aux['left'][a]),right=decimal(self.aux['right'][b]),
                first_state=p.state[a],last_state=p.state[b],min_wins=p.weak[ix].min(),
                max_wins=p.weak[w],mean_wins=p.weak[ix].mean(),best=w,
                strict=(p.weak[ix]>1000).sum(),drop_both=p.strong[ix].sum(),distinct=len(np.unique(p.shared[ix])))


def join():
    slots,counts,reports,offset,sources=outcomes()
    loc,aux,rec=locate(offset)
    pop=pp.Population(loc,slots,counts)
    require(len(pop.segments[0])==ix.SEGS,'primary intervals')
    r=Report(pop,aux,rec,reports)
    best=pop.best(pop.pos)
    print('primary',len(pop.first),best,r.detail(best),flush=True)
    return r,sources
