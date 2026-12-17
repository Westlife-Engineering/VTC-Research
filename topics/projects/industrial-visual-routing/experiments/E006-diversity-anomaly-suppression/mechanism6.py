"""Test-only diagnostics from raw first-answer scores, anomaly maps and exact token order.

No diagnostic can select a configuration, alter the inference grid or choose a cutoff.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import time

import numpy as np

from common6 import ALL, HISTORY, csv_rows, p, require, run_dir, sha
from contract6 import QWEN_NEW, read_row, unpack, unpack_edges
from history6 import Archive
from layouts6 import layout
from penalty6 import PenaltyStudy
from stage6 import read_index

PICKS=HISTORY[1:]+QWEN_NEW
RANKS=np.array([32,64,192],dtype=np.int16)
ST=PICKS.index('ST')
AN=PICKS.index('AN')
V=PICKS.index('V')
CELLS=576
ARM_INDEX=[ALL.index(x) for x in PICKS]
GRID=np.arange(576).reshape(24,24)
BORDER=np.zeros((24,24),dtype=bool)
BORDER[[0,-1],:]=True
BORDER[:,[0,-1]]=True
BORDER=BORDER.reshape(-1)
PAIR_BLOCK=(GRID//48*12+(GRID%24)//2).ravel()


def auroc_rows(scores,positive):
    """One AUROC per row. Average the 1-based ranks within each complete equality block."""
    positive=np.asarray(positive,bool)
    m=int(positive.sum())
    n=len(positive)-m
    require(scores.ndim==2 and scores.shape[1]==m+n and np.isfinite(scores).all(),'AUROC input')
    if min(n,m)==0:
        return np.full(len(scores),np.nan)
    order=np.argsort(scores,axis=1,kind='stable')
    vals=np.take_along_axis(scores,order,axis=1)
    distinct=vals[:,1:]!=vals[:,:-1]
    one=np.ones((len(vals),1),bool)
    index=np.arange(1,n+m+1)
    lo=np.maximum.accumulate(np.where(np.hstack((one,distinct)),index,0),axis=1)
    hi=np.minimum.accumulate(np.where(np.hstack((distinct,one)),index,n+m)[:,::-1],axis=1)[:,::-1]
    twice=((lo+hi)*positive[order]).sum(axis=1)-m*(m+1)
    require(np.all((0<=twice)&(twice<=2*m*n)),'rank sum')
    return twice/(2*m*n)


def fraction_tables(picked,ids,mass):
    ids=np.asarray(ids,dtype=np.int64)
    mass=np.asarray(mass,dtype=np.float64)
    require(len(ids)==len(mass)>0 and len(np.unique(ids))==len(ids)
            and min(ids)>=0 and max(ids)<CELLS and np.all(mass>0.),'invalid target')
    matched=picked[:,ids,None]<=RANKS
    area=(matched*mass[None,:,None]).sum(axis=1)/mass.sum()
    return area,matched.any(axis=1),matched.all(axis=1)


def order_tables(order,ref):
    require(order.ndim==2 and order.shape[1]==192 and order.max()<CELLS and order.min()>=0,
            'expected original 192-cell order')
    rank=np.full((len(order),CELLS),193,dtype=np.int16)
    rank[np.arange(len(order))[:,None],order]=np.arange(1,193)
    require(np.all((rank<193).sum(axis=1)==192),'repeated cell')
    same=order==order[ref:ref+1]
    first=np.where(same.all(axis=1),193,1+(~same).argmax(axis=1))
    common=np.maximum(rank,rank[ref])
    overlap=np.stack([(common<=k).sum(axis=1) for k in RANKS],axis=1)
    jaccard=overlap/(2*RANKS-overlap)
    return rank,first,overlap,jaccard


def local_scores(row,ids):
    """Cell positives use any mask overlap. Maxima retain the raw map's own scale."""
    maps={k:unpack(v) for k,v in row['signals'].items()}
    signal_keys={a:'a0' for a in ('AN','ST','DY')}
    signal_keys.update(row['signal_keys'])
    require(set(signal_keys)==set(PICKS[1:]) and set(maps)==set(signal_keys.values()),'raw maps')
    # The raw MMR input is A0. Also report the image-minmax signal that actually enters NORM.
    v=maps['a0']
    delta=v.max()-v.min()
    maps['mmr_after_minmax']=(v-v.min())/delta if delta>0 else np.zeros_like(v)
    keys=tuple(sorted(maps))
    x=np.stack([maps[k] for k in keys])
    positive=np.zeros(576,dtype=bool)
    positive[ids]=True
    cell=auroc_rows(x,positive)
    peaks=x.argmax(axis=1)
    counts=np.zeros(len(x),dtype=np.int64)
    # Fraction of cells in tied *values*, not just ties at the maximum.
    ordered=np.sort(x,axis=1)
    tied=ordered[:,1:]==ordered[:,:-1]
    counts[:]=np.sum(np.pad(tied,((0,0),(1,0)))|np.pad(tied,((0,0),(0,1))),axis=1)
    return signal_keys,keys,x.max(axis=1),cell,positive[peaks],counts


def summarize_failures(diag,out):
    for a,v in diag.items():
        group=out[a]
        for field in ('rank_scale_fallback','rank_scale_fallback_steps',
                      'small_residual_fallback_cells','constant_range_fallback'):
            if field in v:
                group[field]+=int(v[field])
        for layer in ('merger','block16'):
            if layer in v:
                tr=v[layer]
                require(tr['trimmed_count']==115,'ADoRe trim count')
                for field in ('near_zero_initial_center','near_zero_trimmed_center','tied_count'):
                    group[layer+'_'+field]+=int(tr[field])


def same_entry(results):
    """Same original sorted 192 indices on the same image must lead to the same answer."""
    groups={}
    for a in PICKS:
        x=results[a]
        idx=tuple(x['selected'])
        payload=tuple(x[k] for k in ('position_hash','yes','no','s','generated_ids','raw','stop'))
        require(groups.setdefault(idx,payload)==payload,'same ordered LM entry produced different answers')
    return len(groups)


def avg(values):
    good=np.isfinite(values)
    return float(np.mean(values[good])) if good.any() else None


def ratio(num,den):
    return float(num/den) if den else None


class Study:
    def __init__(self,ds,query,scores,cuts):
        n,k=len(query),len(PICKS)
        self.ds=ds
        self.query=query
        self.scores=scores[:,ARM_INDEX]
        self.cuts=np.array([[cuts[s['category']][a] for a in PICKS] for s in query])
        self.alarm=self.scores>self.cuts
        self.dense=scores[:,ALL.index('D')]>np.array([cuts[s['category']]['D'] for s in query])
        self.pos=np.array([bool(s['gold']) for s in query])
        self.micro=np.array([bool(s.get('micro',False)) for s in query])
        self.products=np.array([s['category'] for s in query])
        self.layouts=np.array([layout(ds,cat) for cat in self.products])
        self.boundary=np.zeros(n,bool)
        self.bright=np.array([s.get('bright',False) for s in query],bool)
        self.texture=np.array([s.get('texture')=='high' for s in query])
        self.area=np.zeros((n,k,3))
        self.hit=np.zeros((n,k,3),bool)
        self.full=np.zeros((n,k,3),bool)
        self.jaccard=np.zeros((n,k,3))
        self.overlap=np.zeros((n,k,3),np.int16)
        self.first=np.zeros((n,k),np.int16)
        self.blocks=np.zeros((n,k),np.int16)
        self.border=np.zeros((n,k),np.int16)
        self.n_set=np.zeros(n,np.int16)
        self.ranges=np.zeros(n)
        self.controls=np.zeros((n,2),np.int16)
        self.maps=[]
        self.fallback=defaultdict(Counter)
        self.fingerprints=[]
        self.keys=self.assignment=None
        self.slices={'all':np.ones(n,bool),'positive':self.pos,'micro':self.micro,
                     'other_positive':self.pos&~self.micro,'normal':~self.pos}

    def add(self,s,row,old,rec):
        i=len(self.maps)
        require(s['id']==row['id']==self.query[i]['id']==old['id'] and row['mapping']==old['mapping']
                and row['stamp'] and row['phase']=='test','unmatched record')
        outputs={**old['arms'],**row['outputs']}
        require(np.array_equal(self.scores[i],[outputs[a]['s'] for a in PICKS]),'score order')
        self.n_set[i]=same_entry(outputs)
        order=np.array([outputs[a]['selection_order'] for a in PICKS],dtype=np.int16)
        rank,self.first[i],self.overlap[i],self.jaccard[i]=order_tables(order,ST)
        blocks=PAIR_BLOCK[order]
        self.blocks[i]=1+(np.diff(np.sort(blocks,axis=1),axis=1)!=0).sum(axis=1)
        self.border[i]=BORDER[order].sum(axis=1)
        keep=blocks[PICKS.index('KEEP_GRID'),:144]
        require(len(np.unique(keep))==144,'local grid guarantee')
        for a in ('MMR_A_FIRST','MMR_A_NORM'):
            require(order[PICKS.index(a),0]==order[AN,0],'MMR seed')
        self.ranges[i]=row['route_diagnostics']['MMR_A_NORM']['a0_range']
        mf,mm=[order[PICKS.index(a)] for a in ('MMR_A_FIRST','MMR_A_NORM')]
        self.controls[i,0]=len(np.intersect1d(mf,mm,assume_unique=True))
        self.controls[i,1]=np.flatnonzero(np.r_[mf!=mm,True])[0]+1
        ids=[]
        if self.pos[i]:
            ids,mass=s['target']
            self.boundary[i]=bool(BORDER[ids].any())
            self.area[i],self.hit[i],self.full[i]=fraction_tables(rank,ids,mass)
        assignment,keys,*signals=local_scores(row,ids)
        if i==0:
            self.assignment,self.keys=assignment,keys
        require(self.keys==keys and self.assignment==assignment,'maps changed by input')
        self.maps.append(signals)
        self.fingerprints.append(rec['sha'])
        summarize_failures(row['route_diagnostics'],self.fallback)

    def prefixes(self,out):
        for group,include in self.slices.items():
            n=int(include.sum())
            if not n:
                continue
            if group in ('positive','micro','other_positive'):
                missed=int((~self.dense[include]).sum())
                out['coverage'].append(dict(dataset=self.ds,arm='D',subset=group,prefix=576,n=n,
                    area=1.,any_hit=n,all_cells=n,misses=missed,full_but_missed=missed,hit_but_missed=missed,
                    no_hit_but_detected=0,recall_when_full=1.-missed/n,recall_when_incomplete=None))
            first=self.first[include]
            for l,k in enumerate(RANKS):
                overlap=self.overlap[include,:,l]
                jac=self.jaccard[include,:,l]
                past=0 if not l else RANKS[l-1]
                for j,a in enumerate(PICKS):
                    diff=first[:,j]
                    row=dict(dataset=self.ds,arm=a,subset=group,prefix=int(k),n=n)
                    out['selection_order'].append(dict(row,reference='ST',
                        intersection_mean=float(overlap[:,j].mean()),jaccard=float(jac[:,j].mean()),
                        sets_differ=int((overlap[:,j]!=k).sum()),
                        first_in_block=int(((past<diff)&(diff<=k)).sum()),
                        prefix_order_different=int((diff<=k).sum()),identical_order_192=int((diff==193).sum()),
                        first_step_mean_if_changed_192=avg(diff[diff<=192])))
                    if group not in ('positive','micro','other_positive'):
                        continue
                    area=self.area[include,j,l]
                    hit=self.hit[include,j,l]
                    full=self.full[include,j,l]
                    alarm=self.alarm[include,j]
                    actual=k==192
                    out['coverage'].append(dict(row,area=float(area.mean()),any_hit=int(hit.sum()),
                        all_cells=int(full.sum()),misses=int((~alarm).sum()) if actual else None,
                        full_but_missed=int((~alarm&full).sum()) if actual else None,
                        hit_but_missed=int((~alarm&hit).sum()) if actual else None,
                        no_hit_but_detected=int((alarm&~hit).sum()) if actual else None,
                        recall_when_full=ratio((alarm&full).sum(),full.sum()) if actual else None,
                        recall_when_incomplete=ratio((alarm&~full).sum(),(~full).sum()) if actual else None))
        out['entry_equivalence'].append(dict(dataset=self.ds,images=len(self.query),compressed_arms=len(PICKS),
                unique_sets_sum=int(self.n_set.sum()),same_input_comparisons=int((len(PICKS)-self.n_set).sum()),
                images_with_match=int((self.n_set<len(PICKS)).sum()),min_sets=int(self.n_set.min()),
                mean_sets=float(self.n_set.mean()),max_sets=int(self.n_set.max()),mismatches=0))

    def localization(self,out):
        peaks,cell,in_target,ties=[np.stack(v) for v in zip(*self.maps)]
        labels=self.pos
        all_aucs=[]
        for product in np.unique(self.products):
            keep=self.products==product
            auc=auroc_rows(peaks[keep].T,labels[keep])
            all_aucs.append(auc)
            for j,key in enumerate(self.keys):
                out['map_by_product'].append(dict(dataset=self.ds,category=product,signal=key,
                    normal=int((keep&~labels).sum()),positive=int((keep&labels).sum()),
                    raw_max_auroc=avg(auc[j:j+1]),cell_auroc=avg(cell[keep,j]),
                    micro_cell_auroc=avg(cell[keep&self.micro,j])))
        macro=np.nanmean(all_aucs,axis=0)
        for group in ('positive','micro','other_positive'):
            use=self.slices[group]
            for j,key in enumerate(self.keys):
                names=[a for a in PICKS[1:] if self.assignment[a]==key]
                if key=='mmr_after_minmax':
                    names=['MMR_A_NORM']
                out['localization'].append(dict(dataset=self.ds,signal=key,arms='|'.join(names),
                    subset=group,n=int(use.sum()),valid=int(np.isfinite(cell[use,j]).sum()),
                    one_class=int(np.isnan(cell[use,j]).sum()),cell_auroc=avg(cell[use,j]),
                    max_in_target=int(in_target[use,j].sum()),tied_cell_share=avg(ties[use,j]/576),
                    max_auroc_all_classes=float(macro[j]),mean_raw_max_positive=avg(peaks[use,j]),
                    mean_raw_max_normal=avg(peaks[~labels,j])))
        for j,a in enumerate(PICKS):
            key=self.assignment.get(a)
            if not key:
                continue
            k=self.keys.index(key)
            for group in ('positive','micro'):
                use=self.slices[group]
                covered=self.full[use,j,-1]
                alarm=self.alarm[use,j]
                out['localization_to_alarm'].append(dict(dataset=self.ds,arm=a,signal=key,subset=group,
                    n=int(use.sum()),cell_auroc=avg(cell[use,k]),max_auroc_all_classes=float(macro[k]),
                    peak_on_target=int(in_target[use,k].sum()),
                    peak_on_target_missed=int((in_target[use,k]&~alarm).sum()),
                    area_retained=avg(self.area[use,j,-1]),all_cells=int(covered.sum()),
                    full_but_missed=int((covered&~alarm).sum()),detected=int(alarm.sum())))
        return float(macro[self.keys.index('a0')])

    def strata(self,out):
        # A defect is "border" if at least one positive grid cell touches the outer frame.
        masks={'micro_border':self.micro&self.boundary,'micro_interior':self.micro&~self.boundary,
               'positive_border':self.pos&self.boundary,'positive_interior':self.pos&~self.boundary,
               'normal_bright':~self.pos&self.bright,'normal_not_bright':~self.pos&~self.bright,
               'normal_high_texture':~self.pos&self.texture,'normal':~self.pos,'all':self.slices['all']}
        for subset,include in masks.items():
            n=int(include.sum())
            positive=subset.startswith(('micro','positive'))
            for j,a in enumerate(PICKS):
                out['spatial'].append(dict(dataset=self.ds,arm=a,subset=subset,n=n,
                    blocks_2x2_mean=avg(self.blocks[include,j]),border_cells_mean=avg(self.border[include,j]),
                    alarms=int(self.alarm[include,j].sum()),alarm_rate=avg(self.alarm[include,j]),
                    area=avg(self.area[include,j,-1]) if positive else None,
                    full=int(self.full[include,j,-1].sum()) if positive else None))
        for key in np.unique(self.layouts):
            use=self.layouts==key
            micro=use&self.micro
            normal=use&~self.pos
            positive=use&self.pos
            products=np.unique(self.products[use])
            auc=np.mean([auroc_rows(self.scores[self.products==prod].T,self.pos[self.products==prod])
                         for prod in products],axis=0)
            for j,a in enumerate(PICKS):
                out['layout_quality'].append(dict(dataset=self.ds,layout=key,arm=a,products=len(products),
                    normal=int(normal.sum()),positive=int(positive.sum()),micro=int(micro.sum()),
                    fp=int(self.alarm[normal,j].sum()),tp=int(self.alarm[positive,j].sum()),
                    micro_tp=int(self.alarm[micro,j].sum()),macro_auroc=float(auc[j]),
                    micro_area=avg(self.area[micro,j,-1]),micro_all=int(self.full[micro,j,-1].sum()),
                    positive_area=avg(self.area[positive,j,-1]),
                    positive_all=int(self.full[positive,j,-1].sum())))
        for product in np.unique(self.products):
            for subset in ('micro','positive'):
                use=self.slices[subset]&(self.products==product)
                for j,a in enumerate(PICKS):
                    full=self.full[use,j,-1]
                    alarm=self.alarm[use,j]
                    out['coverage_by_product'].append(dict(dataset=self.ds,category=product,arm=a,subset=subset,
                         n=int(use.sum()),area=avg(self.area[use,j,-1]),
                         any_hit=int(self.hit[use,j,-1].sum()),all_cells=int(full.sum()),
                         full_but_missed=int((full&~alarm).sum()),tp=int(alarm.sum())))

    def control_checks(self,out):
        for group,include in self.slices.items():
            if not include.any():
                continue
            delta=self.ranges[include]
            overlap,first=self.controls[include].T
            m_seed=self.first[include,PICKS.index('MMR_A_FIRST')]==1
            out['mmr_scaling'].append(dict(dataset=self.ds,subset=group,n=len(delta),
                changed_seed_vs_st=int(m_seed.sum()),a0_range_q10=float(np.quantile(delta,.1)),
                a0_range_median=float(np.median(delta)),a0_range_q90=float(np.quantile(delta,.9)),
                degenerate_images=int((delta==0).sum()),norm_vs_first_intersection=avg(overlap),
                norm_vs_first_jaccard=avg(overlap/(384-overlap)),first_change_mean=avg(first[first<=192]),
                identical_order=int((first==193).sum()),identical_set=int((overlap==192).sum())))
        for a in sorted(self.fallback):
            for name,value in sorted(self.fallback[a].items()):
                out['selector_checks'].append(dict(dataset=self.ds,arm=a,diagnostic=name,n=len(self.query),
                                            count=value,per_image=value/len(self.query)))

    def paired_coverage(self,out):
        # Differences in retained area below 1e-10 are recorded as numerically unchanged.
        for subset in ('micro','positive'):
            use=self.slices[subset]
            for ref in ('ST','AN'):
                r=PICKS.index(ref)
                for j,a in enumerate(PICKS):
                    if j==r:
                        continue
                    full=self.full[use,j,-1]
                    was=self.full[use,r,-1]
                    inc=self.area[use,j,-1]-self.area[use,r,-1]
                    now=self.alarm[use,j]
                    before=self.alarm[use,r]
                    rescued=now&~before
                    lost=~now&before
                    pos=inc>1e-10
                    neg=inc< -1e-10
                    out['coverage_transitions'].append(dict(dataset=self.ds,left=a,right=ref,subset=subset,
                        n=len(was),area_increase=int(pos.sum()),area_decrease=int(neg.sum()),
                        mean_delta=avg(inc),gain_full=int((full&~was).sum()),lose_full=int((~full&was).sum()),
                        rescued=int(rescued.sum()),lost=int(lost.sum()),
                        rescued_area_increase=int((rescued&pos).sum()),rescued_area_decrease=int((rescued&neg).sum()),
                        lost_area_increase=int((lost&pos).sum()),lost_area_decrease=int((lost&neg).sum()),
                        rescued_gain_full=int((rescued&full&~was).sum()),lost_lose_full=int((lost&~full&was).sum()),
                        both_full=int((full&was).sum()),both_full_rescued=int((rescued&full&was).sum()),
                        both_full_lost=int((lost&full&was).sum()),both_full_missed=int((~now&~before&full&was).sum()),
                        identical_set=int((self.overlap[use,j,-1]==192).sum()) if ref=='ST' else None))
                    if subset=='micro' and ref=='ST':
                        self.cases(out,a,j,r,{'rescued':rescued,'lost':lost,'both_full_both_missed':
                                   ~now&~before&full&was,'rescued_less_area':rescued&neg,
                                   'lost_more_area':lost&pos})

    def cases(self,out,a,j,r,events):
        # At most one masked key per event, picked in the frozen E005 order (product then rank).
        indices=np.flatnonzero(self.micro)
        for name,mask in events.items():
            if not mask.any():
                continue
            i=indices[np.flatnonzero(mask)[0]]
            s=self.query[i]
            out['cases'].append(dict(dataset=self.ds,category=s['category'],arm=a,reference='ST',
                event=name,population=int(mask.sum()),case_sha256=sha(s['id'].encode()),
                raw_sha256=self.fingerprints[i],target_cells=len(s['target'][0]),
                arm_area=float(self.area[i,j,-1]),st_area=float(self.area[i,r,-1]),
                first_diff=int(self.first[i,j]) if self.first[i,j]<=192 else None,
                arm_score=float(self.scores[i,j]),st_score=float(self.scores[i,r]),
                arm_cut=float(self.cuts[i,j]),st_cut=float(self.cuts[i,r])))

    def tables(self):
        require(len(self.maps)==len(self.query),'partial study')
        out=defaultdict(list)
        self.prefixes(out)
        self.control_checks(out)
        raw_auc=self.localization(out)
        self.strata(out)
        self.paired_coverage(out)
        verify_history(self.ds,out,raw_auc)
        return dict(out)


def verify_history(ds,tables,raw_auc):
    # Apply the new reductions to the five historical arms before interpreting differences.
    checked=0
    def compare(x,y,fields):
        nonlocal checked
        for prior,now in fields:
            require(math.isclose(float(x[prior]),float(y[now]),abs_tol=1.e-12,rel_tol=1.e-12),
                    f'historical {ds} {prior} {x[prior]} != {y[now]}')
            checked+=1
    def old(name):
        return [r for r in csv_rows(p.HERE/'results'/f'{name}.csv') if r['dataset']==ds]
    cov={(r['arm'],r['subset'],r['prefix']):r for r in tables['coverage']}
    for rec in old('coverage'):
        if rec['arm'] not in (*PICKS,'D'):
            continue
        k=int(rec['prefix'])
        current=cov[rec['arm'],rec['group'],k]
        fields=['n','area','any_hit','all_cells']
        if k>=192:
            fields+=['misses','full_but_missed','hit_but_missed','no_hit_but_detected']
        compare(rec,current,[(f,f) for f in fields])
    order={(r['subset'],r['prefix']):r for r in tables['selection_order'] if r['arm']=='DY'}
    for rec in old('order'):
        if rec['same_weight']!='ST':
            continue
        cur=order[rec['group'],int(rec['prefix'])]
        fields=['n','jaccard','sets_differ','first_in_block','prefix_order_different','identical_order_192']
        if rec['first_step_mean_if_changed_192']:
            fields+=['first_step_mean_if_changed_192']
        compare(rec,cur,[(f,f) for f in fields])
    loc={r['subset']:r for r in tables['localization'] if r['signal']=='a0'}
    for rec in old('localization'):
        compare(rec,loc[rec['group']],[('valid','valid'),('max_in_target','max_in_target'),
                                      ('token_auroc','cell_auroc')])
    old_max,=[r for r in old('quality') if r['arm']=='A_max']
    compare(old_max,{'auc':raw_auc},[('auroc','auc')])
    require(checked>=150,'insufficient historical mechanism checks')
    tables['mechanism_audit']=[dict(dataset=ds,matched_fields=checked,raw_a0_macro_auroc=raw_auc)]


def tables(ds,query,scores,cuts,stamp):
    start=time.time()
    study=Study(ds,query,scores,cuts)
    penalty=PenaltyStudy(ds)
    archive=Archive(validate=True)
    idx=read_index('test-'+ds,stamp)
    require(set(idx)=={s['id'] for s in query} and len(idx)==len(query),'incomplete test index')
    for i,s in enumerate(query,1):
        rec=idx[s['id']]
        row=read_row(rec)
        old=archive.get(s)
        require(row['stamp']==stamp and row['run']==run_dir('test-'+ds).name,'wrong prediction source')
        study.add(s,row,old,rec)
        penalty.add(s,old,row,sim=unpack_edges(row['neighbor_cosines']))
        if i%100==0:
            print('mechanisms',ds,i,len(query),time.time()-start,flush=True)
    return {**study.tables(),**penalty.tables()}

