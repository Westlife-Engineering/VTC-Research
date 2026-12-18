"""P5. Trace matched evidence coverage and first-answer changes, including losses."""
from collections import defaultdict
import time
import numpy as np

from common6 import ALL, require
from contract6 import read_row, unpack
from mechanism6 import order_tables, fraction_tables, auroc_rows, RANKS
import assess_static as st
from cache_maps import ORDERS, MAPS, open_column
from novel_routes import ARMS as NEW, DP, PATCH

BASES=('AP192','AN','AN16','ST','D1_neighbors_10','V','DINO192','PC_MAP_1','PC_MAP_5')
ENDPOINTS=(*BASES,st.BASE,st.ON,*NEW)
FIELDS=('a0','a2_block16','ap192',*PATCH,'field','question')


def trace(ds,phase,q,x,subset=None):
    """Read both sealed per-image records at the common input, then use their selected orders."""
    f=st.stages.read_index(phase,ds,st.cp.factor_stamp())
    ch=st.cf.index(phase,ds,st.cp.check())
    anchors=open_column(ds,phase,'order')
    raw=open_column(ds,phase,'input')
    cols=[ORDERS.index(a) for a in BASES]
    target=[st.ARMS.index(a) for a in ENDPOINTS]
    lookup=set(s['id'] for s in q)
    require(lookup==set(f)==set(ch) and len(lookup)==len(q),'unmatched inputs')
    for j in (range(len(q)) if subset is None else subset):
        s=q[j]
        item=read_row(ch[s['id']])
        require(s['sha256']==item['image'] and s['group_id']==item['group_id'] and
                s['category']==item['category'] and s['split']==item['split']==phase,'P5 raw trace')
        scores=x[j,target]
        diagnostics=item['diagnostics']
        if not s['gold']:
            yield j,diagnostics,None,None
            continue
        parent=read_row(f[s['id']])
        require(item['mapping']==parent['mapping'] and item['library']==parent['library']
                and item['parent_row']==parent['parent_row'] and item['image']==parent['image']
                and item['group_id']==parent['group_id'],'different parent rows')
        src={**parent['outputs'],**item['outputs']}
        orders=np.stack([*anchors[j,cols],*(src[a]['selection_order'] for a in ENDPOINTS[len(cols):])])
        require(np.array_equal(scores[len(cols):],[src[a]['s'] for a in ENDPOINTS[len(cols):]]),
                'misaligned static answers')
        field=np.stack([*(raw[j,MAPS.index(k)] for k in FIELDS[:3]),
                         *(unpack(diagnostics['maps'][k]) for k in FIELDS[3:])])
        require(field.shape==(len(FIELDS),576) and np.isfinite(field).all(),'field dimensions')
        yield j,diagnostics,orders,field


def summarize_metadata(ds,table):
    for category,rows in sorted(table.items()):
        n=len(rows)
        out=dict(dataset=ds,category=category,images=n,
            closest_differs=sum(r['patch']['nearest_image_index']!=0 for r in rows),
            soft_floor=sum(r['patch']['soft_tau_floored'] for r in rows),
            soft_tau_median=np.median([r['patch']['soft_tau_squared_l2'] for r in rows]),
            tie_repairs=sum(r['patch']['top5_boundary_repairs'] for r in rows),
            facility_value=np.mean([r['facility']['objective'] for r in rows]),
            facility_minimum=np.mean([r['facility']['min_coverage'] for r in rows]),
            max_coverage_error=max(r['cell']['CA_rank']['max_step_candidate_mass_error'] for r in rows),
            mean_penalty=np.mean([r['cell']['CA_rank']['sum_min'] for r in rows]),
            mean_selected_c=np.mean([r['cell']['CA_rank']['sum_c'] for r in rows]),
            mean_selected_c0=np.mean([r['cell']['CA_rank']['sum_c0'] for r in rows]),
            **{a+'_fallback_steps':sum(r['dpp'][a]['fallback_steps'] for r in rows) for a in DP},
            **{a+'_smallest_pivot':min(r['dpp'][a]['min_geometry_pivot'] for r in rows
                 if r['dpp'][a]['min_geometry_pivot'] is not None)
               if any(r['dpp'][a]['min_geometry_pivot'] is not None for r in rows) else '' for a in DP})
        yield out


def evidence(orders,fields,s):
    rank,first,common,_=order_tables(orders,ENDPOINTS.index('AP192'))
    ids,mass=s['target']
    area,hits,full=fraction_tables(rank,ids,mass)
    target=np.zeros(576,bool)
    target[np.asarray(ids,dtype=np.int64)]=True
    cell=auroc_rows(fields,target)
    peak=target[fields.argmax(1)]
    return dict(area=area,hits=hits,full=full,first=first,common=common,cell=cell,peak=peak)


def detail(measures,flags,names,ds):
    micro=np.asarray(names,bool)
    yes=flags[:,[st.ARMS.index(a) for a in ENDPOINTS]]
    require(len(micro)==len(yes)==len(measures) and micro.any(),'empty target traces')
    coverage=[]
    local=[]
    for part,mask in (('positive',np.ones(len(micro),bool)),('micro',micro)):
        data={k:np.stack([m[k] for m in measures])[mask] for k in measures[0]}
        n=mask.sum()
        for j,k in enumerate(FIELDS):
            use=np.isfinite(data['cell'][:,j])
            local.append(dict(dataset=ds,scope=part,field=k,n=n,usable=int(use.sum()),
                cell_auroc=data['cell'][use,j].mean() if use.any() else '',
                peak_hits=int(data['peak'][:,j].sum())))
        for i,arm in enumerate(ENDPOINTS):
            t=yes[mask,i]
            ref=yes[mask,0]
            gain,loss=t&~ref,ref&~t
            change=data['area'][:,i,-1]-data['area'][:,0,-1]
            more=change>1.e-10
            less=change< -1.e-10
            same=~(more|less)
            for j,k in enumerate(RANKS):
                all_cells=data['full'][:,i,j]
                row=dict(dataset=ds,scope=part,arm=arm,budget=int(k),images=n,
                      mean_area=data['area'][:,i,j].mean(),hit=int(data['hits'][:,i,j].sum()),
                      all_cells=int(all_cells.sum()),common_ap=data['common'][:,i,j].mean(),
                      same_set_ap=int((data['common'][:,i,j]==k).sum()),
                      same_order_ap=int((data['first'][:,i]>k).sum()),
                      retained_but_missed_at192=int((all_cells&~t).sum()),tp_at192=int(t.sum()),
                      gain=int(gain.sum()),loss=int(loss.sum()))
                for label,u in (('gain',gain),('loss',loss)):
                    for z,v in (('more',more),('same',same),('less',less)):
                        row[label+'_'+z+'_at192']=int((u&v).sum())
                require(row['hit']>=row['all_cells']>=row['retained_but_missed_at192']
                        and row['gain']-row['loss']==t.sum()-ref.sum() and
                        row['same_order_ap']<=row['same_set_ap'],'mismatched transitions')
                coverage.append(row)
    return dict(coverage=coverage,localization=local)


def report(phase,ds,q,x,cuts,quality):
    require(phase=='test','official test only')
    alarm=st.rs.alarms(q,x,st.ARMS,cuts)
    rows=[]
    keys=[]
    categories=defaultdict(list)
    for j,d,orders,fields in trace(ds,phase,q,x):
        categories[q[j]['category']].append(d)
        categories['ALL'].append(d)
        if orders is not None:
            rows.append(evidence(orders,fields,q[j]))
            keys.append(j)
        if (j+1)%250==0:
            print('trace',ds,j+1,len(keys),time.time(),flush=True)
    info=detail(rows,alarm[keys],[q[j].get('micro') for j in keys],ds)
    for row in info['coverage']:
        name='micro_tp' if row['scope']=='micro' else 'tp'
        require(row['tp_at192']==quality[row['arm']][name] and row['gain']==quality[row['arm']][name+'_plus']
                and row['loss']==quality[row['arm']][name+'_minus'],'different alarm')
    info['checks']=list(summarize_metadata(ds,categories))
    return info


def trial(q,x):
    prior=[i for i,s in enumerate(q) if s['gold']][:12]
    subset=sorted({*range(4),*prior})
    summary=[(j,d,evidence(o,v,q[j]) if o is not None else None)
             for j,d,o,v in trace('KSDD2','dev',q,x,subset)]
    require(len(summary)==len(subset) and len([v for j,d,v in summary if v])>=12,'short trial')
    rows=list(summarize_metadata('KSDD2',dict(ALL=[d for j,d,v in summary])))
    require(len(rows)==1 and rows[0]['images']==len(subset),'trial summary')
