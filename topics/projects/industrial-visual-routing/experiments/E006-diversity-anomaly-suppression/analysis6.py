"""E006 score-only analysis from immutable score matrices, maps, trajectories and group IDs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import io
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from common6 import (ALL, ANCHORS, DIRECT, DS, EXTERNAL, HERE, HISTORY, INDUSTRIAL, R, ROOT, SELECTORS,
                     STUDY, allocate, cohort, csv_rows, digest, encode, hashfile, load, p, publish, put,
                     require, run_dir, sha)
from contract6 import check, QWEN_NEW, read_row
import expert_ledger6
from history6 import Archive
import mechanism6
import readout6
from stage6 import load_scores, read_index, ready
from statistics6 import analyze, read_calibration, TABLE_COLUMNS
from stats_tables6 import append_transitions
from stats_bootstrap6 import METRICS

SOURCE=('analysis6.py','layouts6.py','mechanism6.py','penalty6.py','readout6.py','expert_ledger6.py')
CONTROLS=tuple([r['id'] for r in STUDY if r['role']=='control' and r['source']=='new']+
               [r['id'] for r in INDUSTRIAL])
GRID={c['id']:c for c in STUDY+INDUSTRIAL}
N_TEST={'VisA':2162,'MVTec':1725,'KSDD2':1004}
PUBLIC_SKIP={'all_pair_intervals','expert_shards','expert_attempts','beta_timing'}
GROUP={'coverage','selection_order','entry_equivalence','map_by_product','localization',
       'localization_to_alarm','spatial','layout_quality','coverage_by_product','mmr_scaling',
       'selector_checks','coverage_transitions','mechanism_audit','cases','layouts'}


def results_path(name):
    if name in GROUP or name.startswith(('beta_','readout_')):
        sub='mechanisms'
    elif name.startswith('expert_'):
        sub='experts'
    elif name in ('quality','comparison','development','paired_intervals','stability','screening',
                  'anchor_controls','curves','measurements'):
        sub=''
    else:
        sub='statistics'
    return HERE/'results'/sub/(name+'.csv')


def source_snapshot(names,verify=False):
    files={n:hashfile(HERE/n) for n in names}
    path=R/'code'/('analysis-'+digest(files))
    if not verify:
        path.mkdir(exist_ok=True,parents=True)
    require(path.is_dir(),'missing source snapshot')
    for n,h in files.items():
        if not verify and not (path/n).exists():
            (path/n).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(HERE/n,path/n)
            (path/n).chmod(0o400)
        require((path/n).is_file() and hashfile(path/n)==h,'missing or changed postprocessing source')
    return dict(path=str(path),files=files,sha256=digest(files))


def tabulate(data):
    require(data,'empty table')
    fields=list(dict.fromkeys(k for row in data for k in row))
    output=io.StringIO(newline='')
    writer=csv.DictWriter(output,fieldnames=fields,lineterminator='\n')
    writer.writeheader()
    for row in data:
        for value in row.values():
            if isinstance(value,(float,np.floating)):
                require(math.isfinite(value),'nonfinite number must be a documented missing value')
            require(not isinstance(value,(list,tuple,dict,set,np.ndarray)),'non-scalar cell')
        writer.writerow(row)
    return output.getvalue().encode('utf8')


def checked_csv(path,data,verify=False):
    raw=tabulate(data)
    if not path.exists() and not verify:
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open('xb') as fp:
            fp.write(raw)
    require(hashfile(path)==sha(raw),f'table changed: {path}')
    return dict(rows=len(data),bytes=len(raw),sha256=sha(raw))


def keyed(rows,*fields):
    out={}
    for row in rows:
        key=tuple(row[k] for k in fields)
        if len(fields)==1:
            key=key[0]
        require(key not in out, f'duplicate row {key}')
        out[key]=row
    return out


def add_reference_pairs(stats,ds,query,scores,cuts):
    """Fill control-vs-reference contrasts from the very same bootstrap draws."""
    old=keyed(stats['paired_intervals'],'left','right')
    every=keyed(stats['all_pair_intervals'],'left','right')
    require(len(every)==len(ALL)*(len(ALL)-1)//2,'incomplete pairs')
    supplemental=[]
    for a in ALL:
        for b in ('ST','AN','D','V','AP192'):
            if a==b or (a,b) in old:
                continue
            if (a,b) in every:
                row=every[a,b]
            else:
                prior=every[b,a]
                row=dict(prior,left=a,right=b)
                for metric in METRICS:
                    for dest,src in (('low','high'),('high','low'),('delta','delta')):
                        value=prior[metric+'_'+src]
                        row[metric+'_'+dest]=-value if value is not None else None
            stats['paired_intervals'].append(row)
            supplemental.append((a,b))
    y=np.array([0 if not s['gold'] else (1 if s['micro'] else 2) for s in query])
    alarm=scores>np.array([[cuts[s['category']][a] for a in ALL] for s in query])
    append_transitions(stats['transitions'],ds,ALL,supplemental,{},alarm,y)


def validate_scores(ds,query,scores,cuts,stats,focus):
    """Second reduction checks every cell of the overall table, without relying on the bootstrap."""
    from stage6 import development
    by_cat=defaultdict(list)
    for i,s in enumerate(query):
        by_cat[s['category']].append(i)
    report=keyed(stats['quality'],'category','arm')
    require(len(report)==(len(by_cat)+1)*64 and len(stats['thresholds'])==len(by_cat)*64,'quality scope')
    at={a:Counter() for a in ALL}
    roc,ap=defaultdict(list),defaultdict(list)
    for cat,ids in by_cat.items():
        samples=[query[i] for i in ids]
        m=scores[ids]
        raw=development(samples,m)
        pos=np.array([bool(s['gold']) for s in samples])
        micro=np.array([bool(s.get('micro',False)) for s in samples])
        for j,a in enumerate(ALL):
            item=report[cat,a]
            alarm=m[:,j]>cuts[cat][a]
            counts=dict(normal=int((~pos).sum()),positive=int(pos.sum()),micro=int(micro.sum()),
                        micro_tp=int(alarm[micro].sum()),tp=int(alarm[pos].sum()),fp=int(alarm[~pos].sum()))
            require(all(item[k]==v for k,v in counts.items()) and
                    all(np.isclose(item[k],v,atol=1.e-13,rtol=1.e-13) for k,v in raw[a].items()),
                    'per-product score disagreement')
            at[a].update(counts)
            roc[a].append(raw[a]['auroc'])
            ap[a].append(raw[a]['ap'])
    for a in ALL:
        row=report['ALL',a]
        require(all(row[k]==v for k,v in at[a].items()) and
                math.isclose(row['auroc'],np.mean(roc[a]),abs_tol=1e-13,rel_tol=1e-13)
                and math.isclose(row['ap'],np.mean(ap[a]),abs_tol=1e-13,rel_tol=1e-13),
                f'aggregate mismatch {ds} {a}')
    old={row['arm']:row for row in csv_rows(p.HERE/'results/quality.csv') if row['dataset']==ds}
    for a in HISTORY:
        cur=report['ALL',a]
        require(all(math.isclose(cur[k],float(old[a][k]),abs_tol=1.e-13,rel_tol=1.e-13)
                for k in ('micro_tp','tp','fp','auroc','recall','micro_recall','fpr','micro_at_05')),
                f'historical quality {a}')
    pairs=keyed(stats['paired_intervals'],'left','right')
    transitions=keyed(stats['transitions'],'left','right','subset')
    require(len(transitions)==3*len(pairs) and
            all((a,b) in pairs for a in focus for b in CONTROLS),'incomplete comparator set')
    for (a,b),rec in pairs.items():
        for subset,metric in [('micro','micro_tp'),('normal','fp'),('positive','tp')]:
            events=transitions[a,b,subset]
            delta=at[a][metric]-at[b][metric]
            require(delta==rec[metric+'_delta']==events['alarm_delta']
                    and events['rescued']-events['lost']==(-delta if subset=='normal' else delta),
                    'transition arithmetic')
        for metric in ('auroc','ap','micro_recall','recall','fpr'):
            require(rec[metric+'_valid']==2000 and math.isclose(
                    rec[metric+'_delta'],report['ALL',a][metric]-report['ALL',b][metric],abs_tol=1e-13),
                    'unmatched bootstrap rows')
    if ds=='VisA':
        require(len(stats['stability'])==12 and len(stats['screening'])==46*13,'screening scope')
        checks=keyed(stats['readout_stability'],'arm')
        for row in stats['screening']:
            if row['omitted']!='ALL':
                continue
            a=row['arm']
            valid=lambda b: (at[a]['micro_tp']>at[b]['micro_tp'] and at[a]['fp']<=at[b]['fp']+9 and
                             np.mean(roc[a])>=np.mean(roc[b])-.005-1e-15)
            expected=('pass' if valid('AN') else 'st_only') if valid('ST') else 'fail'
            checked=checks[a]
            require(row['status']==expected==checked['frozen_status'] and
                    checked['omit_pass']==sum(r['arm']==a and r['status']=='pass' and r['omitted']!='ALL'
                                               for r in stats['screening']),'independent screening')
    return dict(dataset=ds,arms=len(ALL),products=len(by_cat),test_images=len(query),
                cells=(len(by_cat)+1)*64,paired_rows=len(pairs),transition_rows=len(transitions),
                focus_control_pairs_checked=len(focus)*len(CONTROLS),historical_equal=5,bootstrap_reps=2000)


def operational_cost(ds):
    """Per-query logical inputs. A shared prefill is never inferred for different arms."""
    banks=cohort(ds,'cal')[0]
    output={}
    for a in ALL:
        spec=GRID[a]
        qwen=a not in DIRECT
        entry=(576 if a=='D' else 192) if qwen else None
        patches=a in ('PatchCore224','PC_MAP_1','PC_MAP_5')
        dino=a in ('AnomalyDINO672','DINO192')
        # Product templates or their fitted statistics are cached. This is the
        # reference set of the active product, not a batch of live image inputs.
        per_product=[0 if a in ('D','V','ADORE_SINGLE','ADORE_RANK') else
                     1 if a=='SETS_VLM' else len(rows) for rows in banks.values()]
        block=None
        if a in ('AN16','AP192','ADORE_RANK') or a.startswith('A3_'):
            block=16
        elif a.startswith('A2_'):
            block=int(spec['value'])
        output[a]=dict(dataset=ds,arm=a,role=spec.get('role','external'),family=spec.get('family','external'),
                    source='reuse_verified' if a in HISTORY else 'new',dataset_reference_images=sum(per_product),
                    product_reference_min=min(per_product),product_reference_max=max(per_product),
                    cached_reference_reencodes_per_query=0,
                    qwen_forward=int(qwen),qwen_side=672 if qwen else None,vision_blocks=32 if qwen else None,
                    tapped_block=block,qwen_merger=576 if qwen else None,entry_rows=entry,
                    text_positions=37 if qwen else None,all_lm_layers=28 if qwen else None,
                    prefill_kv_bytes=(37+entry)*28*2*4*128*2 if qwen else None,
                    expert='WR50' if patches else 'DINOv2-S' if dino else '',
                    expert_side=224 if patches else 672 if dino else None,
                    expert_pixels=224**2 if patches else 672**2 if dino else 0,
                    full_visual_passes=int(qwen)+int(dino or patches))
    return output


def build_control_table(ds,tables,focus):
    q=keyed((x for x in tables['quality'] if x['category']=='ALL'),'arm')
    shifts=keyed(tables['transitions'],'left','right','subset')
    pairs=keyed(tables['paired_intervals'],'left','right')
    cost=keyed(tables['logical_inputs'],'arm')
    by_sys={r['arm']:r for r in tables['expert_system_cost'] if r['phase']=='test' and r['category']=='ALL'}
    require(set(by_sys)==set(DIRECT+EXTERNAL),'external cost coverage')
    for left in focus:
        for right in CONTROLS:
            pair=pairs[left,right]
            item=dict(dataset=ds,left=left,right=right,role=GRID[left]['role'],left_micro_tp=q[left]['micro_tp'],
                      right_micro_tp=q[right]['micro_tp'],left_fp=q[left]['fp'],right_fp=q[right]['fp'],
                      left_macro_auroc=q[left]['auroc'],right_macro_auroc=q[right]['auroc'])
            for metric in ('micro_tp','fp','auroc','ap','micro_recall','recall','fpr'):
                for key in ('delta','low','high'):
                    item[metric+'_'+key]=pair[metric+'_'+key]
            for subset in ('micro','positive','normal'):
                t=shifts[left,right,subset]
                item[subset+'_rescued']=t['rescued']
                item[subset+'_lost']=t['lost']
            for arm,side in ((left,'left'),(right,'right')):
                for k in ('qwen_forward','entry_rows','prefill_kv_bytes','expert','expert_pixels',
                          'dataset_reference_images','product_reference_min','product_reference_max',
                          'cached_reference_reencodes_per_query','tapped_block','full_visual_passes'):
                    item[side+'_'+k]=cost[arm][k]
            item['expert_pixels_delta']=cost[left]['expert_pixels']-cost[right]['expert_pixels']
            item['visual_passes_delta']=cost[left]['full_visual_passes']-cost[right]['full_visual_passes']
            item['kv_bytes_delta_if_both_qwen']=(cost[left]['prefill_kv_bytes']-cost[right]['prefill_kv_bytes']
                                                if cost[right]['qwen_forward'] else None)
            item['right_external_encode_search_s']=sum(by_sys[right][k] for k in (
                'query_encode_worker_s','query_search_worker_s')) if right in by_sys else 0.
            yield item


def score_tables(ds,stamp,prior_passes):
    ctag,ttag='cal-'+ds,'test-'+ds
    cal,normal=load_scores(ctag,stamp)
    test,pred=load_scores(ttag,stamp)
    require(len(test)==N_TEST[ds] and len(set(s['id'] for s in cal+test))==len(cal)+len(test),'sample count')
    cuts=read_calibration(run_dir(ctag)/'cuts.json')
    require(cuts.digest==load(run_dir(ctag)/'accepted.json')['calibration_sha256'],'stale thresholds')
    print('bootstrap',ds,len(cal),len(test),time.time(),flush=True)
    table=analyze(cuts,cal,normal,test,pred,reps=2000,seed=42,all_pairs=True,focus_arms=prior_passes)
    passing=[r['arm'] for r in table['screening'] if r['omitted']=='ALL' and r['status']=='pass']
    if ds!='VisA':
        passing=list(prior_passes)
    focus=list(dict.fromkeys([*ANCHORS,*passing]))
    add_reference_pairs(table,ds,test,pred,cuts.cuts)
    table.update(readout6.tables(cuts,cal,normal,test,pred,focus_arms=passing))
    table['score_audit']=[validate_scores(ds,test,pred,cuts.cuts,table,focus)]
    print('gates verified',ds,'VisA passes',passing,time.time(),flush=True)
    table['logical_inputs']=list(operational_cost(ds).values())
    for phase in (('dev','cal','test') if ds=='KSDD2' else ('cal','test')):
        print('audit experts',ds,phase,time.time(),flush=True)
        for k,rows in expert_ledger6.tables(ds,phase,verify=True).items():
            table.setdefault(k,[]).extend(rows)
    table['anchor_controls']=list(build_control_table(ds,table,focus))
    table.update(mechanism6.tables(ds,test,pred,cuts.cuts,stamp))
    table['by_product']=[r for r in table['quality'] if r['category']!='ALL']
    table['quality']=[r for r in table['quality'] if r['category']=='ALL']
    for row in table['coverage_transitions']:
        ref=next(r for r in table['transitions'] if (r['left'],r['right'],r['subset'])==
                 (row['left'],row['right'],row['subset']))
        require(row['rescued']==ref['rescued'] and row['lost']==ref['lost'],'coverage alarm mismatch')
    table['layouts']=[r for r in load(run_dir('layouts')/'accepted.json')['rows'] if r['dataset']==ds]
    if ds=='KSDD2':
        dev=load(run_dir('dev')/'accepted.json')
        table['development']=[dict(dataset=ds,arm=a,images=dev['images'],**dev['diagnostic'][a]) for a in ALL]
    return table,passing


def accepted_table(tag,name):
    folder=run_dir(tag)
    receipt=load(folder/'accepted.json')
    path=folder/receipt['attempt']/(name+'.csv')
    item=receipt['tables'][name]
    require(hashfile(path)==item['sha256'] and path.stat().st_size==item['bytes'],'corrupt scored table')
    records=csv_rows(path)
    require(len(records)==item['rows'],'missing table rows')
    return records


def run(ds,verify=False):
    start=time.time()
    stamp=check()
    parents=['test-'+ds,'cal-'+ds,'expert-test-'+ds,'layouts','history','dev']
    passes=[]
    if ds!='VisA':
        parents.append('analysis-VisA')
        passes=load(run_dir('analysis-VisA')/'accepted.json')['visA_passes']
    require(all(ready(t) for t in parents),'unaccepted dataset')
    snapshot=source_snapshot(SOURCE,verify)
    tag='analysis-'+ds
    if verify:
        require(ready(tag),'verification needs a sealed table')
        folder=run_dir(tag)
        require(load(folder/'config.json')['scope']['snapshot']==snapshot,'scoring snapshot changed')
    else:
        folder=allocate(tag,[run_dir(t).name for t in parents],stamp=stamp,snapshot=snapshot,
                         prior={t:hashfile(run_dir(t)/'accepted.json') for t in parents},
                         calibration=hashfile(run_dir('cal-'+ds)/'cuts.json'),bootstrap=2000,seed=42,
                         dataset=ds,focus_from_visA=passes)
        if (folder/'accepted.json').exists():
            print('Already accepted',folder)
            return
    cfg=load(folder/'config.json')['scope']
    require(cfg['stamp']==stamp and
            all(hashfile(run_dir(t)/'accepted.json')==cfg['prior'][t] for t in parents)
            and hashfile(run_dir('cal-'+ds)/'cuts.json')==cfg['calibration'],'changed parent records')
    receipt=folder/'accepted.json'
    if verify:
        out=folder/load(receipt)['attempt']
    else:
        out=folder/f'attempt-{1+len(list(folder.glob("attempt-*"))):03d}'
        out.mkdir()
        put(out/'start.json',dict(time=start,command=sys.orig_argv,snapshot=snapshot))
    table,passing=score_tables(ds,stamp,passes)
    files={}
    for name,rows in table.items():
        if rows:
            files[name]=checked_csv(out/(name+'.csv'),rows,verify)
    require(snapshot==source_snapshot(SOURCE,True) and stamp==check(),'analysis files changed during run')
    if verify:
        info=load(receipt)
        require(info['tables']==files and info['visA_passes']==passing,'reconstructed analysis differs')
    else:
        put(receipt,dict(tables=files,attempt=out.name,start=start,end=time.time(),visA_passes=passing,
                         stamp=stamp,dataset=ds,snapshot=snapshot),pretty=True)
    print('Analysis verified',ds,folder.name,len(files),'tables',time.time()-start,flush=True)


def export(verify=False):
    require(all(ready('analysis-'+ds) for ds in DS),'waiting for complete comparisons')
    records=defaultdict(list)
    for ds in DS:
        tag='analysis-'+ds
        for name in load(run_dir(tag)/'accepted.json')['tables']:
            if name not in PUBLIC_SKIP:
                records[name].extend(accepted_table(tag,name))
        micro=[r for r in accepted_table(tag,'beta_timing') if r['subset']=='micro']
        require(len(micro)==16*192,'incomplete beta trajectories')
        records['beta_timing_micro'].extend({k:r[k] for k in
            ('dataset','subset','arm','images','pick','mean_beta','mean_deduction','mean_cumulative_deduction')}
            for r in micro)
    written={}
    for name,rows in sorted(records.items()):
        if name in ('expert_regression','expert_assets'):
            # Each of the seven phase audits independently rechecks the same
            # upstream comparison. Report unique checks and their audit count.
            merged=Counter(encode({k:v for k,v in r.items() if k not in ('dataset','phase')}) for r in rows)
            require(set(merged.values())=={7} and (name!='expert_regression' or len(merged)==2),
                    'inconsistent expert audit evidence')
            rows=[dict(**json.loads(raw),audited_phases=n) for raw,n in merged.items()]
        path=results_path(name)
        written[str(path.relative_to(HERE))]=checked_csv(path,rows,verify)
    require(len(records['quality'])==192 and len(records['by_product'])==28*64 and
            len(records['thresholds'])==28*64 and len(records['development'])==64,'export scope')
    print('Verified export',len(written),'CSVs',sum(f['bytes'] for f in written.values()),'bytes')
    return written


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset',choices=[*DS,'export'])
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    if args.dataset=='export':
        export(args.verify)
    else:
        run(args.dataset,args.verify)

