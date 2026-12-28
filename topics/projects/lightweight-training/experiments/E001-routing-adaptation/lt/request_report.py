"""Generate portable timing tables after CPU-only evidence and cross-group replay."""
import argparse
import csv
import io
from collections import Counter, defaultdict
from itertools import combinations
import os
from pathlib import Path

import numpy as np

from .records import EXP, digest, labels, read
from .request_audit import Parity, compare_incomplete, lines, receipt, replay
from .request_protocol import CATALOG
from .score_io import check
from .timing_brief import telemetry
from .timing_panel import SEED, timing_panel


def profile(x):
    if 'transport' in x:
        from .request_transport import windows
        trace = x['transport']
        components = windows(trace['events'],trace['host'],x['arm'].endswith('.tower'))
        return {'elapsed':x['elapsed_ns']/1e6, **{'transport.'+k:v for k,v in components.items()}}
    report = x['stages']
    marks = ['query_prep','query_vision']
    if x['kr']:
        marks.append('reference_prep')
    marks.extend(['reference_vision','route'])
    if x['kr']:
        marks.extend(['pack_pre','adapter'])
    marks.extend(['pack_post','prefill','head_id','decode','decoded'])
    row = {'elapsed':x['elapsed_ns']/1e6}
    for kind in ('stream','host'):
        values = report[kind]
        check(list(values)==marks and min(values.values())>=0, 'incorrect stage sequence')
        total = sum(values.values())
        if kind=='stream':
            check(abs(total-report['span_ms'])<.004+2e-6*total,'CUDA event closure')
        for k,v in values.items():
            row[kind+'.'+k] = v
        for k,parts in dict(query=['query_prep','query_vision'],
                            reference=['reference_prep','reference_vision'],
                            pack=['pack_pre','adapter','pack_post'],
                            lm=['prefill','head_id','decode','decoded'],
                            first_lm=['prefill','head_id'],
                            route_pack=['route','pack_pre','adapter','pack_post'],
                            selection_first_lm=['route','pack_pre','adapter','pack_post','prefill','head_id'],
                            decode_text=['decode','decoded']).items():
            row[kind+'.'+k] = sum(values.get(p,0) for p in parts)
        row[kind+'.residual'] = row['elapsed']-total
    return row


def stages(names, data, n=192, repeats=3, draws=2000):
    """One complete within-workpiece contrast per clock and per phase."""
    profiles = {(x['index'],x['repeat'],x['arm']):profile(x) for x in data}
    keys = list(next(iter(profiles.values())))
    check(len(profiles)==len(data)==n*repeats*len(names) and all(list(x)==keys for x in profiles.values()),
          'unmatched stage labels')
    cube = np.array([[[list(profiles[i,r,a].values()) for a in names] for r in range(repeats)] for i in range(n)])
    check(np.isfinite(cube).all(), 'invalid durations')
    weights = np.zeros((draws,n))
    ids = np.random.default_rng(SEED).integers(n,size=(draws,n))
    np.add.at(weights,(np.arange(draws)[:,None],ids),1/n)
    for i,j in combinations(range(len(names)),2):
        base,arm = cube[:,:,i],cube[:,:,j]
        delta = arm-base
        lower,upper = np.percentile(weights@delta.mean(1),[2.5,97.5],axis=0)
        for col,stage in enumerate(keys):
            before,after = base[:,:,col],arm[:,:,col]
            yield dict(reference=names[i],arm=names[j],stage=stage,reference_mean_ms=before.mean(),
                       mean_ms=after.mean(),delta_ms=delta[:,:,col].mean(),lo=lower[col],hi=upper[col],
                       **{f'repeat_{r}_delta_ms':v for r,v in enumerate(delta[:,:,col].mean(0))})


def add_legacy(d, tables):
    """T4 and T5 stop at the first ID without a language KV cache."""
    from .timing_stages import verify
    from .timing_reference import audit
    c, _, _, job = receipt(d)
    group = c['label']
    meta = read(d/'timing_inputs.json')
    names = meta['arms']
    job.update(telemetry(lines(d/'device.jsonl'),meta,job['gpu'],len(names)))
    stats = read(d/'latency.json')
    if group=='T4':
        report = verify(d)
        job.update(suite='first-stages',exact=report['replay_exact'])
        for x in report['contrasts']:
            if x['field']=='all':
                tables['stages'].append(dict(group=group,reference=x['reference'],arm=x['arm'],stage=x['stage'],
                    reference_mean_ms=x['before_ms'],mean_ms=x['after_ms'],delta_ms=x['delta_ms'],
                    lo=x['lo'],hi=x['hi'], **{f'repeat_{j}_delta_ms':v for j,v in enumerate(x['repeat_ms'])}))
    else:
        report = audit(d)
        job.update(suite='first',exact=report['replay_exact'],
                   **{'setup_'+k:v for k,v in report['preparation'].items()})
        for x in report['paired']:
            tables['pairs'].append(dict(group=group,metric='first_no_kv',**x))
    for x in stats['quality']:
        p50,p95 = (next(s['ms'] for s in stats['rows'] if s['percentile']==p and s['arm']==x)
                   for p in ('p50','p95'))
        tables['arms'].append(dict(group=group,arm=x,side=448,kq=int(x.split('_')[-1]),kr=16,
                                   suite=job['suite'],requests=576,first_no_kv_p50_ms=p50,
                                   first_no_kv_p95_ms=p95,**stats['quality'][x]))
    tables['jobs'].append(job)
    return job


def by_visibility(one, measured):
    """Use each question's option map. Letter order varies, including the binary menu."""
    outcomes = Counter()
    for x in one:
        spec = measured[x['index']]
        state,f = spec['visibility'],spec['field']
        q = spec['questions'][f]
        check(q['question_id']==x['qid'] and q['answer']==x['answer'] and f==x['field'], 'wrong question')
        options = q['option_ids']
        absent = 'No' if f=='vis' else 'no-visible-defect'
        check(list(options.values()).count(absent)==1 and (options[x['answer']]==absent)==(state!='visible'),
              'inconsistent visibility label')
        positive = x['pred'] in options and options[x['pred']]!=absent
        for prefix in (state,state+'_'+f):
            outcomes[prefix+'_n'] += 1
            outcomes[prefix+'_correct'] += int(x['pred']==x['answer'])
            outcomes[prefix+'_positive'] += int(positive)
            outcomes[prefix+'_invalid'] += int(x['pred'] not in options)
    for state,n in [('visible',96),('normal',48),('invisible',48)]:
        check(outcomes[state+'_n']==n and outcomes[state+'_vis_n']==n//4,'unbalanced coverage')
    return {k:v for k,v in outcomes.items() if k.count('_')==1 or '_vis_' in k or
            (k.startswith('visible_') and k.endswith('_correct'))}


def outcomes(row, records, arm, models, suite, measured):
    by_rank = [np.median([x['elapsed_ns'] for x in records if x['order']==i])/1e6
               for i in sorted({x['order'] for x in records})]
    one = [x for x in records if x['repeat']==0]
    def counts(key):
        return ' '.join(f'{k}={v}' for k,v in sorted(Counter(x[key] for x in one).items()))
    info = dict(suite=suite,side=records[0].get('side',448),kq=arm['k'],kr=arm['kr'],model=arm['key'],
                parameters=models[arm['key']]['parameters'],branches=counts('branch'),
                output_histogram=counts('generated'),order_p50_min_ms=min(by_rank),order_p50_max_ms=max(by_rank),
                detokenize_mean_ms=np.mean([(x['elapsed_ns']-x['last_ns'])/1e6 for x in records]))
    info.update(by_visibility(one,measured))
    for j in range(3):
        repeat = [x['elapsed_ns']/1e6 for x in records if x['repeat']==j]
        check(len(repeat)==len(measured),'incomplete repeat')
        for q,value in zip((50,95),np.percentile(repeat,[50,95])):
            info[f'e2e_repeat_{j}_p{q}_ms'] = value
    if suite!='fixed8':
        info.update(bare_letters=sum(x['text'].strip()==x['pred'] and bool(x['pred']) for x in one),
                    with_period=sum(x['text'].strip()==x['pred']+'.' and bool(x['pred']) for x in one))
    if suite=='overlap':
        times = [v['transport']['events'] for v in records]
        info.update(copy_ends_before_blocks=sum(t['copy_done']<=t['block_start'] for t in times),
                    copy_within_blocks=sum(t['block_start']<=t['copy_start']
                                           and t['copy_done']<=t['block_done'] for t in times),
                    copy_min_lead_ms=min(t['block_start']-t['copy_done'] for t in times),
                    max_join_wait_ms=max(t['joined']-t['ready'] for t in times))
    if suite=='file':
        access = np.array([[v['archive'][k] for k in ('read_ns','jpeg_ns')] for v in records])/1e6
        info.update(read_mean_ms=access[:,0].mean(),jpeg_mean_ms=access[:,1].mean(),
                    file_p50_ms=np.median(access.sum(1)),file_p95_ms=np.percentile(access.sum(1),95),
                    file_bytes_mean=np.mean([x['archive']['source_bytes'] for x in records]))
    if suite=='fixed8':
        # Text after the first ID is not a natural answer.
        row = {k:v for k,v in row.items() if 'text_correct' not in k}
    return dict(**row,**info)


def product_sensitivity(data, names, products, draws=2000):
    """Secondary analysis. Re-sample whole products, retaining all questions and repeats."""
    buckets = defaultdict(list)
    for i,k in enumerate(products):
        buckets[k].append(i)
    check(len(buckets)==24 and {len(v) for v in buckets.values()}=={8},'product panel')
    ids = np.array([buckets[k] for k in sorted(buckets)])
    cube = np.full((len(products),3,len(names)), np.nan)
    quality = np.full((len(products),len(names)), np.nan)
    for x in data:
        i,j,r = x['index'],names.index(x['arm']),x['repeat']
        cube[i,r,j] = x['elapsed_ns']/1e6
        if r==0:
            quality[i,j] = int(x['pred']==x['answer'])
    check(np.isfinite(cube).all() and np.isfinite(quality).all(),'incomplete product panel')
    times = cube[ids].reshape(len(ids),-1,len(names))
    counts = quality[ids].sum(1)
    distribution = np.percentile(times,[50,95],axis=1)
    rng = np.random.default_rng(SEED+1)
    boot, wins = [],[]
    for begin in range(0,draws,32):
        indices = rng.integers(len(ids),size=(min(draws-begin,32),len(ids)))
        boot.append(np.percentile(times[indices],[50,95],axis=(1,2)))
        wins.append(counts[indices].sum(1))
    boot = np.concatenate(boot,axis=1)
    wins = np.concatenate(wins)
    result = {}
    for i,j in combinations(range(len(names)),2):
        net = counts[:,j]-counts[:,i]
        for p,t in enumerate(('p50','p95')):
            x,y = boot[p,:,i],boot[p,:,j]
            lo,hi = np.percentile(y-x,[2.5,97.5])
            sl,sh = np.percentile(x/y,[2.5,97.5])
            before,after = distribution[p,:,i],distribution[p,:,j]
            cell = dict(faster_products=int((after<before).sum()),cluster_delta_lo=lo,
                        cluster_delta_hi=hi,cluster_speedup_lo=sl,cluster_speedup_hi=sh)
            if not p:
                qlo,qhi = np.percentile(wins[:,j]-wins[:,i],[2.5,97.5])
                cell.update(net_correct=int(net.sum()),cluster_net_lo=qlo,cluster_net_hi=qhi,
                            more_correct_products=int((net>0).sum()),fewer_correct_products=int((net<0).sum()))
            result[names[i],names[j],t] = cell
    return result


def compile_tables(groups):
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    check(len(groups)==len(set(groups)),'duplicate label')
    tables = defaultdict(list)
    interrupted = [r for r in lines(EXP/'results'/'runs.jsonl') if r['label'] in groups
                   and r['status'] in ('incomplete','failed')]
    parity = Parity()
    measured = timing_panel()[1]
    products = [x['category'] for x in measured]
    for d in labels(*groups):
        if read(d/'config.json')['label'] in ('T4','T5'):
            job = add_legacy(d,tables)
        else:
            job,c,models,data,report = replay(d,parity)
            tables['jobs'].append(job)
            group,suite = c['label'],c['suite']
            if suite not in ('pilot','bank_build'):
                names = [a['name'] for a in c['timing_arms']]
                for x,a in zip(report['summary'],c['timing_arms'],strict=True):
                    subset = [y for y in data if y['arm']==x['arm']]
                    tables['arms'].append(dict(group=group,**outcomes(x,subset,a,models,suite,measured)))
                if suite in ('stages','overlap'):
                    tables['stages'].extend(dict(group=group,**x) for x in stages(names,data))
                else:
                    sensitivity = product_sensitivity(data,names,products)
                    transitions = {(r['reference'],r['arm'],r['criterion']):r for r in report['transitions']}
                    for row in report['contrasts']:
                        pair = dict(group=group,**row)
                        for kind in ('first','text'):
                            if suite=='fixed8' and kind=='text':
                                continue
                            trans = transitions[row['reference'],row['arm'],kind]
                            pair.update({kind+'_'+k:trans[k] for k in ('rescued','lost')})
                        if row['metric']=='e2e':
                            pair.update(sensitivity[row['reference'],row['arm'],row['percentile']])
                            if row['percentile']=='p50':
                                check(pair['first_rescued']-pair['first_lost']==pair['net_correct'],
                                      'product scores and transitions disagree')
                        tables['pairs'].append(pair)
        for attempt in interrupted:
            if attempt['label']==job['group']:
                tables['jobs'].append(compare_incomplete(d,attempt))
        print(job['group'],job['measured'],job['checked'],round(job['seconds'],2),flush=True)
    return tables


def csv_text(rows):
    buffer = io.StringIO()
    fields = list(dict.fromkeys(k for r in rows for k in r))
    writer = csv.DictWriter(buffer,fields,lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k:format(v,'.11g') if isinstance(v,float) else v for k,v in row.items()})
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--groups',nargs='+',help='audit just these groups without writing tables')
    parser.add_argument('--output',type=Path,help='destination for a full replay, no overwrite')
    args = parser.parse_args()
    full = ['T4','T5',*read(EXP/'configs'/CATALOG)['groups']]
    check(not args.groups or not args.output,'partial replay writes no files')
    tables = compile_tables(args.groups or full)
    if args.groups:
        return
    target = args.output or EXP/'results'/'timing'
    target.mkdir(exist_ok=True,parents=True)
    for name, data in tables.items():
        content = csv_text(data)
        path = target/(name+'.csv')
        if path.exists():
            check(path.read_bytes()==content.encode(), 'table differs: '+path.name)
        else:
            with path.open('x') as f:
                f.write(content)
        print(path.name,len(data),digest(path))


if __name__=='__main__':
    main()
