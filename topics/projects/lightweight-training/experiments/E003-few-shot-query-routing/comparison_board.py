"""Build the offline paired comparison view from checked-in aggregate tables only."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
FIELDS = ('k','shot','visible_joint','normal_fpr','invisible_fpr','visible_recall',
          'visible_type','visible_loc','visible_type_without_none','visible_loc_without_none',
          'threshold_visible_recall','threshold_normal_fpr','threshold_invisible_fpr','invalid_answers')
LIMITS = (256,4,96,48,48,96,96,96,96,96,96,48,48,576)
REPEATS = {'options': ('main','options'), 'support': ('main','support'),
           'batch': ('main','b1'), 'seeds': ('main','s43','s44')}


def check(yes, message):
    if not yes:
        raise ValueError(message)


def read(source, meta, file):
    path = source/file
    check(sha256(path.read_bytes()).hexdigest() == meta['outputs'][file], f'changed {path}')
    with path.open() as stream:
        return list(csv.DictReader(stream))


def key(arm):
    check(re.fullmatch(r'k(?:16|64|256)\.[a-zA-Z0-9_]+',arm), 'unexpected name '+arm)
    return arm


def point(r):
    arm = key(r['arm'])
    counts = [int(r[k]) for k in FIELDS]
    check(all(0 <= x <= y for x,y in zip(counts,LIMITS)), f'out of range {arm}')
    check(arm.startswith(f'k{counts[0]}.') and counts[1] in (1,2,4), 'budget')
    check(counts[2] <= min(counts[5:8]), 'joint cannot exceed constituents')
    auc = float(r['auroc'])
    check(0 <= auc <= 1, 'AUROC')
    return counts+[round(auc,5),float(r['threshold'])]


def add_condition(store, name, rows, link):
    target=store.setdefault(name,{})
    check(len({r['arm'] for r in rows})==len(rows), f'duplicate arm in {link}')
    for r in rows:
        a = r['arm']
        y = point(r)
        check(target.setdefault(a,[y,link])[0]==y, f'inconsistent {name}/{a}: {link}')


def tie_summary(r, x, y, transitions):
    counts = []
    check(int(r['n']) == 96, 'tie denominator')
    for metric, index in (('joint', 2), ('loc', 7)):
        for mode in ('first', 'strict'):
            m = mode+'_'+metric+'_'
            a, b, kept, plus, minus, net = (int(r[m+k]) for k in
                ('base', 'other', 'retained', 'rescued', 'lost', 'net'))
            check(min(kept, plus, minus) >= 0 and kept+plus+minus <= 96 and
                  (kept+minus, kept+plus, plus-minus) == (a, b, net), 'tie transition')
            if mode == 'first':
                check([a, b] == [x[index], y[index]], 'tie source mismatch')
                if metric == 'joint':
                    check([kept, plus, minus] == transitions[:3], 'tie pairing')
            else:
                check(a <= x[index] and b <= y[index], 'strict cannot gain correct answers')
                counts.extend([a, b])
    for k, limit in zip(('rescued', 'lost'), transitions[1:3]):
        n = int(r['first_joint_'+k+'_target_tie'])
        check(0 <= n <= limit, 'tie overlap')
        counts.append(n)
    check(counts[0] <= counts[2] and counts[1] <= counts[3], 'strict joint exceeds loc')
    return counts


def gate_summary(r, x, y):
    """Check that only visibility changes and the dev1 thresholds match the two arms."""
    a,b = (int(r['visible_joint_'+n+'_count']) for n in ('base','other'))
    kept,plus,minus,net = (int(r['visible_joint_'+k]) for k in ('retained','rescued','lost','net'))
    check((kept+minus,kept+plus,plus-minus) == (a,b,net) and min(kept,plus,minus) >= 0
          and kept+plus+minus <= 96 and int(r['visible_joint_n']) == 96, 'gate transitions')
    for side, point, joint in (('base',x,a), ('other',y,b)):
        check(int(r[side+'_k']) == point[0] and float(r[side+'_threshold']) == point[15],
              'gate arm mismatch')
        check(joint <= min(point[6],point[7],point[10]), 'gate joint exceeds components')
        for field, i in (('visible_recall',10),('normal_fpr',11),('invisible_fpr',12)):
            check(int(r[field+'_'+side+'_count']) == point[i] and int(r[field+'_n']) == LIMITS[i]
                  and int(r[field+'_net']) == y[i]-x[i], 'gate outcome mismatch')
    lo,hi = (float(r['visible_joint_ci_'+f]) for f in ('lo','hi'))
    check(-1 <= lo <= hi <= 1, 'invalid gate interval')
    return [a,b,plus,minus,round(lo*100,5),round(hi*100,5)]


def product_summary(r, x, y):
    check([int(r[k]) for k in ('net','normal_fpr','invisible_fpr')] ==
          [y[i]-x[i] for i in (2,3,4)], 'product totals')
    up, down, equal, passed, total = [int(r[k]) for k in (
        'j_positive_products','j_negative_products','j_zero_products','loo_pass_count','loo_total')]
    check(min(up,down,equal,passed) >= 0 and up+down+equal == total == 24 and passed <= total,
          'product count')
    lo, hi = int(r['loo_net_min']), int(r['loo_net_max'])
    p = float(r['sign_flip_holm_p'])
    check(-96 <= lo <= hi <= 96 and 0 <= p <= 1, 'product sensitivity')
    return [up,down,equal,lo,hi,passed,p]


def deployment_rows(rows, scope, settings):
    """Show only signed directions, reconciling their deltas with the published arm tables."""
    expected = {(key(r['base']),key(r['other'])):r['family'] for r in scope}
    check(len(expected) == len(scope) > 0, 'ambiguous deployment directions')
    grid = {}
    for r in rows:
        a, b = key(r['base']), key(r['other'])
        if (a,b) not in expected:
            check(not r['review_family'] and r['expansion_screen']=='diagnostic', 'unsigned deployment pair')
            continue
        p = a+' '+b
        family = expected[a,b]
        check(p not in grid and family == r['review_family'] and re.fullmatch('[a-z_]+',family)
              and r['expansion_screen'] in ('strict_screen','pending_review','no_gain'), 'deployment scope drift')
        check(a.split('.')[0] == b.split('.')[0], 'cross-budget review')
        b1 = bool(r['dev1_b1_net'])
        for split in ('dev1','dev2'):
            for tag in ('main','support','options','s43','s44','b1'):
                prefix = split+'_' if tag=='main' else split+'_'+tag+'_'
                values = [r[prefix+metric] for metric in ('net','normal_fpr','invisible_fpr')]
                if tag=='b1' and not b1:
                    check(values == ['','',''], 'partial batch results')
                    continue
                arms = settings[split+'/'+tag]
                x,y = arms[a][0], arms[b][0]
                check(all(v != '' for v in values) and list(map(int,values)) == [y[i]-x[i] for i in (2,3,4)],
                      f'deployment delta mismatch {prefix}{p}')
        grid[p] = [family,r['expansion_screen'],b1]
    check(len(grid)==len(expected), 'incomplete deployment directions')
    return {a+' '+b: grid[a+' '+b] for a,b in expected}


def method_details(top, settings, ref):
    """Index the signed seed-42 training paths only. Keep development-only probes separate."""
    folder = top/'confirmation'/'methods'
    if not (folder/'source.json').exists():
        return {}
    doc = json.loads((folder/'source.json').read_bytes())
    check(doc['lock_sha256']==sha256((HERE/'records'/'dev2-index.json').read_bytes()).hexdigest(),
          'changed training index')
    def keep(row, fields):
        subset = {k:row[k] for k in fields.split() if row[k]}
        check(all(re.fullmatch(r'[a-zA-Z0-9._-]+',v) for v in subset.values()), 'invalid recipe field')
        return subset
    fits = {}
    for v in read(folder,doc,'branches.csv'):
        entry = keep(v,'branch type mode k which steps parent head input_mode position cue_supervision run')
        check(entry['branch'] not in fits and v['seed']=='42', 'branch key or initialization mismatch')
        fits[entry.pop('branch')] = entry
    arms = {}
    for v in read(folder,doc,'recipes.csv'):
        a = key(v['arm'])
        x = settings['dev1/main'][a][0]
        check(a not in arms and x[:2]==[int(v['k']),len(set('A'+v['which']))], 'method budget drift '+a)
        entry = keep(v,'mode which weight_override position head input_mode output_mode '
                       'adapter detail_override head_source router_source')
        check(all(k not in entry or entry[k] in fits or (k=='adapter' and entry[k]=='T0')
                  for k in ('adapter','detail_override','head_source','router_source')), 'unknown training branch')
        arms[a] = entry
    check(len(fits)==doc['checkpoints'] and len(arms)==doc['arms'], 'missing recipe')
    return dict(fits=fits, arms=arms, recipes=ref(folder/'recipes.csv'), branches=ref(folder/'branches.csv'))


def gather(top):
    settings, pairs, timing = {}, {}, {}
    links, tie_rows, ties = [], [], {}
    product_rows, products = [], {}
    gate_rows, gates = [], {}

    def ref(path):
        p=path.relative_to(top).as_posix()
        check(re.fullmatch(r'[a-zA-Z0-9_./-]+',p) and '..' not in p, 'unsafe relative link')
        if p not in links:
            links.append(p)
        return links.index(p)

    for source in sorted(top.rglob('source.json')):
        base=source.parent
        meta=json.loads(source.read_text())
        split=meta.get('split')
        files=meta.get('outputs',{})
        if 'rounds.csv' in files and base.name.startswith('timing-'):
            for r in read(base,meta,'rounds.csv'):
                if r['policy']=='resident' and r['instrumented']=='0':
                    check((int(r['n_per_round']),int(r['rounds']))==(192,3), 'timing protocol')
                    timing.setdefault(key(r['arm']),[]).append([ref(base/'rounds.csv')]+[
                        round(float(r[k]),3) for k in ('p50_median_ms','p95_median_ms','peak_allocated_gib')])
            continue
        if 'products.csv' in files:
            product_rows.append((read(base,meta,'products.csv'),ref(base/'products.csv')))
            continue
        if split not in ('dev1','dev2'):
            continue
        if 'gate-pairs.csv' in files and base == top/'confirmation'/('gate-'+split):
            opts=meta['settings']
            origin={'dev1':'sealed_dev1_reverified','dev2':'locked_dev1'}
            check(opts['seed']==42 and opts['batch']==3 and not opts['reorder'] and
                  opts['draws']==2000 and opts['threshold_source']==origin[split], 'gate design')
            f='gate-pairs.csv'
            gate_rows.append((split, read(base,meta,f), ref(base/f)))
            continue
        if 'candidate-ties.csv' in files:
            opts=meta['settings']
            if opts['condition']=='main':
                check(opts['support_seed']==opts['model_seed']==42 and opts['batch']==3
                      and not opts['reorder'] and opts['draws']==2000, 'unexpected tie condition')
                f='candidate-ties.csv'
                tie_rows.append((split, read(base,meta,f), ref(base/f)))
            continue
        if 'condition-0.csv' in files:
            by=meta['settings']['by']
            for i,condition in enumerate(REPEATS[by]):
                f=f'condition-{i}.csv'
                add_condition(settings,split+'/'+condition,read(base,meta,f),ref(base/f))
            continue
        if not {'arms.csv','pairs.csv'} <= set(files) or 'run_ids' not in meta:
            continue
        check(meta['bootstrap']['draws']==2000 and meta['bootstrap']['unit']=='category'
              and meta['support_seed']==42 and not meta['option_permutation'] and meta['batch']==3
              and meta['n']==192, 'unexpected primary condition '+str(source))
        name=split+'/main'
        rows=read(base,meta,'arms.csv')
        check(len(rows)==meta['arms'], 'incomplete arm table')
        add_condition(settings,name,rows,ref(base/'arms.csv'))
        for r in read(base,meta,'pairs.csv'):
            a,b=key(r['base']),key(r['other'])
            x,y=(settings[name][n][0] for n in (a,b))
            z=[int(r[k]) for k in ('retained','rescued','lost')]
            check(int(r['n'])==96 and int(r['before'])==x[2] and z[0]+z[2]==x[2] and z[0]+z[1]==y[2]
                  and z[1]-z[2]==int(r['net']) and int(r['normal_fpr'])==y[3]-x[3]
                  and int(r['invisible_fpr'])==y[4]-x[4], f'inconsistent comparison {a} {b}')
            z.extend([round(float(r[k])*100,5) for k in ('ci_lo','ci_hi')])
            pair=pairs.setdefault(a+' '+b,{})
            check(pair.setdefault(split,[z,ref(base/'pairs.csv')])[0]==z, f'pair drift {a} {b}')
    check('dev1/main' in settings and pairs, 'no main results')
    for name, arms in settings.items():
        base=settings[name.split('/')[0]+'/main']
        for arm,(row,_) in arms.items():
            check(arm in base and row[:2]==base[arm][0][:2], f'changed K or support count {name}/{arm}')
    for split, rows, link in tie_rows:
        for r in rows:
            a,b=key(r['base']),key(r['other'])
            name=a+' '+b
            x,y=(settings[split+'/main'][n][0] for n in (a,b))
            summary=tie_summary(r,x,y,pairs[name][split][0])
            target=ties.setdefault(name,{})
            check(split not in target, 'duplicate tie result')
            target[split]=[summary,link]
    for split, rows, link in gate_rows:
        for r in rows:
            a,b=key(r['base']),key(r['other'])
            name=a+' '+b
            x,y=(settings[split+'/main'][n][0] for n in (a,b))
            target=gates.setdefault(name,{})
            check(split in ties.get(name,{}) and split not in target, 'unexpected or repeated gate pair')
            check(all(settings['dev1/main'][n][0][15] == point[15] for n,point in ((a,x),(b,y))),
                  'gate threshold drift')
            target[split]=[gate_summary(r,x,y),link]
        check(len(rows)==sum(split in r for r in ties.values()), 'incomplete gate pairs')
    for rows, link in product_rows:
        for r in rows:
            split=r['split']
            a,b=key(r['base']),key(r['other'])
            name=a+' '+b
            check(split in pairs[name], 'missing primary product contrast')
            x,y=(settings[split+'/main'][n][0] for n in (a,b))
            target=products.setdefault(name,{})
            check(split not in target, 'duplicate product result')
            target[split]=[product_summary(r,x,y),link]
    check(all(set(p)=={'dev1','dev2'} for p in products.values()),'incomplete product results')
    grid = {}
    summary = top/'confirmation'/'overview'
    if (summary/'manifest.json').exists():
        m=json.loads((summary/'manifest.json').read_bytes())
        index=HERE/'records'/'dev2-index.json'
        wanted=json.loads((HERE/'configs'/'dev2-selection.json').read_bytes())['deployment_pairs']
        check(m['screen']['deployment_pairs']==wanted and
              m['lock']['sha256']==sha256(index.read_bytes()).hexdigest(), 'deployment manifest changed')
        grid=deployment_rows(read(summary,m,'pairs.csv'),wanted,settings)
        check(set(grid)==set(products), 'incomplete deployment product results')
        check(set(gates)==set(ties) and all(set(r)=={'dev1','dev2'} for r in gates.values()),
              'missing fixed-threshold results')
    return dict(arms=settings, pairs=pairs, timing=timing, ties=ties, gates=gates, products=products, review=grid, links=links,
                methods=method_details(top,settings,ref))


def render(top):
    template=(HERE/'comparison.html.in').read_text()
    blob=json.dumps(gather(top),ensure_ascii=True,allow_nan=False,separators=(',',':'))
    check(template.count('__BOARD__')==1 and '<' not in blob, 'unsafe payload')
    return template.replace('__BOARD__',blob)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    root=HERE/'results'
    path=root/'compare.html'
    page=render(root)
    if args.check:
        check(path.read_text()==page, 'refresh compare.html')
    else:
        path.write_text(page)
    print(path, len(page.encode('utf-8')), 'bytes')
