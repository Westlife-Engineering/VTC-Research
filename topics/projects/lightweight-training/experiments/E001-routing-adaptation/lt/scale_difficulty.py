"""DScale3. CPU audit of four locked training panels and six online training logs.

No panel construction. The balancing calculation uses cell counts only.
"""
from bisect import bisect_left
import csv
import gzip
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import fmean, median
from string import ascii_uppercase
import sys

import networkx as nx

FACTS = 'scale-panels-source-20261228T065404Z-18587d73-bb27-45f9-b7b8-0a291a63b6eb/facts.json'
FACTS_HASH = '4945b4cb0d5138dc9eafb8bd9cf77295bdfb1c73144d431f1449c6516cfab475'
PANELS = {
    'prefix': '7c2b8f19c8626349275c6ccc2756e0d34f2f80576ec721fb2b87fdd9934f024a',
    'new': 'd5696f8f64b635c4aff9b0178cff3c516cd607a665d2842abcbff7935dc595b1',
    'camera': 'd0e8b55427f6193e30f5d54b664ff322386a2dd48ef012a5cf38c6e5d73e0e67',
    'replay': 'cd73ab2a6cc753b001183fc8e5f1e64d0c1a34961a7efea594ed2b0d2c092573',
}
# Training evidence.json digests from the corresponding six accepted DScale3 runs.
RUNS = {
    ('camera','t320'): ('00182d1099df4f12825ae1cba1c81e4b', '2699c9426ff3680fd644ac4317fcb8e2caa94f237bd87e0ebc3912d83e12d979'),
    ('replay','m512'): ('169b176f183742fcaa9910eac920d560', 'fadc68968f95507c6d27a55186fe5aec188c34b1b2438cbf93dd891738c9249a'),
    ('new','t320'): ('22904bec4a10434e9294033d45697525', '66829531e6f62c94b09599bb957682d496c664eb685fb0f76fad4550b54a04c1'),
    ('new','m512'): ('722cce0ed8414b79843440b5e46ef87e', 'ead6aa3039ef8e7253ac68f17482c9022100b043e391375bc4ace37278dd0c0f'),
    ('replay','t320'): ('a350b308e4e240afa9ffc00b9e4c9f08', '7e9de1a101836c0845c8c2d467a762c8ba517f371f431406f72ccc6528150ac0'),
    ('camera','m512'): ('df86192871734071ad7d75c84ed4f449', '5a8d04273b21343388b9f64f5a56c2ab5fb81ebee4c358a44cc7f6bcf862e39e'),
}
STATES = ('normal', 'visible', 'invisible')
ROUTES = ('global', 'div', 'pool')
TASKS = ('vis','type','loc')
QUADS = ('upper-left','upper-right','lower-left','lower-right')
NEG = 'no-visible-defect'
OPTIONS = {
    'vis': {'Yes':'Yes', 'No':'No'},
    'type': dict(AK='Pit', BX='Deformation', CH='Abrasion', HS='Scratch', PS='Damage',
                 QS='Missing parts', YW='Foreign objects', ZW='Contamination') | {NEG:'No visible defect'},
    'loc': {v: v.replace('-', ' ').capitalize() for v in QUADS} | {NEG:'No visible defect'},
}
WINDOWS = ((0,768), (768,1536), (0,1536), (1536,2304), (0,2304))


def locked(path, digest):
    data = path.read_bytes()
    assert not path.is_symlink() and sha256(data).hexdigest() == digest, path
    return data


def validate_row(r, facts):
    gid, view = r['group_id'], r['view_id']
    assert r['role'] == r['support_role'] == 'train' and r['object_id'] == gid
    assert view.rsplit('/',1)[0] == gid and gid.split('/')[0] == r['category']
    assert f"_{r['camera']}_" in view
    code, loc, counts, sib = facts[view]
    assert [code, loc, counts, sib] == [r[k] for k in ('code','loc','quadrant_counts','positive_sibling')]
    assert sum(counts) == r['mask_pixels']
    if counts:
        assert '/NG/' in gid and code == gid.split('/')[2] and sib is None
        assert len(counts) == 4 and min(counts) >= 0 and 5*max(counts) >= 3*sum(counts) > 0
        assert QUADS[counts.index(max(counts))] == loc and r['visibility'] == 'visible'
    else:
        assert code == loc == NEG
        if sib:
            assert '/NG/' in gid and sib.rsplit('/',1)[0] == gid and sib != view
            assert r['visibility'] == 'invisible'
            if sib in facts:
                assert sum(facts[sib][2]) > 0
        else:
            assert '/OK/' in gid and r['visibility'] == 'normal'
    for task, truth in zip(TASKS, ('Yes' if counts else 'No', code, loc)):
        q = r['questions'][task]
        opts = q['option_ids']
        assert q['letters'] == list(ascii_uppercase[:len(opts)]) and set(q['letters']) == opts.keys()
        assert sorted(opts.values()) == sorted(OPTIONS[task])
        assert q['answer'] == q['letters'][q['target']] and 0 <= q['target'] < len(opts)
        assert truth == q['semantic_answer'] == opts[q['answer']]
        assert q['options'] == {k:OPTIONS[task][v] for k,v in opts.items()}
        assert q['prompt'].splitlines()[1:-1] == [f"{k}. {q['options'][k]}" for k in q['letters']]
        assert q['question_id'] == sha256(f'42/v1/{view}/{task}'.encode()).hexdigest()


def panels(root):
    facts = json.loads(locked(root/'scores'/FACTS, FACTS_HASH))
    counts = defaultdict(Counter)
    for view, (_, _, mask, _) in facts.items():
        counts[view.rsplit('/',1)[0]][bool(mask)] += 1
    refs, p = {}, {}
    for arm, digest in PANELS.items():
        name = 'a2_original_3072' if arm == 'prefix' else f'scale_{arm}_2304'
        rows = p[arm] = list(map(json.loads, locked(root/'manifests'/(name+'.jsonl'), digest).splitlines()))
        assert len({r['group_id'] for r in rows}) == len(rows) == (3072 if arm == 'prefix' else 2304)
        for i,r in enumerate(rows):
            validate_row(r, facts)
            ref = r['support_view_ids'][0]
            assert ref.rsplit('/',1)[0] == r['support_group_ids'][0]
            assert ref.startswith(r['category']+'/OK/') and f"_{r['camera']}_" in ref
            assert refs.setdefault((r['category'],r['camera']),ref) == ref
            r['uncached_sibling'] = r['visibility']=='invisible' and r['positive_sibling'] not in facts
            r['npos'] = counts[r['group_id']][True]
            r['route'] = ROUTES[i%3]
            r['yes'] = r['visibility'] == 'visible'
            if r['yes']:
                r['share'] = max(r['quadrant_counts'])/r['mask_pixels']
    assert len(refs) == 120 and len({x.rsplit('/',1)[0] for x in refs.values()}) == 24
    prefix = {r['group_id']:r for r in p['prefix']}
    fresh = {r['group_id'] for r in p['new']}
    assert fresh.isdisjoint(prefix)
    for i,(n,c,r) in enumerate(zip(p['new'], p['camera'], p['replay'], strict=True)):
        assert r == prefix[r['group_id']] and c['group_id'] == r['group_id'] and c['camera'] != r['camera']
        assert n['visibility'] == c['visibility'] == r['visibility']
        assert i >= 1536 or n['category'] == c['category']
        for task in TASKS:
            assert len({x['questions'][task]['prompt'] for x in (n,c,r)}) == 1
    left = counts.keys() - fresh - prefix.keys()
    ng = [k for k in left if '/NG/' in k]
    return p, dict(remaining_ok=sum('/OK/' in k for k in left),
                   remaining_ng_by_product=Counter(k.split('/')[0] for k in ng),
                   remaining_ng_invisible=sum(counts[k][False] > 0 for k in ng),
                   remaining_ng_npos=Counter(counts[k][True] for k in ng))


def training(root, p):
    for (arm,arch), (uid,digest) in RUNS.items():
        run = root/'runs'/('20261228T075538Z-gpu41-'+uid)
        index = json.loads(locked(run/'evidence.json',digest))
        def read(f):
            return locked(run/f,index[f]['sha256'])
        config = json.loads(read('config.json'))
        assert config['action'] == 'train' and config['label'] == f'DScale3-{arm}-{arch}'
        def records(f):
            return map(json.loads, gzip.decompress(read(f)).splitlines())
        for i,(r,x,m) in enumerate(zip(p[arm],records('inputs.jsonl.gz'),records('candidates.jsonl.gz'),strict=True)):
            assert x['i'] == m['i'] == i and x['step'] == 384+i//8 and x['view_id'] == r['view_id']
            assert x['route'] == r['route'] and x['k'] == 64 and x['supports'] == r['support_view_ids'][:1]
            assert [len(s['idx']) for s in x['slots']] == [16,64]
            qs = [r['questions'][t] for t in TASKS]
            assert x['qids'] == m['qids'] == [q['question_id'] for q in qs]
            for q, menu in zip(qs, m['candidates'],strict=True):
                assert menu['target'] == q['target'] and menu['ids'] == list(range(32,32+len(q['letters'])))
                assert menu['options'] == [q['option_ids'][a] for a in q['letters']]
                assert menu['prompt_sha256'] == sha256(q['prompt'].encode()).hexdigest()
            assert len(x['ce']) == 3 and all(math.isfinite(v) and v >= 0 for v in x['ce'])
            r[arch] = x['ce']
        for i,u in zip(range(288),map(json.loads, read('updates.jsonl').splitlines()), strict=True):
            assert u['step'] == 385+i and abs(u['ce']-fmean(fmean(r[arch]) for r in p[arm][8*i:8*i+8])) < 1e-6


def hist(rows, *keys):
    return Counter(tuple(r[k] for k in keys) for r in rows)


def tv(a,b):
    n,m = sum(a.values()),sum(b.values())
    return sum(abs(a[k]/n-b[k]/m) for k in a.keys()|b.keys())/2


def majority(rows):
    counts = hist(rows,'category','yes')
    return {c:counts[c,True] > counts[c,False] for c,_ in counts}


def losses(rows):
    if not rows or 'm512' not in rows[0]:
        return {}
    result = {}
    for arch in ('m512','t320'):
        result[arch] = fmean(fmean(r[arch]) for r in rows)
        for j,t in enumerate(TASKS):
            result[arch+'_'+t] = fmean(r[arch][j] for r in rows)
    return result


def measures(rows):
    return dict(n=len(rows), median_px=median(r['mask_pixels'] for r in rows),
                mean_share=fmean(r['share'] for r in rows),
                le512=sum(r['mask_pixels'] <= 512 for r in rows),
                gt4096=sum(r['mask_pixels'] > 4096 for r in rows),
                lt80=sum(r['share'] < .8 for r in rows), **losses(rows))


def summary(arm, start, stop, p):
    rows, ref = p[arm][start:stop], p['prefix']
    vis = [r for r in rows if r['yes']]
    inv = [r for r in rows if r['visibility']=='invisible']
    data = dict(arm=arm, first=start+1, last=stop, total=len(rows), normal=len(rows)-len(vis)-len(inv),
                invisible=len(inv), inv_uncached_sibling=sum(r['uncached_sibling'] for r in inv), **measures(vis))
    for field in ('camera','visibility','yes'):
        data['tv_product_'+field] = tv(hist(rows,'category',field), hist(ref,'category',field))
    data['tv_product'] = tv(hist(rows,'category'),hist(ref,'category'))
    for key, items in [('vis',vis), ('inv',inv)]:
        for v in range(6):
            data[f'{key}_npos{v}'] = sum(x['npos']==v for x in items)
    if start:
        prev = hist(p[arm][:start],'category','yes')
        rule = majority(p[arm][:start])
        data['prior_ties'] = sum(prev[c,True]==prev[c,False] for c in rule)
        data['prior_product_correct'] = sum(rule[r['category']] == r['yes'] for r in rows)
    details = dict(ce_all=losses(rows), by_state={s:losses([r for r in rows if r['visibility']==s]) for s in STATES},
                   cameras=Counter(r['camera'] for r in rows),
                   support_counts=Counter(r['support_view_ids'][0] for r in rows))
    details['subgroups'] = {}
    for key, fn in [('single',lambda r:r['npos']==1), ('multi',lambda r:r['npos']>1),
                    ('split',lambda r:r['share']<.8), ('pure',lambda r:r['share']>=.8),
                    ('small',lambda r:r['mask_pixels']<=512), ('large',lambda r:r['mask_pixels']>4096)]:
        chosen = list(filter(fn,vis))
        if chosen:
            details['subgroups'][key] = measures(chosen)
    for t in TASKS:
        qs = [r['questions'][t] for r in rows]
        details[t] = dict(prompts=len({q['prompt'] for q in qs}), letters=Counter(q['answer'] for q in qs),
                          yes_letters=Counter(r['questions'][t]['answer'] for r in vis))
    return data,details


def products(p):
    for a,b in WINDOWS:
        tables = {k:hist(rows if k=='prefix' else rows[a:b],'category','visibility') for k,rows in p.items()}
        assert tables['camera'] == tables['replay']
        for category in sorted({c for c,_ in tables['prefix']}):
            row = dict(first=a+1,last=b,product=category)
            for k in ('prefix','new','camera'):
                counts = {s:tables[k][category,s] for s in STATES}
                row.update({k+'_'+s:v for s,v in counts.items()})
                row[k+'_visible_rate'] = counts['visible']/sum(counts.values())
            row['new_minus_camera_pp'] = (row['new_visible_rate']-row['camera_visible_rate'])*100
            yield row


def comparisons(p):
    for a,b in ((0,1536),(1536,2304)):
        for old in ('camera','replay'):
            groups = defaultdict(list)
            for x,y in zip(p['new'][a:b], p[old][a:b], strict=True):
                if x['category']!=y['category']:
                    continue
                if not x['yes']:
                    if x['npos'] == y['npos']:
                        groups[x['visibility']+'_same_npos'].append((x,y))
                    continue
                groups['positive'].append((x,y))
                if x['code']!=y['code']:
                    continue
                groups['type'].append((x,y))
                if not .5 < x['mask_pixels']/y['mask_pixels'] < 2:
                    continue
                groups['type_area'].append((x,y))
                if x['npos']==1 or (x['share'] < .8)!=(y['share'] < .8):
                    continue
                groups['type_area_multi_share'].append((x,y))
                if x['loc']==y['loc']:
                    groups['type_area_multi_share_loc'].append((x,y))
            for key, pairs in groups.items():
                x,y = zip(*pairs)
                data = dict(first=a+1,last=b,baseline=old,matched=key,n=len(x))
                for lane in ROUTES:
                    data[lane] = sum(r['route']==lane for r in x)
                for arm, items in [('new',x),('base',y)]:
                    data[arm+'_px'] = median(r['mask_pixels'] for r in items)
                    data.update({arm+'_'+k:v for k,v in losses(items).items()})
                yield data


def decompose(a,b):
    """Symmetric descriptive decomposition of the online mean CE difference."""
    def bins(rows):
        groups = [[] for _ in range(5)]
        for r in rows:
            if r['yes']:
                groups[bisect_left((512,1024,2048,4096), r['mask_pixels'])].append(r)
        n = sum(map(len,groups))
        return [(len(g)/n, dict(n=len(g), **losses(g))) for g in groups]
    aa,bb = bins(a),bins(b)
    assert all(x and y for (x,_),(y,_) in zip(aa,bb))
    result = dict(new=aa,camera=bb)
    for arch in ('m512','t320'):
        mix,within = 0.0,0.0
        for (pa,x),(pb,y) in zip(aa,bb):
            mix += (pa-pb)*(x[arch]+y[arch])/2
            within += (pa+pb)*(x[arch]-y[arch])/2
        result[arch] = dict(mix=mix,within=within)
    return result


def weighting(rows):
    counts = hist(rows,'category','yes')
    assert len(counts)==48 and len(rows)==2304
    w = [48/counts[r['category'],r['yes']] for r in rows]
    return dict(min_weight=min(w),max_weight=max(w),ess=math.fsum(w)**2/math.fsum(v*v for v in w),
                by_state={s:math.fsum(v for r,v in zip(rows,w) if r['visibility']==s) for s in STATES},
                missing_states=sorted({c for c,_ in counts}-{r['category'] for r in rows if r['visibility']=='invisible'}))


# An extra feasibility constraint, after determining both unconstrained minima.
REPEATS = {'normal':(37,36,36), 'visible':(113,114,113), 'invisible':(57,58,58)}


def balance(supply, prefer_states, quotas=None):
    """Count network only. Lexicographic cost on excess over 24/48/24 and old quota."""
    g = nx.DiGraph()
    for (source,route,state,c), n in sorted(supply.items()):
        origin = (route,state) if quotas is None else (source,route,state)
        demand = 384 if state=='visible' else 192
        if quotas is not None:
            old = quotas[state][ROUTES.index(route)]
            demand = old if source=='prefix' else demand-old
        g.add_node(origin,demand=-demand)
        node = (source,route,state,c)
        g.add_edge(origin,node,capacity=n,weight=(1 if prefer_states else 2305)*int(source=='prefix'))
        g.add_edge(node,(c,state),capacity=n)
        end = (c,state=='visible')
        g.add_node(end,demand=48)
        if state=='visible':
            g.add_edge((c,state),end,capacity=48)
        else:
            g.add_edge((c,state),end,capacity=24)
            g.add_edge((c,state),(c,state,'extra'),capacity=24,weight=2305 if prefer_states else 1)
            g.add_edge((c,state,'extra'),end,capacity=24)
    cost, flow = nx.network_simplex(g)
    used = Counter({q:flow[q[1:3] if quotas is None else q[:3]][q] for q in supply})
    assert all(0 <= used[q] <= n for q,n in supply.items())
    assert sum(used.values())==2304
    for c in {q[3] for q in used}:
        for yes in (True,False):
            assert sum(n for (_,_,s,k),n in used.items() if c==k and (s=='visible')==yes)==48
    first, second = divmod(cost,2305)
    old, excess = (second,first) if prefer_states else (first,second)
    assert sum(v for q,v in used.items() if q[0]=='prefix') == old
    return used, dict(replayed=old, excess=excess)


def camera_bound(old, stock, rule):
    """Upper bound on a product-only rule with same old route/product/camera and route/state/camera margins.

    Start from one proportional (largest remainder) camera split within each old
    route/state/product cell. Only counts enter this diagnostic, no row selection.
    """
    by_product, by_state = Counter(),Counter()
    for (lane,state,c), n in sorted(old.items()):
        cameras = sorted(cam for l,s,z,cam in stock if (l,s,z)==(lane,state,c))
        caps = {cam:stock[lane,state,c,cam] for cam in cameras}
        total = sum(caps.values())
        take = {cam:v*n//total for cam,v in caps.items()}
        for cam in sorted(cameras,key=lambda x:-(caps[x]*n%total))[:n-sum(take.values())]:
            take[cam] += 1
        for cam,v in take.items():
            assert v<=caps[cam]
            by_product[lane,c,cam] += v
            by_state[lane,state,cam] += v
    graph = nx.DiGraph()
    for (lane,state,c,cam),cap in sorted(stock.items()):
        a,b = ('p',lane,c,cam), ('s',lane,state,cam)
        graph.add_node(a,demand=-by_product[lane,c,cam])
        graph.add_node(b,demand=by_state[lane,state,cam])
        graph.add_edge(a,b,capacity=cap,weight=-int(rule[c]==(state=='visible')))
    baseline = sum(n for (_,s,c),n in old.items() if rule[c]==(s=='visible'))
    return -nx.network_simplex(graph)[0] - baseline


def capacity(p):
    supply = Counter()
    for source in ('new','prefix'):
        for key,v in hist(p[source],'route','visibility','category').items():
            supply[(source,*key)] = v
    _, fewest = balance(supply,False)
    _, close = balance(supply,True)
    used, fixed = balance(supply,True,REPEATS)
    assert fixed == close
    old = {k[1:]:v for k,v in used.items() if k[0]=='prefix'}
    rule = majority(p['new'])
    expected = sum(v for (source,_,s,c),v in used.items() if source=='new' and rule[c]==(s=='visible'))
    rows = []
    for lane in ROUTES:
        for state in STATES:
            cells = Counter({c:v for (src,l,s,c),v in supply.items() if src=='prefix' and l==lane and s==state})
            repeat = sum(n for (l,s,_),n in old.items() if l==lane and s==state)
            keep = sum(v for (src,l,s,_),v in used.items() if src=='new' and l==lane and s==state)
            assert repeat+keep == (384 if state=='visible' else 192) and repeat<=sum(cells.values())
            expected += repeat*sum(v for c,v in cells.items() if rule[c]==(state=='visible'))/sum(cells.values())
            rows.append(dict(route=lane,state=state,prefix_supply=sum(cells.values()),repeat=repeat,
                             keep_new=keep,total=repeat+keep))
    gain = camera_bound(old,hist(p['prefix'],'route','visibility','category','camera'),rule)
    return rows,dict(fewest_old=fewest, closest_states=close,
                     control_expected_correct=expected, constrained_max_correct=1152+gain)


def write_csv(out,name,rows):
    fields = dict.fromkeys(k for r in rows for k in r)
    with (out/('scale_difficulty'+name+'.csv')).open('x') as f:
        writer = csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in row.items()})


def audit(root, out):
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert out.parent == root/'scores' and out.name.startswith('scale-difficulty-')
    assert not out.is_symlink() and out.resolve()==out
    out.mkdir()
    p,remaining = panels(root)
    training(root,p)
    info = dict(remaining=remaining, panels=PANELS, facts=FACTS_HASH, networkx=nx.__version__, python=sys.version,
                runs={arm+'_'+arch:v for (arm,arch),v in RUNS.items()}, details={},
                weighting={k:weighting(p[k]) for k in ('new','camera')})
    summaries = []
    for arm in p:
        for a,b in (((0,3072),) if arm=='prefix' else WINDOWS):
            row,detail = summary(arm,a,b,p)
            summaries.append(row)
            info['details'][f'{arm}_{a+1}_{b}'] = detail
    info['area_ce'] = {str(a+1):decompose(p['new'][a:b],p['camera'][a:b]) for a,b in ((0,1536),(1536,2304))}
    mix,info['capacity'] = capacity(p)
    write_csv(out,'',summaries)
    write_csv(out,'_products',list(products(p)))
    write_csv(out,'_pairs',list(comparisons(p)))
    write_csv(out,'_capacity',mix)
    with (out/'audit.json').open('x') as f:
        json.dump(info,f,sort_keys=True,indent=2)
        f.write('\n')
    print(json.dumps(info['capacity']))
    for path in sorted(out.iterdir()):
        print(sha256(path.read_bytes()).hexdigest(),path.name)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    audit(Path(os.environ['LT_ROOT']),Path(sys.argv[1]))
