"""DScale1. CPU-only aggregate accounting of training exposure and admissible train extensions."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

from . import selection_data as selection, train_extension as base
from .data_build import LOCK, verify
from .score_io import check

HOLD = {
    'a6_select': '46df531941b3d9990a877d1cdf3c593f7ed5b05cf24765bb9fad728c8a322f3d',
    'a6_recheck': '6860040c1ed97086cbb070780263b47bc2d4f96f3d8d33daf243eb4d419ec9d2',
}
FIT = 'fit-training-20261228T062810Z-gpu41-cf67822d-9eab-45e4-87bd-04b204e41b47'
FIT_HASH = '93d07886a43068c2572cc02941b5ab058c55bcc3de75ba442f1ac98f871e251f'
STATES = ('normal', 'visible', 'invisible')
ROUTES = ('global', 'div', 'pool')
FIELDS = ('vis', 'type', 'loc')


def holdouts(folder):
    """Read only hashes and exclusion IDs, without decoding A6 questions or labels."""
    reserved = set()
    for name, digest in HOLD.items():
        data = (folder / (name+'.jsonl')).read_bytes()
        check(sha256(data).hexdigest() == digest, 'A6 lock')
        lines = data.splitlines()
        check(len(lines) == 576, 'A6 length')
        for raw in lines:
            gid, = re.findall(rb'"group_id":"([^"]+)"', raw)
            gid = gid.decode()
            check(gid not in reserved, 'A6 duplicate')
            reserved.add(gid)
    return reserved


def inventory(root):
    panels = selection.inputs(root/'manifests')
    reserved = holdouts(root/'manifests')
    groups, supports, left, info = selection.eligible(panels)
    check(reserved <= left.keys(), 'A6 overlap')
    for gid in reserved:
        del left[gid]
    check(set(info['train_distinct'].values()) == {5*len(groups)}, 'view/hash collision')
    pools = dict(unused=set(left))
    for name, parts in [('prefix', ('warm','a2_extra')), ('route', ('route',)),
                        ('pair', ('pair_train',)), ('tune', ('tune','tune_extra'))]:
        pools[name] = {r['group_id'] for part in parts for r in panels[part]}
    refs = {g for ids in supports.values() for g in ids}
    all_ids = set.union(*pools.values())
    check(len(all_ids) == sum(map(len,pools.values())) == 13202
          and not all_ids.intersection(refs | reserved), 'train partitions')
    return panels, groups, pools


def valid_views(views):
    out = []
    for r in views.values():
        if r['visibility'] == 'excluded':
            continue
        facts = base.labels(r, views)
        if facts is not None:
            out.append((r, facts))
    return out


def classify(groups, pools):
    qualified = {}
    for name, ids in pools.items():
        for gid in sorted(ids):
            qualified[gid] = valid_views(groups[gid])
        print(name, len(ids), Counter(tuple(sorted({r['visibility'] for r,_ in qualified[g]}))
                                     for g in ids), flush=True)
    return qualified


def capacity(counts):
    """Max 1:2:1 four-row blocks by distinct objects, given disjoint eligibility classes."""
    n, v, i, b = (counts.get(key, 0) for key in ('N', 'V', 'I', 'VI'))
    return min(n, (v+b)//2, i+b, (v+i+b)//3)


def state_key(rows):
    states = {r['visibility'] for r,_ in rows}
    return ''.join(s[0].upper() for s in STATES if s in states) or '-'


def counts_by_cell(rows, fields):
    return Counter('|'.join(r[k] for k in fields) for r in rows)


def distribution(rows):
    pos = [r for r in rows if r['visibility']=='visible']
    questions = {f: [r['questions'][f] for r in rows] for f in FIELDS}
    cells = {key:counts_by_cell(pos, fields) for key,fields in {
        'type': ('category','camera','code'), 'loc': ('category','camera','loc'),
        'joint': ('category','camera','code','loc')}.items()}
    coverage = {key: dict(occupied=len(c), singleton=sum(v==1 for v in c.values()),
                          at_most_two=sum(v<=2 for v in c.values()), max=max(c.values()))
                for key,c in cells.items()}
    return dict(objects=len({r['group_id'] for r in rows}), images=len({r['view_id'] for r in rows}),
                supports=len({r['support_view_ids'][0] for r in rows}),
                support_groups=len({r['support_group_ids'][0] for r in rows}),
                question_ids=len({q['question_id'] for qs in questions.values() for q in qs}),
                prompts={f:len({q['prompt'] for q in qs}) for f,qs in questions.items()},
                semantic={f:Counter(q['semantic_answer'] for q in qs) for f,qs in questions.items()},
                slots={f:Counter(q['answer'] for q in qs) for f,qs in questions.items()},
                stems={f:len({q['prompt'].splitlines()[0] for q in qs}) for f,qs in questions.items()},
                cells=counts_by_cell(rows,('category','camera')),
                states=counts_by_cell(rows,('visibility',)),
                camera=counts_by_cell(rows,('camera',)),
                products=counts_by_cell(rows,('category',)),
                states_by_cell=counts_by_cell(rows,('category','camera','visibility')),
                joint=counts_by_cell(pos,('code','loc')),
                positive_cells=counts_by_cell(pos,('category','camera')),
                tiny=sum(0 < r['mask_pixels']*400 < 1024**2 for r in pos),
                coverage=coverage, positives=cells)


def exposure(rows, epochs):
    base.validate_rows(rows)
    out = distribution(rows)
    check(out['question_ids'] == 3*len(rows), 'unexpected question reuse')
    stream = rows*epochs
    out['routes'] = {route: distribution(rows[i::3]) for i,route in enumerate(ROUTES)}
    out['epochs'] = epochs
    out['updates'] = len(stream)//8
    out['presentations'] = len(stream)
    out['labels'] = 3*len(stream)
    out['view_route_pairs'] = len({(r['view_id'],i%3) for i,r in enumerate(stream)})
    out['positive_labels_per_attribute'] = out['states']['visible']*epochs
    return out


def timings(root, exposures):
    path = root/'scores'/FIT/'summary.json'
    verify(path, FIT_HASH)
    audit = json.loads(path.read_bytes())
    check(audit['manifests'] == {n:selection.LOCKS[n] for n in ('warm','a2_original_3072')},
          'training manifests')
    out = {}
    for name,s in audit['runs'].items():
        e = exposures[s['mode']]
        check((s['presentations'], s['labels'], s['steps']) ==
              (e['presentations'], e['labels'], e['updates']), 'recorded exposure')
        record = {k:sum(r[k] for r in s['runs']) for k in
                  ('optimizer_s', 'wall_s', 'cache_hits', 'cache_writes')}
        record['uncredited_misses'] = 2*s['presentations']-record['cache_hits']-record['cache_writes']
        check(record['uncredited_misses'] >= 0, 'cache accounting')
        out[name] = dict(record, runs=[r['run'] for r in s['runs']])
    return out


def scope(ids, groups, good, seen=frozenset()):
    eligibility, photos, per_product, by_cell = Counter(), Counter(), defaultdict(Counter), Counter()
    multiview, pairs, new, siblings = Counter(), Counter(), Counter(), Counter()
    for gid in sorted(ids):
        category = groups[gid]['C1']['category']
        rows = good[gid]
        key = state_key(rows)
        eligibility[key] += 1
        per_product[category][key] += 1
        multiview[len(rows)] += 1
        valid = {r['view_id'] for r,_ in rows}
        for r in groups[gid].values():
            if r['view_id'] not in valid:
                why = 'excluded' if r['visibility']=='excluded' else 'ambiguous'
                check(why=='excluded' or r['visibility']=='visible', 'invalid omission')
                photos[why] += 1
        for r,f in rows:
            state = r['visibility']
            photos[state] += 1
            by_cell['|'.join((category,r['camera'],state))] += 1
            if r['view_id'] not in seen:
                new[state] += 1
        if seen:
            original, = [(r,f) for r,f in rows if r['view_id'] in seen]
            for state in STATES:
                k = sum(r['view_id'] not in seen and r['visibility']==state for r,f in rows)
                siblings[original[0]['visibility']+'->'+state] += int(k>0)
        positive = [(f[0],f[1]) for r,f in rows if r['visibility']=='visible']
        pairs['two_visible'] += int(len(positive)>1)
        pairs['distinct_quadrants'] += int(len({loc for code,loc in positive})>1)
        pairs['same_quadrant'] += int(len(set(positive))<len(positive))
    check(sum(photos.values()) == 5*len(ids), 'incomplete photos')
    return dict(objects=len(ids), eligible=eligibility, all_photos=photos, extra=new,
                eligible_per_product=per_product, cell=by_cell, sibling_objects=siblings,
                views_per_object=multiview, pairs=pairs, max_blocks=capacity(eligibility))


def second_camera(prefix, groups, good):
    counts, same, changed, details = Counter(), Counter(), Counter(), Counter()
    for r in prefix:
        gid = r['group_id']
        match = []
        for alt, facts in good[gid]:
            if alt['view_id'] == r['view_id'] or alt['visibility'] != r['visibility']:
                continue
            check(alt['camera']!=r['camera'] and alt['category']==r['category'], 'sibling mismatch')
            if facts[0]!=r['code']:
                continue
            for support in r['support_group_ids']:
                s = groups[support][alt['camera']]
                check(s['visibility']=='normal' and s['category']==r['category'] and
                      s['group_id']!=gid and s['role']=='train', 'unavailable sibling reference')
            match.append(facts[1])
        if match:
            state = r['visibility']
            counts[state] += 1
            same[state] += int(r['loc'] in match)
            changed[state] += int(any(v!=r['loc'] for v in match))
            details['|'.join((r['category'],r['camera'],state))] += 1
    blocks = min(counts['normal'],counts['visible']//2,counts['invisible'])
    return dict(objects=counts, same_quadrant=same, changed_quadrant=changed,
                source_cells=details, blocks=blocks)


def masks_and_scopes(root):
    panels, groups, pools = inventory(root)
    prefix = panels['warm'] + panels['a2_extra']
    good = classify(groups, pools)
    profiles = {name:scope(ids,groups,good,{r['view_id'] for r in prefix} if name=='prefix' else set())
                for name,ids in pools.items()}
    second = second_camera(prefix,groups,good)
    print('matched sibling',second['objects'],second['blocks'], flush=True)
    return panels, groups, pools, good, profiles, second


def allocation(prefix, good, pools, sources, size):
    """Witness via two integer flows. No IDs are selected or written.
    
    Minimize reuse under equal cumulative product totals, then assign cameras to
    those eligibility counts. The second pass witnesses feasibility only.
    """
    import networkx as nx

    cats = sorted({r['category'] for r in prefix})
    extra = size-len(prefix)
    check(extra>0 and extra%8==0 and size%len(cats)==0, 'target size')
    quota = size//len(cats)
    patterns = Counter()
    for source in sources:
        for gid in pools[source]:
            rows = good[gid]
            if not rows:
                continue
            choices = tuple(sorted((r['visibility'],r['camera']) for r,_ in rows))
            patterns[rows[0][0]['category'],source,choices] += 1
    graph = nx.DiGraph()
    for state,units in zip(STATES,(1,2,1)):
        graph.add_node(state,demand=-units*extra//4)
    before = counts_by_cell(prefix,('category',))
    for cat in cats:
        graph.add_node(cat,demand=quota-before[cat])
    for pattern, k in sorted(patterns.items()):
        cat,source,choices = pattern
        graph.add_edge(pattern,cat,capacity=k,weight=int(source!='unused'))
        for s,cam in choices:
            graph.add_edge(s,pattern,capacity=k)
    try:
        reused, flow = nx.network_simplex(graph)
    except nx.NetworkXUnfeasible:
        return dict(feasible_equal_products=False)
    freq, cells, source_counts = Counter(), Counter(), Counter()
    prior_cells = Counter((r['category'],r['camera']) for r in prefix)
    target = Counter((cat,base.CAMERAS[(a*quota+b)%5]) for a,cat in enumerate(cats)
                     for b in range(quota))
    for cat in cats:
        g = nx.DiGraph()
        for state in STATES:
            for pattern,n in flow[state].items():
                product,source,choices = pattern
                if not n or product!=cat:
                    continue
                node = (state,pattern)
                g.add_node(node,demand=-n)
                for s,cam in choices:
                    if s==state:
                        g.add_edge(node,cam,capacity=n)
                freq[cat+'|'+state] += n
                source_counts[source] += n
        g.add_node('sink',demand=quota-before[cat])
        for cam in base.CAMERAS:
            n = max(0, target[cat,cam]-prior_cells[cat,cam])
            g.add_edge(cam,'sink',capacity=n)
            g.add_edge(cam,'excess',capacity=quota,weight=1)
        g.add_edge('excess','sink',capacity=quota)
        _, routed = nx.network_simplex(g)
        for cam in base.CAMERAS:
            cells[cat,cam] = prior_cells[cat,cam]+sum(routed[cam].values())
        check(sum(cells[cat,c] for c in base.CAMERAS)==quota,'product quota')
    check(sum(cells.values())==size and reused==extra-source_counts['unused'], 'flow totals')
    return dict(feasible_equal_products=True, min_reused=reused, sources=source_counts,
                exact_rotating_cells=cells==target, cell_range=[min(cells.values()),max(cells.values())],
                cameras={c:sum(cells[cat,c] for cat in cats) for c in base.CAMERAS},
                cells={a+'|'+b:n for (a,b),n in cells.items()}, extra_states=freq)


def run(root,out):
    check(__debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only, assertions required')
    check(out.resolve().parent==(root/'scores').resolve() and out.name.startswith('scale-inventory-'),
          'output directory')
    out.mkdir()
    panels, groups, pools, good, profiles, second = masks_and_scopes(root)
    warm = panels['warm']
    prefix = warm+panels['a2_extra']
    exposures = dict(warm=exposure(warm,1),repeat=exposure(warm,4),original=exposure(prefix,1))
    times = timings(root,exposures)
    bounds = {}
    for other in [(),('route',),('pair',),('route','pair'),('tune',),('route','pair','tune')]:
        sources = ('unused',*other)
        tally = sum((profiles[s]['eligible'] for s in sources),Counter())
        total = 3072+8*(capacity(tally)//2)
        result = dict(tally=tally, max_rows=total, allocations={})
        for n in (5376,4992,4608) if not other else (6144,):
            if n<=total:
                result['allocations'][n] = allocation(prefix,good,pools,sources,n)
        bounds['+'.join(sources)] = result
        print(sources,total,[(n,a.get('cell_range'),a.get('min_reused'))
                             for n,a in result['allocations'].items()],flush=True)
    import networkx as nx
    modules = ('selection_data','train_extension','tune_extension','data_build','score_io','data',
               'scale_inventory')
    report = dict(revision=base.REV, catalog=base.CATALOG, identity=base.S0, data_lock=LOCK,
                  train=selection.LOCKS, reserved=HOLD, timing_source=FIT_HASH,
                  sources={n:sha256(Path(__file__).with_name(n+'.py').read_bytes()).hexdigest()
                           for n in modules}, python=sys.version, networkx=nx.__version__,
                  profiles=profiles, second=second, bounds=bounds, exposures=exposures, timings=times)
    blob = (json.dumps(report,sort_keys=True,indent=2)+'\n').encode()
    with (out/'summary.json').open('xb') as f:
        f.write(blob)
    print(sha256(blob).hexdigest())


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    run(Path(os.environ['LT_ROOT']),parser.parse_args().out)
