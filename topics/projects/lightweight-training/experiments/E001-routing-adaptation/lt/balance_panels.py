"""DScale9. Conditional random replay control. Build only in a new evidence folder."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from math import comb, sqrt
import os
from pathlib import Path
from random import Random
from statistics import median
import sys

import networkx as nx

from . import scale_difficulty as diff
from .scale_inventory import HOLD, holdouts
from .score_io import check, load_manifest

NAMES = ('balance_matched_2304', 'balance_random_2304')
SOURCES = {'prefix':'a2_original_3072', 'new':'scale_new_2304'}
STATES, ROUTES = diff.STATES, diff.ROUTES
WINDOW = 768
# Each window contributes 64/128/64 per route. Rows below count old objects.
REPLAY = (
    ((13,37,19), (12,38,19), (12,38,19)),
    ((12,38,19), (12,38,20), (12,37,20)),
    ((12,38,19), (12,38,19), (12,38,19)),
)


def key(*parts):
    return sha256('/'.join(map(str, ('DScale9',42,*parts))).encode()).digest()


def inputs(root):
    raw, data, cells, routes = {}, {}, defaultdict(list), {}
    excluded = holdouts(root/'manifests')
    refs = set()
    for src,name in SOURCES.items():
        path = root/'manifests'/(name+'.jsonl')
        check(path.resolve()==path, 'source location')
        lines = diff.locked(path, diff.PANELS[src]).splitlines(keepends=True)
        check(len(lines)==(3072 if src=='prefix' else 2304), 'source size')
        for i,line in enumerate(lines):
            row = json.loads(line)
            gid = row['group_id']
            check(row['role']==row['support_role']=='train' and row['object_id']==gid
                  and row['version']=='lt-real-v1' and gid not in data and line.endswith(b'\n'), 'source ID')
            refs.update(row['support_group_ids'])
            raw[gid], data[gid], routes[gid] = line, row, (src,ROUTES[i%3])
            cells[src, ROUTES[i%3], row['visibility'], row['category']].append(gid)
    check(len(refs)==48 and len(excluded)==1152 and not refs & excluded
          and not data.keys() & (refs | excluded), 'support or reserved overlap')
    return raw, data, routes, cells


def quota(w,route,state):
    return REPLAY[w][ROUTES.index(route)][STATES.index(state)]


def partition(used):
    """Round bipartite flows within each cell, retaining exact window totals."""
    remaining = Counter(used)
    chunks = []
    for w in range(3):
        graph, demands, lower = nx.DiGraph(), {}, Counter()
        for cell,n in sorted(remaining.items()):
            src,lane,state,product = cell
            a,b = cell[:3],(product,state=='visible')
            repeats = quota(w,lane,state)
            demands.setdefault(a,-repeats if src=='prefix' else repeats-(128 if state=='visible' else 64))
            demands.setdefault(b,16)
            lo,rem = divmod(n,3-w)
            lower[cell] = lo
            demands[a] += lo
            demands[b] -= lo
            graph.add_edge(a,b,capacity=int(rem>0),weight=int.from_bytes(key('round',w,*cell)[:6],'big'))
        for name,d in demands.items():
            graph.add_node(name,demand=d)
        _,flow = nx.network_simplex(graph)
        for cell in lower:
            lower[cell] += flow[cell[:3]][cell[-1],cell[2]=='visible']
        remaining.subtract(lower)
        chunks.append(lower)
    check(not any(remaining.values()), 'unused counts')
    return chunks


def matched(data,cells):
    used, result = diff.balance({k:len(v) for k,v in cells.items()}, True, diff.REPEATS)
    check(result==dict(replayed=622,excess=60), 'unexpected inventory')
    chunks = partition(used)
    groups = defaultdict(list)
    for cell,pool in sorted(cells.items()):
        stock = defaultdict(list)
        for gid in pool:
            stock[data[gid]['camera']].append(gid)
        n = used[cell]
        counts = {c:n*len(ids)//len(pool) for c,ids in stock.items()}
        order = sorted(stock,key=lambda c:(-(n*len(stock[c])%len(pool)),c))
        for c in order[:n-sum(counts.values())]:
            counts[c] += 1
        kept = []
        for cam,ids in stock.items():
            kept.extend(sorted(ids,key=lambda gid:key('take',gid))[:counts[cam]])
        kept.sort(key=lambda gid:key('split',gid))
        for w,table in enumerate(chunks):
            for _ in range(table[cell]):
                gid = kept.pop()
                groups[(w,*cell[:3],data[gid]['camera'])].append(gid)
        check(not kept, 'unused matched rows')
    return groups


def allocations(stock, need):
    """All per-window state counts for a product, weighted by disjoint identity subsets."""
    if not need:
        yield (),1
        return
    normal,visible,invisible = stock
    for a in range(min(need[0],normal)+1):
        for b in range(max(0,need[0]-a-invisible), min(need[0]-a,visible)+1):
            c = need[0]-a-b
            ways = comb(normal,a)*comb(visible,b)*comb(invisible,c)
            for suffix,mult in allocations((normal-a,visible-b,invisible-c),need[1:]):
                yield (a,b,c)+suffix,ways*mult


def conditional(stock, needs, target, rule, rng):
    """Uniform conditional draw. Exact integer partition function and first two hit moments.

    Each stratum is a route/camera. A product has a fixed count in each window.
    State totals per window are fixed too. Each source identity may occur only once.
    """
    products = sorted(needs,key=lambda c:(-sum(needs[c]),c))
    options = []
    for c in products:
        candidates = []
        for counts,mult in allocations(stock[c],needs[c]):
            pos = sum(counts[1::3])
            hit = pos if rule[c] else sum(counts)-pos
            candidates.append((counts,mult,hit))
        options.append(candidates)
    zero = (0,)*len(target)

    def branches(i,left):
        for counts,mult,hit in options[i]:
            if all(v<=b for v,b in zip(counts,left)):
                rest = tuple(b-v for v,b in zip(counts,left))
                yield counts,mult,hit,rest

    @lru_cache(maxsize=None)
    def dp(i,left):
        if i==len(products):
            return int(left==zero),0,0
        ways = first = second = 0
        for counts,mult,hit,rest in branches(i,left):
            n,a,b = dp(i+1,rest)
            ways += mult*n
            first += mult*(a+n*hit)
            second += mult*(b+2*a*hit+n*hit*hit)
        return ways,first,second

    ways,first,second = dp(0,target)
    check(ways>0, 'no conditional assignment')
    take,left = {},target
    for i,c in enumerate(products):
        u = rng.randrange(dp(i,left)[0])
        for counts,mult,hit,rest in branches(i,left):
            u -= mult*dp(i+1,rest)[0]
            if u<0:
                take[c] = counts
                left = rest
                break
    check(left==zero and len(take)==len(needs), 'incomplete draw')
    dp.cache_clear()
    return take, dict(ways=ways,first=first,second=second)


def random_replay(data,cells,groups,rule):
    pools = defaultdict(lambda:defaultdict(list))
    for (src,lane,s,c),ids in cells.items():
        if src=='prefix':
            for gid in ids:
                pools[lane,data[gid]['camera']][c,s].append(gid)
    chosen,stats = defaultdict(list),{}
    for (lane,cam),pool in sorted(pools.items()):
        rng = Random(int.from_bytes(key('draw',lane,cam),'big'))
        counts = Counter()
        target = []
        for w in range(3):
            for s in STATES:
                rows = groups.get((w,'prefix',lane,s,cam),[])
                counts.update((data[g]['category'],w) for g in rows)
                target.append(len(rows))
        needs = {c:tuple(counts[c,w] for w in range(3)) for c,_ in counts}
        stock = {c:tuple(len(pool[c,s]) for s in STATES) for c in needs}
        take,stat = conditional(stock,needs,tuple(target),rule,rng)
        stats[lane+'/'+cam] = stat
        for c,amounts in sorted(take.items()):
            for j,s in enumerate(STATES):
                available = sorted(pool[c,s])
                rng.shuffle(available)
                for w,n in enumerate(amounts[j::3]):
                    chosen[w,'prefix',lane,s,cam].extend(available.pop() for _ in range(n))
    return chosen,stats


def replay_positions(w,states):
    """Keep DScale3 status order. Place two or three replays in each update."""
    check(len(states)==WINDOW, 'window length')
    graph = nx.DiGraph()
    total = 0
    for lane in ROUTES:
        for state in STATES:
            n = quota(w,lane,state)
            graph.add_node((lane,state),demand=-n)
            total += n
    extra = set(sorted(range(96),key=lambda j:key('extra',w,j))[:total-192])
    for j in range(96):
        graph.add_node(('step',j),demand=2+int(j in extra))
    for i,s in enumerate(states):
        graph.add_edge((ROUTES[i%3],s),i,capacity=1,weight=int.from_bytes(key('slot',w,i)[:6],'big'))
        graph.add_edge(i,('step',i//8),capacity=1)
    _,flow = nx.network_simplex(graph)
    return {i for i,s in enumerate(states) if flow[ROUTES[i%3],s][i]}


def arrange(groups,control,states):
    """Identical old IDs in the same camera/state/window share an exposure position."""
    pairs = defaultdict(list)
    for cell,left in sorted(groups.items()):
        w,src,lane,state,cam = cell
        right = left if src=='new' else control.get(cell,[])
        same = set(left) & set(right)
        sort = lambda ids: sorted(ids,key=lambda g:key('order',g))
        bucket = pairs[w,src,lane,state]
        bucket.extend((g,g) for g in sorted(same))
        bucket.extend(zip(sort(set(left)-same),sort(set(right)-same),strict=True))
    for items in pairs.values():
        items.sort(key=lambda pair:key('place',pair[0]))
    seq = []
    for w in range(3):
        window = states[w*WINDOW:(w+1)*WINDOW]
        old = replay_positions(w,window)
        for i,s in enumerate(window):
            src = 'prefix' if i in old else 'new'
            seq.append(pairs[w,src,ROUTES[i%3],s].pop())
    check(not any(pairs.values()), 'leftover position')
    return list(zip(*seq))


def product_hits(rows,rule):
    return sum(rule[r['category']]==(r['visibility']=='visible') for r in rows)


def profile(rows,rule):
    pos = [r for r in rows if r['visibility']=='visible']
    cells = diff.hist(rows,'category','visibility')
    products = {c:{s:cells[c,s] for s in STATES} for c,_ in cells}
    excess = sum(max(0,v[s]-n) for v in products.values() for s,n in zip(STATES,(24,48,24)))
    return dict(n=len(rows),visible=len(pos),product_rule_hits=product_hits(rows,rule),
                products=products, max_rule_hits=sum(max(v['visible'], v['normal']+v['invisible'])
                                                      for v in products.values()),
                excess_24_48_24=excess if len(rows)==2304 else None,
                px_median=median(r['mask_pixels'] for r in pos),
                px_le512=sum(r['mask_pixels']<=512 for r in pos),
                px_gt4096=sum(r['mask_pixels']>4096 for r in pos),
                share_lt80=sum(5*max(r['quadrant_counts'])<4*r['mask_pixels'] for r in pos),
                types=Counter(r['code'] for r in pos), locations=Counter(r['loc'] for r in pos),
                letters={t:Counter(r['questions'][t]['answer'] for r in rows) for t in diff.TASKS})


def readback(path,raw,routes,states):
    """Read persisted bytes. Compare original rows including both supports and all questions."""
    lines = path.read_bytes().splitlines(keepends=True)
    ids = [json.loads(line)['group_id'] for line in lines]
    check(len(set(ids))==len(ids)==2304,'duplicate or missing group')
    old = []
    for i,g in enumerate(ids):
        check(lines[i]==raw[g] and routes[g][1]==ROUTES[i%3],'not an original row in its lane')
        old.append(routes[g][0]=='prefix')
    for shot in (1,2):
        rows,_,meta = load_manifest(path,diff.TASKS,[],shot=shot)
        check(meta['role']=='train' and meta['questions']==6912 and meta['support_groups']==24*shot,
              'question/reference audit')
    check([r['visibility'] for r in rows]==states,'DScale3 state order')
    for i in range(0,2304,8):
        check(Counter(states[i:i+8])==dict(zip(STATES,(2,4,2))) and sum(old[i:i+8]) in (2,3),
              'update counts')
    for w in range(3):
        for lane in ROUTES:
            ix = range(w*WINDOW+ROUTES.index(lane),(w+1)*WINDOW,3)
            check(Counter(states[i] for i in ix)==dict(zip(STATES,(64,128,64))), 'route counts')
            check(Counter(states[i] for i in ix if old[i])=={s:quota(w,lane,s) for s in STATES},'repeat counts')
    check(sum(old)==622,'replay total')
    return rows,old


def validate(out,raw,routes,states,rule):
    first,second = [readback(out/(name+'.jsonl'),raw,routes,states) for name in NAMES]
    (a,mask),(b,mask2) = first,second
    check(mask==mask2, 'old slot mismatch')
    for i,(r,s) in enumerate(zip(a,b,strict=True)):
        check(r['camera']==s['camera'] and (mask[i] or r==s), 'camera or common new mismatch')
    def margin(rows):
        return Counter((i%3,r['camera'],r['category'],r['support_view_ids'][0]) for i,r in enumerate(rows))
    summary = {name:dict(all=profile(rows,rule),old=profile([r for r,o in zip(rows,mask) if o],rule),
                         windows=[]) for name,rows in zip(NAMES,(a,b))}
    for i in range(0,2304,WINDOW):
        x,y = a[i:i+WINDOW], b[i:i+WINDOW]
        check(margin(x)==margin(y),'window support or product margin')
        totals = Counter((r['category'],r['visibility']=='visible') for r in x)
        check(len(totals)==48 and set(totals.values())=={16},'product visibility target')
        for name,rows in zip(NAMES,(x,y)):
            summary[name]['windows'].append(profile(rows,rule))
    check(summary[NAMES[0]]['all']['excess_24_48_24']==60,'three-state excess')
    common = dict(old_shared=len({r['group_id'] for r in a}&{r['group_id'] for r in b})-1682,
                  old_same_position=sum(o and x==y for x,y,o in zip(a,b,mask)),
                  new_hits=product_hits([r for r,o in zip(a,mask) if not o],rule),
                  repeated=[sum(mask[i:i+WINDOW]) for i in range(0,len(mask),WINDOW)],
                  equal_prompts={t:sum(o and r['questions'][t]['prompt']==s['questions'][t]['prompt']
                                       for r,s,o in zip(a,b,mask)) for t in diff.TASKS})
    return dict(summary=summary,common=common)


def moments(stats,new_hits):
    expected = new_hits+sum(z['first']/z['ways'] for z in stats.values())
    variance = sum((z['second']*z['ways']-z['first']**2)/z['ways']**2 for z in stats.values())
    return dict(expected=expected,sd=sqrt(variance),components=stats)


def build(root,out):
    check(__debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES'), 'CPU only')
    check(out.parent==root/'scores' and out.name.startswith('balance-panels-')
          and out.resolve()==out and not out.exists(), 'new evidence folder only')
    raw,data,routes,cells = inputs(root)
    new = [v for gid,v in data.items() if routes[gid][0]=='new']
    states = [r['visibility'] for r in new]
    rule = diff.majority([dict(r,yes=r['visibility']=='visible') for r in new])
    groups = matched(data,cells)
    control,stats = random_replay(data,cells,groups,rule)
    arms = arrange(groups,control,states)
    out.mkdir()
    hashes = {}
    for name,ids in zip(NAMES,arms,strict=True):
        payload = b''.join(raw[g] for g in ids)
        with (out/(name+'.jsonl')).open('xb') as f:
            f.write(payload)
        hashes[name] = sha256(payload).hexdigest()
    info = validate(out,raw,routes,states,rule)
    files = [Path(__file__),Path(diff.__file__),Path(__file__).with_name('scale_inventory.py'),
             Path(__file__).with_name('score_io.py')]
    info.update(manifests=hashes, inputs={name:diff.PANELS[k] for k,name in SOURCES.items()},
                exclusion_ids_only=HOLD, seed='DScale9/42', rule=rule,
                conditional=moments(stats,info['common']['new_hits']),
                source={f.name:sha256(f.read_bytes()).hexdigest() for f in files},
                python=sys.version,networkx=nx.__version__)
    for name,digest in hashes.items():
        check(sha256((out/(name+'.jsonl')).read_bytes()).hexdigest()==digest,'published bytes changed')
    with (out/'summary.json').open('x') as f:
        json.dump(info,f,sort_keys=True,indent=2)
        f.write('\n')
    print(json.dumps(dict(manifests=hashes,common=info['common'],expected=info['conditional']['expected'],
                          sd=info['conditional']['sd'],
                          hits=[info['summary'][name]['all']['product_rule_hits'] for name in NAMES])))


if __name__ == '__main__':
    build(Path(os.environ['LT_ROOT']),Path(sys.argv[1]))
