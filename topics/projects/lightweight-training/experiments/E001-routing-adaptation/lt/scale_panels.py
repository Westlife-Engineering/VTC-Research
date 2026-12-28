"""DScale2. Build three paired training suffixes in a fresh CPU audit folder."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import networkx as nx

from . import scale_inventory as inv, train_extension as base
from .data_build import key, verify, mask_counts
from .score_io import check

NAMES = ('scale_new_2304','scale_replay_2304','scale_camera_2304')
N = 2304
BLOCK = {'normal': 1, 'visible': 2, 'invisible': 1}
FIELDS = inv.FIELDS
ROUTES = inv.ROUTES


def candidates(prefix, good):
    old = {}
    for i,r in enumerate(prefix):
        eligible = [(v,f) for v,f in good[r['group_id']] if v['camera'] != r['camera']
                    and v['visibility'] == r['visibility'] and f[0] == r['code']]
        if eligible:
            old[i] = eligible
    return old


def convex(g, a, b, capacity, target, weight):
    """Marginal arcs for a separable quadratic cost."""
    for i in range(capacity):
        node = (a,b,i)
        g.add_edge(a,node,capacity=1,weight=weight*(2*(i-target)+1))
        g.add_edge(node,b,capacity=1)


def fresh(prefix, old, good, ids):
    # First allocate status counts. Use dual-eligible objects at most once.
    classes = defaultdict(list)
    for gid in sorted(ids,key=lambda a:key('fresh',a)):
        if good[gid]:
            classes[good[gid][0][0]['category'],inv.state_key(good[gid])].append(gid)
    available = Counter((prefix[i]['category'],prefix[i]['visibility']) for i in old)
    graph = nx.DiGraph()
    graph.add_node('sink', demand=N)
    for state,k in BLOCK.items():
        graph.add_node(state,demand=-k*N//4)
    for cat in sorted({cat for cat,_ in classes}):
        convex(graph,cat,'sink',150,96,3)
        for state,k in BLOCK.items():
            slot = ('slot',cat,state)
            cap = available[cat,state]
            limit = 32 if state=='normal' else 150
            graph.add_edge(state,slot,capacity=cap)
            if state!='normal':
                graph.add_edge(state,('overflow',cat,state),capacity=limit,weight=600)
                graph.add_edge(('overflow',cat,state),slot,capacity=limit)
            convex(graph,slot,('quota',cat,state),limit,24*k,1)
    for (cat,flags),objects in sorted(classes.items()):
        graph.add_edge((cat,flags),cat,capacity=len(objects))
        for state in BLOCK:
            if state[0].upper() in flags:
                graph.add_edge(('quota',cat,state),(cat,flags),capacity=len(objects))
    _,flow = nx.network_simplex(graph)
    # Assign cameras jointly for each chosen product, keeping exposure dispersed.
    by_cat = defaultdict(dict)
    for (cat,flags),objects in sorted(classes.items()):
        for state in BLOCK:
            count = flow['quota',cat,state].get((cat,flags),0)
            for _ in range(count):
                gid = objects.pop()
                by_cat[cat][gid] = [p for p in good[gid] if p[0]['visibility']==state]
    return camera_assignment(by_cat)


def camera_assignment(by_cat):
    chosen = {}
    for cat,options in sorted(by_cat.items()):
        g = nx.DiGraph()
        g.add_node('sink',demand=len(options))
        for ident,choices in options.items():
            g.add_node(ident,demand=-1)
            for r,_ in choices:
                g.add_edge(ident,r['camera'],capacity=1,weight=int(key('camera',r['view_id'])[:5],16)%10)
        for cam in base.CAMERAS:
            convex(g,cam,'sink',len(options),0,10)
        _,flow = nx.network_simplex(g)
        for ident,choices in options.items():
            chosen[ident], = [p for p in choices if flow[ident][p[0]['camera']]]
    return chosen


def hubs(v, code, loc):
    """Prefer same product, then same camera and positive labels."""
    cat,cam = v['category'],v['camera']
    return {('all',):10000, ('cam',cam):9800, ('cat',cat):250,
            ('cat',cat,code):220, ('catcam',cat,cam):50,
            ('catcam',cat,cam,code):10, ('allmatch',cat,cam,code,loc):0}


def couple(prefix, old, new, state):
    """Match each fresh view to one eligible prefix row with fixed per-route supply."""
    graph = nx.DiGraph()
    for lane in range(3):
        graph.add_node(lane,demand=-BLOCK[state]*N//12)
    for i in old:
        r = prefix[i]
        if r['visibility']!=state:
            continue
        node = ('orig',i)
        graph.add_edge(i%3,node,capacity=1)
        for h,cost in hubs(r,r['code'],r['loc']).items():
            graph.add_edge(node,h,capacity=1,weight=cost)
    for gid,(r,facts) in new.items():
        if r['visibility']!=state:
            continue
        graph.add_node(gid,demand=1)
        for h in hubs(r,*facts[:2]):
            graph.add_edge(h,gid,capacity=1)
    _,flow = nx.network_simplex(graph)
    pools = defaultdict(list)
    for lane in range(3):
        for node,n in flow[lane].items():
            if n:
                h, = [h for h,v in flow[node].items() if v]
                pools[h].append(node[1])
    pairs = []
    for h,indices in pools.items():
        objects = [gid for gid,n in flow[h].items() if n]
        for i,gid in zip(indices,objects,strict=True):
            pairs.append((i,gid))
    return pairs


def assignment(prefix, old, new):
    pairs = [pair for state in BLOCK for pair in couple(prefix,old,new,state)]
    alternatives = defaultdict(dict)
    for i,gid in pairs:
        alternatives[prefix[i]['category']][i] = old[i]
    camera = camera_assignment(alternatives)
    return pairs,camera


def priority(prefix,pairs,new):
    # First 192 updates require matching products. Disperse unmatched examples
    # in the last 96 updates instead of ending on concentrated product shifts.
    lanes = defaultdict(list)
    for i,gid in pairs:
        r = prefix[i]
        lanes[i%3,r['visibility']].append((i,gid))
    shared = {}
    for lane,part in lanes.items():
        route,state = lane
        match = [p for p in part if prefix[p[0]]['category']==new[p[1]][0]['category']]
        different = [p for p in part if prefix[p[0]]['category']!=new[p[1]][0]['category']]
        k = BLOCK[state]*128
        shared[str(route)+'|'+state] = len(match)
        check(len(match)>=k,'insufficient prefix pairs '+str(shared))
        match.sort(key=lambda p:key('joint',p[0]))
        part[:] = sorted(different+match[k:],key=lambda p:key('last',p[0])) + match[:k]
    ordered = []
    for j in range(N//12):
        schedule = sorted(enumerate(('normal','visible','visible','invisible')),
                          key=lambda p:key('scale',j,p[0]))
        for i,(_,state) in enumerate(schedule*3):
            ordered.append(lanes[i%3,state].pop())
    check(not any(lanes.values()),'unused pair')
    return ordered,shared


def replay_menu(source,target,field):
    """Retain all text, remap the letter to the actual semantic truth."""
    menu = source['questions'][field]
    q = target['questions'][field]
    value = q['semantic_answer']
    answer, = [k for k,v in menu['option_ids'].items() if v==value]
    target['questions'][field] = dict(menu,question_id=q['question_id'], semantic_answer=value,
                                      answer=answer,target=menu['letters'].index(answer))


def render(rows, groups, supports, replay, seen):
    output,counts = [],Counter()
    for start in range(0,len(rows),4):
        block = [base.make_row(r,groups,supports,seen,set(),facts) for r,facts in rows[start:start+4]]
        a,b = [r for r in block if r['visibility']=='visible']
        base.questions(a,next(r for r in block if r['visibility']=='invisible'),counts)
        base.questions(b,next(r for r in block if r['visibility']=='normal'),counts)
        for i,r in enumerate(block):
            for field in FIELDS:
                replay_menu(replay[start+i],r,field)
        output.extend(block)
    return output


FACTS = '4945b4cb0d5138dc9eafb8bd9cf77295bdfb1c73144d431f1449c6516cfab475'
CACHE = 'scale-panels-source-20261228T065404Z-18587d73-bb27-45f9-b7b8-0a291a63b6eb'


def load_facts(root,groups,pools,cached):
    if cached:
        data = (root/'scores'/CACHE/'facts.json').read_bytes()
    else:
        source = inv.classify(groups,{n:pools[n] for n in ('prefix','unused')})
        facts = {r['view_id']:f for rows in source.values() for r,f in rows}
        data = (json.dumps(facts,sort_keys=True)+'\n').encode()
    check(sha256(data).hexdigest()==FACTS,'mask cache')
    facts = json.loads(data)
    out = {}
    for gid in sorted(pools['prefix']|pools['unused']):
        out[gid] = [(r,facts.pop(r['view_id'])) for r in groups[gid].values()
                    if r['view_id'] in facts]
    check(not facts,'mask coverage')
    return out


def same(a,b):
    check(len(a)==len(b),'unequal lengths')
    positive = [(r,s) for r,s in zip(a,b) if r['visibility']=='visible']
    def equal(*fields):
        return sum(all(r[f]==s[f] for f in fields) for r,s in zip(a,b))
    return dict(n=len(a),product=equal('category'),camera=equal('camera'),
                product_camera=equal('category','camera'),
                support=sum(r['support_view_ids'][0]==s['support_view_ids'][0] for r,s in zip(a,b)),
                visible=len(positive),positive_type=sum(r['code']==s['code'] for r,s in positive),
                positive_loc=sum(r['loc']==s['loc'] for r,s in positive),
                positive_joint=sum(r['loc']==s['loc'] and r['code']==s['code'] for r,s in positive),
                **{k:{f:sum(r['questions'][f][k]==s['questions'][f][k] for r,s in zip(a,b))
                      for f in FIELDS} for k in ('answer','semantic_answer','question_id','prompt')})


def summarize(rows):
    counts = inv.distribution(rows)
    return {k:v for k,v in counts.items() if k not in ('positives','states_by_cell')}


def summarize_window(arms):
    return dict(arms={n:summarize(rows) for n,rows in arms.items()},
                pairs={n+'--'+m:same(arms[n],arms[m])
                       for i,n in enumerate(NAMES) for m in NAMES[i+1:]})


def confirm(row, groups, supports):
    """Check raw PNG and official type again without relying on the cached assignment."""
    from .data_build import LOC, TYPES, NONE
    src = groups[row['group_id']][row['camera']]
    check(src['visibility']==row['visibility'] and row['category']==src['category']
          and src['source_sha256']==row['image_sha256'] and src['rgb_sha256']==row['rgb_sha256']
          and row['view_id']==src['view_id'] and row['role']==src['role']=='train','query')
    ids = supports['train',row['category']]
    refs = [groups[gid][row['camera']] for gid in ids]
    check(row['support_group_ids']==ids and row['support_role']=='train'
          and row['support_view_ids']==[s['view_id'] for s in refs]
          and row['support_sha256s']==[s['source_sha256'] for s in refs]
          and all(s['visibility']=='normal' for s in refs),'reference')
    if src['visibility']=='visible':
        counts = mask_counts(src)
        check(row['code']==src['official_view_code']==src['object_defect_code']
              and TYPES[row['code']].lower()==src['defect_type'],'type')
        check(counts==row['quadrant_counts'] and sum(counts)==row['mask_pixels']
              and 5*max(counts)>=3*sum(counts) and row['loc']==list(LOC)[counts.index(max(counts))],
              'quadrant')
    else:
        check(row['loc']==row['code']==NONE and src['official_view_code']=='OK'
              and not src['mask_member'] and not src['mask_sha256'],'negative')
        if row['visibility']=='invisible':
            sib, = [s for s in groups[row['group_id']].values() if s['view_id']==row['positive_sibling']]
            check(sib['visibility']=='visible' and sum(mask_counts(sib))>0,'sibling')


def validate_alignment(arms,prefix,unused):
    fresh_rows,replay,alt = [arms[n] for n in NAMES]
    old = {r['group_id']:i for i,r in enumerate(prefix)}
    for name,rows in arms.items():
        check(len(rows)==len({r['group_id'] for r in rows})==N,name)
        for j in range(0,N,8):
            check(Counter(r['visibility'] for r in rows[j:j+8])=={s:2*k for s,k in BLOCK.items()},
                  'per-update composition')
        for j in range(0,N,24):
            for lane in range(3):
                check(Counter(r['visibility'] for r in rows[j+lane:j+24:3])==
                      {s:2*k for s,k in BLOCK.items()},'per-route composition')
    for j,(n,r,a) in enumerate(zip(fresh_rows,replay,alt,strict=True)):
        i = old[r['group_id']]
        check(r==prefix[i] and i%3==j%3,'original row or route')
        check(n['group_id'] in unused,'not fresh')
        check(r['group_id']==a['group_id'] and r['category']==a['category']
              and r['camera']!=a['camera'] and r['code']==a['code']
              and r['support_group_ids']==a['support_group_ids'],'alternate camera')
        check(n['visibility']==r['visibility']==a['visibility'],'visibility mismatch')
        check(j>=1536 or n['category']==r['category'],'early product mismatch')
        for f in FIELDS:
            ref = r['questions'][f]
            for q in (n['questions'][f],a['questions'][f]):
                check(q['prompt']==ref['prompt'] and q['option_ids']==ref['option_ids'],
                      'question drift')
                check((q['semantic_answer']==ref['semantic_answer'])==(q['answer']==ref['answer']),
                      'semantic remapping')


def build(root,out,cached=False):
    check(__debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU with assertions')
    check(out.resolve().parent==(root/'scores').resolve() and
          out.name.startswith('scale-panels-'),'drafts only')
    out.mkdir()
    panels,groups,pools = inv.inventory(root)
    good = load_facts(root,groups,pools,cached)
    prefix = panels['warm']+panels['a2_extra']
    supports = {('train',r['category']):r['support_group_ids'] for r in prefix}
    old = candidates(prefix,good)
    new = fresh(prefix,old,good,pools['unused'])
    pairs,cam = assignment(prefix,old,new)
    order,shared = priority(prefix,pairs,new)
    print('matched',shared,flush=True)
    replay = [prefix[i] for i,gid in order]
    seen = set()
    fresh_rows = render([new[gid] for i,gid in order],groups,supports,replay,seen)
    print('fresh RGB verified',flush=True)
    alt = render([cam[i] for i,gid in order],groups,supports,replay,seen)
    print('alternate RGB verified',flush=True)
    arms = dict(zip(NAMES,[fresh_rows,replay,alt]))
    validate_alignment(arms,prefix,pools['unused'])
    outputs = {}
    for name,rows in arms.items():
        for row in rows:
            confirm(row,groups,supports)
        path = out/(name+'.jsonl')
        with path.open('xb') as f:
            f.write(base.wire(rows))
        outputs[name] = sha256(path.read_bytes()).hexdigest()
        for shot in (1,2):
            loaded,questions,_ = base.load_manifest(path,base.FIELDS,[],shot)
            check(len(loaded)==N and len(questions)==N*4,'schema')
        print(name,outputs[name],flush=True)
    windows = {}
    for start,end in ((0,768),(768,1536),(1536,2304),(0,1536),(0,2304)):
        part = {n:rows[start:end] for n,rows in arms.items()}
        stats = summarize_window(part)
        stats['routes'] = {name:summarize_window({n:r[i::3] for n,r in part.items()})
                           for i,name in enumerate(ROUTES)}
        windows[str(start)+'-'+str(end)] = stats
    modules = ('scale_panels','scale_inventory','train_extension','selection_data','tune_extension',
               'data_build','score_io','data')
    summary = dict(matched=shared,windows=windows,python=sys.version,networkx=nx.__version__,
                   revision=base.REV,catalog=base.CATALOG,identity=base.S0,data_lock=inv.LOCK,
                   train=inv.selection.LOCKS,reserved=inv.HOLD,mask_facts=FACTS,outputs=outputs,
                   sources={n:sha256(Path(__file__).with_name(n+'.py').read_bytes()).hexdigest()
                            for n in modules})
    blob = (json.dumps(summary,sort_keys=True,indent=2)+'\n').encode()
    with (out/'summary.json').open('xb') as h:
        h.write(blob)
    print('summary',sha256(blob).hexdigest())


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--cached',action='store_true')
    args = parser.parse_args()
    build(Path(os.environ['LT_ROOT']),args.out,args.cached)
