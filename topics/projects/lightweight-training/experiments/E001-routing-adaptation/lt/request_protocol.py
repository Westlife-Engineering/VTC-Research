"""Human-named timing groups and immutable SHA-256 locks. Resolve only at launch."""
import json
import os
from pathlib import Path

from .locks import ROOT, digest
from .score_io import check
from .timing_panel import LOCKS, PANEL_SHA

EXP = Path(os.environ['LT_EXP'])
VERSION = 'rgb-greedy-v1'
CATALOG = 'timing-requests.json'
FIT = 'p61-training-summary.json'
TAPS = {'full': [], 'div': [], 'wide': [16], 'r69-1s': [8,16,24], 'p61-1s': [8,16,24],
        'P61-160510': [8,16,24], 'R69-MAD': [8,16,24]}


def read(path):
    return json.loads(Path(path).read_bytes())


def asset(entry, records):
    """Only an accepted, hash-bound training checkpoint or training-only gate is eligible."""
    rec, = [r for r in records if r['status']=='passed' and r['label']==entry['label']]
    parent = ROOT/'runs'/rec['run_id']
    file = parent/entry['file']
    expected = 'prepare' if entry['file']=='gate.json' else 'train'
    check(file.parent==parent and rec['action']==expected
          and rec['evidence'][0]['sha256']==digest(parent/'evidence.json')
          and read(parent/'evidence.json')[file.name]['sha256']==entry['sha256']==digest(file),
          'asset integrity: '+entry['label'])
    return str(file)


def describe(name, catalog, side):
    tokens = name.split('.')
    check(len(tokens) in (3,4,5), 'arm format')
    outer = side
    if len(tokens)==5:
        check(side==672 and tokens[4]=='448','alternate grid')
        side = 448
    key,route,k = tokens[:3]
    mode = tokens[3] if len(tokens)>=4 else 'cold'
    tower = mode=='tower'
    ahead = mode=='ahead' or tower
    hot = mode=='hot'
    if hot:
        check(side==672 and key=='none' and route in ('P61-160510','R69-MAD') and k=='192',
              'single-product bank control')
        mode = 'solo'
    held = mode=='held'
    if held:
        check(side==448 and key=='none' and route=='full','uncompressed resident control')
        mode = 'resident'
    if ahead:
        check(route in ('P61-160510','R69-MAD') and key=='none', 'legacy prefetch only')
        mode = 'solo'
    n = (side//28)**2
    check(mode in ('cold','both','resident','upload','prefetch','solo') and route in TAPS, 'arm mode')
    check(int(k) in ([n] if route=='full' else ([16,64] if side==448 else [192,72])), 'arm budget')
    if mode=='solo':
        check(key=='none' and (side==672 or route=='full'), 'single prompt')
    if route in ('P61-160510','R69-MAD'):
        check(side==672 and mode in ('solo','resident'),'old system')
    if side==672:
        check(route in ('P61-160510','R69-MAD','wide','full'), 'unsupported high resolution')
    check(mode!='both' or (key=='none' and route=='full'), 'native budget')
    check((key=='none') or (key in catalog['models'] and
          (not key.startswith('a13') or (key[-1]==route[0] and int(k)==16))), 'weights or specialist')
    return dict(name=name, key=key, route=route, k=int(k), kr=n if mode=='both' or held else (0 if mode=='solo' else 16),
                mode=mode, taps=TAPS[route], **(dict(grid_side=side) if outer==672 else {}),
                **(dict(ahead=True) if ahead else {}), **(dict(tower=True) if tower else {}),
                **(dict(hot=True) if hot else {}))


def resolve(path, label):
    check(path.resolve()==(EXP/'configs'/CATALOG).resolve(), 'unexpected manifest')
    catalog = read(path)
    group = catalog['groups'][label]
    suite,side = group['suite'],group['side']
    check(catalog['version']==1 and side in (448,672) and suite in ('wall','pilot','fixed8','stages','bank_build','overlap','file'), 'group')
    pilot = suite=='pilot'
    names = group['arms']
    build = suite=='bank_build'
    if build:
        check(label=='T13b' and not names and side==672, 'offline preparation')
    else:
        check(len(names)==len(set(names)) and (2<=len(names)<= (12 if pilot else 6)), 'arm count')
    records = [json.loads(line) for line in (EXP/'results/runs.jsonl').read_text().splitlines()]
    loaded,parents,arms = {},[],[]
    for name in names:
        arm = describe(name,catalog,side)
        key = arm['key']
        if key!='none':
            entry = catalog['models'][key]
            if key not in loaded:
                loaded[key] = asset(entry,records)
                parents.append(Path(loaded[key]).parent.name)
            arm.update(arch=entry['arch'], init=loaded[key], init_sha256=entry['sha256'])
        arms.append(arm)
    cfg = dict(action='timing', request_suite=VERSION, suite=suite, timing_sha=PANEL_SHA,
               side=side, taps=[16], micro_eval=1, slots=[0], ref_k=[16], deterministic=True,
               panels=list(LOCKS), require_cache=False, repeats=1 if pilot else 3, warm=2 if pilot else 16,
               measured=8 if pilot else 192, max_ids=8, catalog_sha256=digest(path), timing_arms=arms)
    for flag in ('transfer_probe','archive_io','product_held'):
        if group.get(flag):
            cfg[flag] = True
    if group.get('fixed'):
        cfg['pilot_fixed'] = True
    if any(a['route']=='r69-1s' for a in arms):
        cfg['gate'] = asset(catalog['r69'], records)
        cfg['gate_sha256'] = catalog['r69']['sha256']
        parents.append(Path(cfg['gate']).parent.name)
    if any(a['route']=='p61-1s' for a in arms):
        cfg['p61_sha256'] = catalog['p61_sha256']
        check(digest(path.with_name(FIT))==cfg['p61_sha256'], 'training statistics changed')
    if build:
        cfg.update(action='prepare')
    elif side==672:
        from .request_legacy import bind
        cfg.update(bind(records))
        parents.append(cfg['bank_parent'])
    return dict(batch=label, common=cfg, jobs=[dict(label=label,parents=parents)])


def validate(c):
    pilot = c['suite']=='pilot'
    check(c['request_suite']==VERSION and c['action']==('prepare' if c['suite']=='bank_build' else 'timing') and c['timing_sha']==PANEL_SHA
          and c['panels']==list(LOCKS) and c['deterministic'] and c['micro_eval']==1
          and not c['require_cache'] and c['slots']==[0] and c['ref_k']==[16]
          and (c['warm'],c['measured'],c['repeats'])==((2,8,1) if pilot else (16,192,3))
          and c['max_ids']==8 and c['side'] in (448,672) and c['taps']==[16]
          and c['precision']=='BF16 host / FP32 adapter' and c['attention']=='sdpa'
          and {Path(k).stem:v for k,v in c['manifests'].items()}==LOCKS, 'protocol')
    root = Path(c['source_dir'])/'configs'
    catalog = read(root/CATALOG)
    check(digest(root/CATALOG)==c['catalog_sha256'], 'configuration drift')
    group = catalog['groups'][c['label']]
    check(group['suite']==c['suite'] and group['side']==c['side']
          and group['arms']==[a['name'] for a in c['timing_arms']], 'arm drift')
    check(group.get('fixed',False)==c.get('pilot_fixed',False)==(c['label']=='T12p')
          and (not c.get('pilot_fixed') or pilot), 'wrong fixed-length diagnostic')
    for key,groups in (('transfer_probe',('T20p','T21')),('archive_io',('T22p','T22')),
                       ('product_held',('T24p','T24'))):
        check(group.get(key,False)==c.get(key,False)==(c['label'] in groups), 'unregistered clock')
    if c.get('product_held'):
        expect = ['none.P61-160510.192.hot','none.R69-MAD.192.hot','none.wide.192.solo','none.full.576.solo']
        check(group['arms']==expect and c['side']==672 and c['suite']==('pilot' if c['label']=='T24p' else 'wall'),
              'single-product bank panel')
    for arm in c['timing_arms']:
        check(bool(arm.get('hot'))==(bool(c.get('product_held')) and arm['route'] in ('P61-160510','R69-MAD')),
              'bank residency mismatch')
        if c.get('transfer_probe'):
            check(arm.get('ahead') and arm['mode']=='solo', 'wrong transfer probe')
        if c.get('archive_io'):
            check(arm.get('ahead') or arm['mode']=='prefetch','unexpected file request reference')
        expected = describe(arm['name'],catalog,c['side'])
        if arm['key']!='none':
            lock = catalog['models'][arm['key']]
            p = Path(arm['init'])
            check(p.name==lock['file'] and p.parent.name in c['parents'] and digest(p)==lock['sha256'],
                  'checkpoint changed')
            expected.update(arch=lock['arch'], init=str(p), init_sha256=lock['sha256'])
        check(arm==expected, 'changed arm')
        if arm['route']=='r69-1s':
            check(digest(c['gate'])==catalog['r69']['sha256']==c['gate_sha256']
                  and Path(c['gate']).parent.name in c['parents'], 'R69 gate')
        if arm['route']=='p61-1s':
            check(digest(root/FIT)==catalog['p61_sha256']==c['p61_sha256'], 'P61 fit')
    return group['arms']


def fixed_length(c):
    return c['suite']=='fixed8' or c.get('pilot_fixed',False)
