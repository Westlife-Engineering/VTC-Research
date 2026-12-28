"""CPU replay of registered B1 measurements. No device or prediction export."""
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .records import REGISTER, digest, labels, matches_run_uri, read
from .request_fixed import audit, prefix
from .request_paths import EOS
from .request_protocol import validate
from .request_stats import summarize
from .request_timing import validate_traces
from .score_io import check
from .timing_brief import telemetry
from .timing_panel import timing_panel


def lines(path):
    with path.open() as f:
        return [json.loads(s) for s in f]


def receipt(d):
    record = read(REGISTER/(d.name+'.json'))
    index = d/'evidence.json'
    check(matches_run_uri(record,d) and record['run_id']==d.name
          and record['status']=='passed' and digest(index)==record['evidence'][0]['sha256'],
          'unregistered evidence')
    for filename, meta in read(index).items():
        f = d/filename
        check(d in f.resolve().parents and f.stat().st_size==meta['size']
              and digest(f)==meta['sha256'], 'evidence mismatch '+filename)
    c, request, result, end = [read(d/f) for f in ('config.json','request.json','result.json','exit.json')]
    src = Path(c['source_dir'])
    check(record['label']==c['label'] and record['action']==c['action']
          and record['parent_run_ids']==c['parents']
          and record['config_hash']==request['config_sha256']==digest(d/'config.json')
          and record['working_tree_hash']==c['source_hash']==digest(src/'sha256.json')
          and record['environment']==c['env_hash'] and record['git_commit']==c['commit'],
          'registration mismatch')
    for f,h in read(src/'sha256.json').items():
        check(digest(src/f)==h,'snapshot mismatch '+f)
    state = request['state']
    gpu = end['gpu']
    check(gpu in range(2,8) and request['gpu']==record['hardware']['gpu']==gpu
          and state['uuid']==record['hardware']['uuid'] and '3090' in state['name']
          and not state['pids'] and state['mem']<500 and state['util']<=5, 'initial occupancy')
    check(end['status']=='passed' and end['rc']==0 and end['seconds']<c['timeout_seconds']<=1740
          and end['free_bytes']>=(30<<30) and result['complete'] and not result['cache_hits']
          and not result['cache_writes'] and result['items']==384, 'completion or scope')
    handoff = {}
    if 'LT_TIMING_WAIT=1' in request['command']:
        launch = read(d/'handoff.json')
        check((d/'cpu_ready').is_file() and launch['gpu']==gpu and launch['uuid']==state['uuid']
              and launch['pid']==request['worker_pid']==end['pid']
              and 0<request['cpu_preflight_s']<end['seconds']
              and 0<launch['release_to_observation_s']<end['seconds'], 'handoff mismatch')
        handoff = dict(cpu_preflight_s=request['cpu_preflight_s'],
                       release_to_observation_s=launch['release_to_observation_s'])
    if (d/'reservation_return.json').is_file():
        note = read(d/'reservation_return.json')
        check(c['label']=='T7' and note['initial_scope']=='2,3,4,5' and note['final_scope']=='4'
              and note['gpu']==gpu and note['uuid']==state['uuid'] and note['original_held']
              and note['at']>=end['at'],'unverified scope change')
        handoff['scope_changed'] = True
    return c, result, end, dict(group=c['label'], run=d.name, status=record['status'], evidence=record['evidence'][0]['sha256'],
              gpu=gpu, uuid=state['uuid'], initial_MiB=state['mem'], seconds=end['seconds'],
              gpu_hours=record['gpu_hours'], measured=result['processed'], warm=result.get('warm_samples',0), **handoff)


def observations(d, c, meta, end, job):
    obs = lines(d/'device.jsonl')
    if c['suite']=='bank_build':
        schedule = list(range(25))
    elif c['suite']=='pilot':
        schedule = [0,0,c['measured']*len(meta['arms'])]
    else:
        schedule = None
    if schedule:
        check([x['progress'] for x in obs]==schedule and all(
            x['index']==job['gpu'] and x['uuid']==job['uuid'] and x['pids']==[end['pid']]
            and '3090' in x['name'] for x in obs)
            and all(x['wall_ns']<y['wall_ns'] for x,y in zip(obs,obs[1:])), 'device observations')
        job.update(checked=len(obs))
    else:
        data = telemetry(obs,meta,end['gpu'],len(meta['arms']))
        check(data['uuid']==job['uuid'], 'different GPU')
        job.update(data)


def check_bank(d, c, job):
    build = c['suite']=='bank_build'
    receipt = read(d/('bank_build.json' if build else 'bank_loaded.json'))
    products = receipt['products']
    check(len(products)==24 and all(x['created']==build for x in products.values()),'missing product')
    if build:
        for name,r in products.items():
            check(digest(d/'loo'/(name+'.npz'))==r['cache_sha256'], 'leave-one-out asset drift')
    else:
        check(c['bank_cache_sha256']==receipt['cache_sha256'] and c['bank_parent'] in c['parents'],
              'bank cache identity')
        parent = d.parent/c['bank_parent']
        check(c['bank_receipt_sha256']==digest(parent/'bank_build.json'), 'bank parent')
        baseline = read(parent/'bank_build.json')['products']
        for k,p in products.items():
            check(all(v==baseline[k][key] for key,v in p.items()
                      if key not in ('load_ns','created','elapsed_ns')), 'bank state changed')
    job.update(products=len(products), bank_sha256=receipt['cache_sha256'],
               library_s=receipt['elapsed_ns']/1e9, library_bytes=receipt['unique_tensor_bytes'],
               r69_fit_bytes=receipt['cache_bytes'])
    for name in ('p61','r69'):
        job[name+'_bytes'] = sum(x[name+'_tensor_bytes'] for x in products.values())


def check_product_loads(loads, warm, measured, repeats, job):
    """One combined host-to-device preparation, explicitly outside each set of four requests."""
    from statistics import median
    expected = [(r,i,row['category']) for r in range(-1,repeats)
                for i,row in enumerate(warm if r<0 else measured)]
    size = 801*(1<<20)+4608
    check(len(loads)==len(expected) and all((x['repeat'],x['index'],x['category'])==key
          and x['transfer_bytes']==size and x['allocated_bytes']>=size
          and type(x['elapsed_ns']) is int and x['elapsed_ns']>0
          for x,key in zip(loads,expected,strict=True)), 'invalid product loads')
    times = [x['elapsed_ns'] for x in loads if x['repeat']>=0]
    job.update(product_loads=len(times),product_load_bytes=size,product_p50_ms=median(times)/1e6,
               product_setup_s=sum(times)/1e9,product_allocated_max=max(x['allocated_bytes'] for x in loads))


def check_payload(x, a):
    """Online reference H2D may differ from logical reads on a GPU cache hit."""
    meta = x['layout'][-1]['meta']
    need = 0
    if a['route']=='P61-160510':
        need = 666*(1<<20) + (4608 if x['branch']=='B' else 0)
    elif a['route']=='R69-MAD':
        need = 261*(1<<20)
    check(meta.get('bank_bytes',0)==need, 'incorrect logical bank size')
    if need:
        check(x['branch']==meta['branch'] and meta['bank_references']==32, 'bank branch')
    single = 256*(3584+4*1280)*2 if a['mode'] in ('prefetch','upload') else 0
    check(x['transfer_bytes']==(0 if a.get('hot') else need+single), 'incorrect reference transfer')

def references(d, meta, rows, job):
    builds = meta['reference_build']
    if 'n' in builds or not builds:  # T6p and T6 only have a single 448 grid.
        builds = {'448':builds}
    for side,item in builds.items():
        if not item:
            continue
        directory = d if len(builds)==1 else d/side
        records = lines(directory/'references.jsonl')
        keys = {r['support_view_ids'][0] for r in rows}
        check(len(records)==item['n']==len(keys) and {r['sid'] for r in records}==keys
              and all(r['size']==item['per_ref_bytes']==(int(side)//28)**2*(3584+4*1280)*2
                      and r['elapsed_ns']>0 and len(r['hashes'])==2 for r in records)
              and sum(r['elapsed_ns'] for r in records)==item['total_ns'], 'reference setup')
        if side=='672':
            from .timing_bank import BANK, _inventory
            refs = {}
            for product in _inventory({r['category'] for r in rows}):
                for r in read(BANK/product/'bank.json')['references']:
                    h = r['features']
                    check(r['role']=='bank' and r['view_id'] not in refs, 'duplicate or non-bank reference')
                    refs[r['view_id']] = dict(z=h['merger'],h16=h['layer16'])
            shared = [r for r in records if r['sid'] in refs]
            check(len(shared)==(2 if len(rows)==10 else 21) and
                  all(refs[r['sid']]==r['hashes'] for r in shared), 'legacy visual feature mismatch')
            job['legacy_features_exact'] = len(shared)
        for k,v in item.items():
            job['reference_'+side+'_'+k] = v


def fingerprint(obj):
    return sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


class Parity:
    """Verify actual prefill inputs, positions and answers independently of timings."""
    def __init__(self):
        self.weights, self.first, self.natural, self.prefix = {}, {}, {}, {}

    def observe(self, c, models, records):
        arms = {a['name']:a for a in c['timing_arms']}
        for a in arms.values():
            key = a['key']
            model = models[key]
            check(model.get('init_sha256')==a.get('init_sha256') and model.get('arch')==a.get('arch')
                  and self.weights.setdefault(key,model)==model, 'model drift')
        repeated = 0
        for x in records:
            if x['repeat']>0:
                continue  # validate_traces already checked exact repeat stability.
            a = arms[x['arm']]
            # Same system under cold, warm, asynchronous, clocked, and fixed length variants.
            key = (x['qid'],x.get('side',448),a['key'],a['route'],a['k'],a['kr'])
            fixed = [x[k] for k in ('view','reference','field','answer','packed_sha256','positions',
                                    'layout','input_length','option_ids','options','pred')]
            first = fingerprint([fixed,x['ids'][0]])
            repeated += key in self.first
            check(self.first.setdefault(key,first)==first, 'prefill mismatch '+repr(key))
            ids = prefix(x['ids'])
            check(self.prefix.setdefault(key,ids)==ids, 'answer prefix mismatch '+repr(key))
            if x['stop']!='fixed':
                natural = fingerprint([x['ids'],x['text'],x['stop']])
                check(self.natural.setdefault(key,natural)==natural, 'answer mismatch '+repr(key))
        return repeated


def align_answers(natural, controlled):
    """Match by request and arm even when the Williams sequences have different widths."""
    by_request = {(r['qid'],r['repeat'],r['arm']):r for r in natural}
    check(len(by_request)==len(natural),'repeated natural answer')
    keys = ('group_id','qid','index','repeat','arm','view','reference','field','answer','kq','kr',
            'input_length','packed_sha256','layout','positions','option_ids','options','pred')
    for x in controlled:
        r = by_request.pop((x['qid'],x['repeat'],x['arm']),None)
        check(r is not None and r['stop'] in ('eos','limit') and x['stop']=='fixed'
              and all(r[k]==x[k] for k in keys) and r['ids']==prefix(x['ids']),
              'natural and fixed decode diverged')
    return len(controlled)


def fixed_replay(c, raw, job):
    d, = labels('T6')
    base,_,_,_ = receipt(d)
    check(base['label']=='T6' and base['suite']=='wall' and base['max_ids']==c['max_ids']
          and base['timing_sha']==c['timing_sha'], 'fixed length reference')
    job['natural_prefix_matches'] = align_answers(lines(d/'measurements.jsonl'),raw)
    if c.get('pilot_fixed'):
        counts = [audit(x) for x in raw]
        valid = sum(n for n,_ in counts)
        job.update(kv_exact=len(raw),natural_steps=valid,forced_steps=8*len(raw)-valid,
                   post_eos_drift=sum(d for _,d in counts),affected_requests=sum(d>0 for _,d in counts),
                   max_decode_error=max(s['max_absolute'] for x in raw for s in x['decode_audit']['steps']))
    else:
        pilot, = labels('T12p')
        pc,_,_,_ = receipt(pilot)
        check(pc.get('pilot_fixed') and pc['timing_sha']==c['timing_sha'], 'expected T12p')
        ids = {(r['qid'],r['repeat'],r['arm']):r['ids'] for r in raw}
        samples = lines(pilot/'measurements.jsonl')
        check(len(samples)==30 and all(ids[x['qid'],x['repeat'],x['arm']]==x['ids'] for x in samples),
              'controlled pilot and formal IDs disagree')
        job['full_pilot_matches'] = len(samples)


def replay(d, parity):
    c, result, end, job = receipt(d)
    names = validate(c)
    job.update(suite=c['suite'])
    if c['suite']=='bank_build':
        observations(d,c,{},end,job)
        check_bank(d,c,job)
        check(result['processed']==24 and result['cache_sha256']==job['bank_sha256'],'build receipt')
        return job,c,{},[],{}
    if 'bank_parent' in c:
        check_bank(d,c,job)
    warm, measured, sha = timing_panel()
    warm, measured = warm[:c['warm']], measured[:c['measured']]
    meta = read(d/'timing_inputs.json')
    check(meta['source']==c['source_hash'] and meta['cpu']==[80,81,82,83] and meta['gpu']==job['gpu']
          and meta['arms']==names and tuple(meta['eos'])==EOS and meta['selection']==sha==c['timing_sha']
          and meta['torch_version']=='2.4.1+cu121' and meta['active_pid']==end['pid']
          and meta['visible']==job['uuid'] and meta['clock']=='perf_counter_ns'
          and meta['cpu_clock']=='process_time_ns', 'request conditions')
    observations(d,c,meta,end,job)
    references(d,meta,warm+measured,job)
    raw = lines(d/'measurements.jsonl')
    data = validate_traces(c,warm,measured,raw)
    check((d/'product_loads.json').exists()==bool(c.get('product_held')), 'incorrect product setup scope')
    if c.get('product_held'):
        check_product_loads(read(d/'product_loads.json'),warm,measured,c['repeats'],job)
        starts = {}
        for x in data:
            starts.setdefault((x['repeat'],x['index']),set()).add(x['baseline_bytes'])
        job['common_base_count'] = sum(len(s)==1 for s in starts.values())
        job['max_base_spread'] = max(max(s)-min(s) for s in starts.values())
    sizes = {}
    by_name = {a['name']:a for a in c['timing_arms']}
    for x in raw:
        check_payload(x,by_name[x['arm']])
        check(('archive' in x)==bool(c.get('archive_io')) and
              ('transport' in x)==bool(c.get('transfer_probe')) and
              ('stages' in x)==(c['suite']=='stages'), 'diagnostic boundary')
        if 'transport' in x:
            from .request_transport import windows
            trace = x['transport']
            windows(trace['events'],trace['host'],x['arm'].endswith('.tower'))
        if 'archive' in x:
            io = x['archive']
            check(all(type(io[k]) is int and io[k]>0 for k in ('read_ns','jpeg_ns','source_bytes'))
                  and sizes.setdefault(x['qid'],io['source_bytes'])==io['source_bytes']
                  and io['read_ns']+io['jpeg_ns']<x['ttft_ns'],'incomplete input timing')
        entry = (warm if x['repeat']<0 else measured)[x['index']]
        letters = entry['questions'][x['field']]['letters']
        check(x['option_ids']==[ord(letter)-33 for letter in letters]
              and all('A'<=letter<='I' for letter in letters), 'option to ID mapping')
    check(result['processed']==len(data) and len(raw)-len(data)==len(names)*len(warm)==result['warm_samples'],
          'sample counts')
    pilot = c['suite']=='pilot'
    if pilot:
        job.update(max_prefill_delta=max(x['pilot_delta'] for x in raw))
        check(0<=job['max_prefill_delta']<=.25,'dense prefill drift')
    else:
        check(Counter(r['field'] for r in measured)==dict(vis=48,type=48,loc=48,binding=48),
              'field coverage')
        ranks = Counter((x['repeat'],x['field'],x['arm'],x['order']) for x in data)
        width = len(names)
        check(len(ranks)==3*4*width*width and set(ranks.values())=={48//width},'unbalanced positions')
        adjacent = Counter((a['arm'],b['arm']) for a,b in zip(data,data[1:]) if b['order'])
        check(len(adjacent)==width*(width-1) and set(adjacent.values())=={576//width},
              'unbalanced directed predecessors')
    if c.get('pilot_fixed') or c['suite']=='fixed8':
        fixed_replay(c,raw,job)
    job.update(duplicate_inputs=parity.observe(c,meta['models'],data),
               duplicate_warmups=parity.observe(c,meta['models'],[r for r in raw if r['repeat']<0]))
    result_stats = summarize(data,names,len(measured),c['repeats'],draws=32 if pilot else 2000)
    check(result_stats==read(d/'latency.json') and result['total_peak']==max(x['peak_bytes'] for x in data),
          'summary drift')
    return job,c,meta['models'],data,result_stats

def compare_incomplete(d, attempt):
    """Only compare inputs and generated outputs. Quarantine every clock in an incomplete attempt."""
    failed = d.parent/attempt['run_id']
    check(attempt['status'] in ('incomplete','failed') and matches_run_uri(attempt,failed)
          and read(d/'config.json')['label']==attempt['label']==read(failed/'config.json')['label']
          and digest(failed/'evidence.json')==attempt['evidence'][0]['sha256'], 'unregistered retry')
    manifest = read(failed/'evidence.json')
    for f in ('exit.json','config.json'):
        check(digest(failed/f)==manifest[f]['sha256'],'incomplete evidence mismatch')
    end = read(failed/'exit.json')
    if 'request.json' not in manifest:
        check(set(manifest) in ({'exit.json','config.json','stdout.log','launcher.log'},
                                {'exit.json','config.json','stdout.log','launcher.log','cpu_ready'})
              and all(digest(failed/f)==meta['sha256'] for f,meta in manifest.items())
              and not (failed/'request.json').exists() and not (failed/'measurements.jsonl').exists()
              and end['status']=='incomplete' and end['reason'] in ('not dispatched','cancelled')
              and not attempt['hardware']['uuid'] and 'scoped_restored' in (failed/'launcher.log').read_text(),
              'unverified preflight attempt')
        return dict(group=attempt['label'],run=failed.name,status='incomplete',suite='preflight',measured=0,
                    evidence=attempt['evidence'][0]['sha256'],gpu=end.get('gpu'),seconds=end.get('seconds',0),
                    gpu_hours=attempt['gpu_hours'],matched_with_retry=0,reason=end['reason']+' before GPU grant')
    check(digest(failed/'request.json')==manifest['request.json']['sha256'],'incomplete device mismatch')
    device = read(failed/'request.json')
    check(end['status']==attempt['status'] and device['gpu']==end['gpu'] in range(2,8), 'unexpected retry')
    reason = end['reason']
    if end['status']=='failed':
        check(attempt['label']=='T12p' and end['rc']==1 and end['reason']=='exited'
              and digest(failed/'stdout.log')==manifest['stdout.log']['sha256']
              and 'ValueError: decode drift at 6: cached 104506 vs direct [151645, 104506]'
              in (failed/'stdout.log').read_text(), 'unexpected diagnostic failure')
        reason = 'full-prefix argmax disagreement at step index 6'
    matched = 0
    if 'measurements.jsonl' in manifest:
        check(digest(failed/'measurements.jsonl')==manifest['measurements.jsonl']['sha256'],
              'changed incomplete measurements')
        keys = ('arm','repeat','index','order','qid','view','reference','answer','kq','kr','input_length',
                'packed_sha256','layout','positions','options','ids','pred','text','stop','transfer_bytes')
        with (d/'measurements.jsonl').open() as current, (failed/'measurements.jsonl').open() as partial:
            for s in partial:
                if not s.endswith('\n'):
                    break
                new,prior = json.loads(next(current)),json.loads(s)
                check(all(new[k]==prior[k] for k in keys), 'retry output mismatch')
                matched += 1
    return dict(group=attempt['label'], run=failed.name, status=end['status'], measured=0,
                evidence=attempt['evidence'][0]['sha256'], gpu=end['gpu'], uuid=device['state']['uuid'],
                seconds=end['seconds'],gpu_hours=attempt['gpu_hours'],matched_with_retry=matched,
                reason=reason)
