"""Read existing development receipts to bound a move to 11 GiB GPUs. No model/operator execution."""
from __future__ import annotations
from collections import defaultdict
import argparse
import json
from pathlib import Path
import tempfile

import pandas as pd
from signalops.provenance import ROOT,HERE,checked,read,sha,write,digest
from signalops.publish import output

RUNS = {
    'P2b':'20261225T171514Z-gpu41-910d0a9139ff494993a56ba1e2add09c',
    'extension':'20261226T013958Z-gpu41-8945e1bcd3914ec7979717de63f34807',
    'frequency':'20261226T020417Z-gpu41-c4ece5b41ab94652a6b32da78921b055',
    'mechanism':'20261226T023406Z-gpu41-5ae645867473425a97533cad236387b9',
    'sifting':'20261226T024822Z-gpu41-fdd87aaf7b4c453d87362b28affff4f7',
    'dispersion':'20261226T030958Z-gpu41-69f5f7e04d0f4d368032f643417c5db7',
    'binding':'20261226T035905Z-gpu41-0aefddc6addb4986847f1c7a06eb0630',
}
CHECK = 'target-check-20261226T042828Z'
LIMIT_MIB = 11264


def quality(name,run):
    stage = run/'stages'/name
    cert = stage/('quality-verified.json' if name=='P2b' else 'quality-accepted.json')
    record = read(cert)
    if name=='P2b':
        assert read(stage/'accepted.json')['status']=='passed'
        plan = read(stage/'quality-plan.json')+read(run/'stages/P2a/quality-plan.json')
    else:
        assert record['status']=='passed' and record['protocol']==read(stage/'lock.json')['hash']
        plan = read(checked(stage/'quality-plan.json',record['plan']))
    assert set(record['tasks'])=={j['task'] for j in plan} and len(plan)==len(record['tasks'])
    roles = defaultdict(dict)
    packets = []
    for j in plan:
        task = j['task']
        parent = run/'tasks'/task
        rec = read(checked(parent/'accepted.json',record['tasks'][task]))
        path = parent/rec['attempt']
        assert rec['task']==task and rec['kind']=='quality' and read(path/'done.json')==rec
        assert len(rec['pids'])==2
        for role,pid in zip(['query','scorer'],rec['pids']):
            assert roles[rec['session']].setdefault((rec['uuid'],pid),role)==role
        seal,px = [read(checked(path/f,rec['files'][f])) for f in ('seal.json','pixel.json')]
        assert px['seal']==rec['files']['seal.json'] and px['n']==seal['queries']
        packets.append(dict(arm=j['arm'],category=j['cat'],task=task,query_bytes=seal['peak'],
                    reserved_bytes=seal['reserved'],ap_bytes=px['peak'],pixels=px['pixels'],images=px['n']))
    stats = pd.DataFrame(packets)
    # Filter by session, GPU UUID and actual worker PID to exclude all holders and other studies.
    samples = []
    monitored = {}
    for sid,ids in roles.items():
        path = run/'logs'/sid/'gpu-processes.jsonl'
        if not path.exists():
            assert name=='P2b' and read(path.parent/'start.json')['stage']=='P2a'
            continue
        monitored[sid] = sha(path)
        for line in path.read_text().splitlines():
            event = json.loads(line)
            assert 'pids' in event
            by_card = defaultdict(lambda:defaultdict(int))
            for row in event['pids'].splitlines():
                uuid,pid,mb = map(str.strip,row.split(','))
                key = uuid,int(pid)
                if key in ids:
                    by_card[uuid][ids[key]] += int(mb)
            for card,v in by_card.items():
                if 'query' in v and 'scorer' in v:
                    samples.append((v['query']+v['scorer'],sid,event['at'],card))
    assert samples
    observed,sid,time,card = max(samples)
    a = stats.loc[stats.query_bytes.idxmax()]
    b = stats.loc[stats.ap_bytes.idxmax()]
    result = dict(study=name,packets=len(plan),query_peak_bytes=int(a.query_bytes),
        query_reserved_max_bytes=int(stats.reserved_bytes.max()),query_arm=a.arm,query_category=a.category,
        ap_peak_bytes=int(b.ap_bytes),ap_arm=b.arm,ap_category=b.category,ap_pixels=int(b.pixels),
        ap_images=int(b.images),sampled_device_mib=observed,card_samples=len(samples),
        over_11gib_samples=sum(n>LIMIT_MIB for n,*_ in samples))
    sources = dict(run=run.name,protocol=record['protocol'],receipt=sha(cert),tasks=digest(record['tasks']),
        query_task=a.task,ap_task=b.task,telemetry=monitored,sample_session=sid,sample_time=time,uuid=card)
    return result,sources


def dev_signatures(run):
    """Verify content and order without publishing an identifier, image or private mapping."""
    meta = run/'meta'
    scope = read(checked(meta/'pool.json','e1b30a5de15e69927bdd73a6be1232f7e64448a6b474eea67dce99538f19f8a6'))
    pixels = read(checked(meta/'pixels.json','b31aea14d61fb3d934ed7f17af925731b33c1fe62b48ba58ff00c0ca21b80adf'))
    lock = read(run/'stages/frequency/lock.json')
    for key,data in [('scope',scope),('decoded',pixels)]:
        assert digest(data)==lock['protocol']['inputs'][key]
    rows = []
    partition = []
    for cat,cfg in sorted(scope.items()):
        assert cfg['bank'][:3]==[cfg['refs'][v] for v in ('ref','ref2','ref3')]
        for role in ('queries','cal','bank','timed'):
            ids = cfg[role]
            if role=='timed':
                assert set(ids)<=set(cfg['queries'])
            else:
                partition.extend(ids)
            native = [pixels[u]['rgb'] for u in ids]
            assert len(ids)==len(set(ids))
            summaries = {}
            for arm in 'LMHN':
                table = [pixels[u]['shapes'][arm] for u in ids]
                assert len({(p['width'],p['height']) for p in table})==1
                summaries[arm+'_sha256'] = digest([p['rgb'] for p in table])
            assert summaries['N_sha256']==digest(native)
            rows.append(dict(db=cfg['db'],category=cat,role=role,images=len(ids),
                   width=cfg['width'],height=cfg['height'],set_sha256=digest(sorted(native)),**summaries))
    assert len(set(partition))==len(partition)==1272 and set(partition)==set(pixels)
    out = pd.DataFrame(rows)
    assert out.groupby('role').images.sum().to_dict()==dict(queries=926,cal=234,bank=112,timed=104)
    return out


def main(preview):
    assert ROOT.name==RUNS['extension']
    rows,metadata = [],{}
    for name,uid in RUNS.items():
        if preview and name=='binding':
            continue
        row,meta = quality(name,ROOT.parent/uid)
        rows.append(row)
        metadata[name] = meta
        print(name,row['packets'],'query / scorer GiB',
              round(row['query_peak_bytes']/2**30,4),round(row['ap_peak_bytes']/2**30,4),
              'sampled MiB',row['sampled_device_mib'],'over',row['over_11gib_samples'],flush=True)
    inputs = dev_signatures(ROOT.parent/RUNS['frequency'])
    if preview:
        return
    where = HERE/'results/migration'
    out = ROOT/'audits/target-sm75'
    logs = [ROOT/'logs'/(CHECK+'.'+extension) for extension in ('command','exit','log')]
    assert logs[1].read_text().strip()=='0'
    for name in ['integrals.so','nearest.so']:
        assert 'sm_75' in (out/(name+'.elf')).read_text()
        assert 'sm_86' in (out/(name+'.existing')).read_text()
    with tempfile.TemporaryDirectory(dir=where.parent,prefix='.memory-') as folder:
        dest = Path(folder)/'migration'
        output(pd.DataFrame(rows),dest/'memory.csv')
        output(inputs,dest/'dev-inputs.csv')
        files = [*logs,*sorted(out.glob('*'))]
        write(dest/'evidence.json',dict(host='gpu41',run=ROOT.name,scope='development quality only',
            gpu39_execution=False,source=sha(__file__),studies=metadata,
            compiler={str(p.relative_to(ROOT)):sha(p) for p in files},
            published={name:sha(dest/name) for name in ['memory.csv','dev-inputs.csv']}))
        if where.exists():
            for p in dest.iterdir():
                checked(where/p.name,sha(p))
        else:
            dest.rename(where)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview',action='store_true')
    main(parser.parse_args().preview)
