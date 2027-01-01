"""Reconcile per-card handoff, independent guard wake, worker and restoration times."""
from collections import defaultdict
from pathlib import Path
import json

from run_record import digest, read


def evidence_logs(root, expected):
    """Use attempts as identities so that failed and retried jobs remain distinct."""
    found={}
    for path in sorted((root/'logs').glob('*.log')):
        with path.open() as stream:
            try:
                first=json.loads(next(stream))
            except (ValueError,StopIteration):
                continue
            if not isinstance(first,dict) or first.get('event')!='registered':
                continue
            attempt=Path(first['out'])
            if attempt not in expected:
                continue
            if first['run']!=attempt.parent.name or attempt in found:
                raise ValueError(f'inconsistent runtime log {path}')
            groups=defaultdict(list)
            for line in stream:
                if not line.startswith('{"ts"'):
                    continue
                message=json.loads(line)
                if 'gpu' in message:
                    groups[message['gpu']].append(message)
            if sorted(groups)!=sorted(first['devices']):
                raise ValueError(f'incomplete handoff log {path}')
            found[attempt]=(path,digest(path),groups)
    if set(found)!=set(expected):
        raise ValueError('missing runtime receipts '+str(set(expected)-set(found)))
    return found


def audit(lease, records, watchdog, uid):
    gpu=lease['gpu']
    if records[0]['event']=='guard_stability':
        records=records[1:]
    if [r['event'] for r in records]!=['handoff','worker','worker_end','restored']:
        raise ValueError('incomplete or repeated handoff')
    release, worker, closed, restored=records
    before=release['before']
    if not (all(row['gpu']==gpu for row in [*records,watchdog])
            and worker['pid']==closed['pid'] and closed['rc']==lease['rc']
            and release['shell']==watchdog['pid'] and watchdog['event']=='single_worker_continued'
            and watchdog['reason'] in ('occupied','pipe_closed')
            and before['uuid']==restored['uuid']==uid
            and len(before['pids'])==len(restored['pids'])==1
            and before['pids']!=restored['pids'] and restored['used']>=12000):
        raise ValueError('inconsistent card or process evidence')
    times=[lease['start'],*[r['ts'] for r in records],lease['end']]
    if times!=sorted(times) or not release['ts']<=watchdog['ts']<=restored['ts']:
        raise ValueError('disordered lifecycle')
    if abs(times[-1]-times[0]-lease['wall_s'])>.01:
        raise ValueError('lease clock discrepancy')
    return dict(occupied_before_handoff_s=times[1]-times[0],release_to_worker_s=times[2]-times[1],
                worker_process_s=times[3]-times[2],exit_to_verified_s=times[4]-times[3],
                handoff_to_verified_s=times[4]-times[1],verified_to_return_s=times[5]-times[4],
                restored_mib=restored['used'],watchdog_reason=watchdog['reason'])


def reconcile(roots):
    roots=list(roots)
    home=roots[0].parents[1]
    expected={p.parent for r in roots for p in r.glob('attempt-*/dispatch.json')}
    logs=evidence_logs(home,expected)
    results={}
    for attempt,(path,checksum,groups) in logs.items():
        evidence=read(attempt/'evidence.json')
        cfg=read(attempt/'config.json')
        for rank,lease in enumerate(read(attempt/'dispatch.json')['results']):
            gpu=lease['gpu']
            guard=attempt/f'worker-{rank}'/'guard.log'
            if digest(guard)!=evidence[guard.relative_to(attempt).as_posix()]['sha256']:
                raise ValueError('changed watcher receipt')
            details=audit(lease,groups[gpu],read(guard),cfg['before'][str(gpu)]['uuid'])
            results[attempt,rank]=dict(**details,log=path.name,log_sha256=checksum)
    return results
