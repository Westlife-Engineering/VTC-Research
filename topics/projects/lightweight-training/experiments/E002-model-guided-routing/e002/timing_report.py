"""E002 gpu41 pilot wall time, independently reconstructed from process and per-view timestamps."""
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, median


def stamp(text):
    return datetime.fromisoformat(text.replace('Z','+00:00')).timestamp()


def profile(run, out):
    data=run/"summary"
    def rows(name):
        with (data/name).open() as f:
            return list(csv.DictReader(f))
    tasks=rows('dispatch.csv')
    report=json.loads((data/'completeness.json').read_text())
    assert report['passed']
    dispatch=report['dispatch']
    active=[(stamp(r['start']),stamp(r['end']),r['gpu']) for r in tasks]
    edges=sorted(set(p for lo,hi,_ in active for p in (lo,hi)))
    serial=[0,0,0]
    for lo,hi in zip(edges,edges[1:]):
        cards=[gpu for begin,end,gpu in active if begin<=lo and end>=hi]
        assert len(cards)==len(set(cards))
        serial[len(cards)]+=int(hi-lo)
    assert serial[0]==dispatch['gap_s'] and serial[2]==dispatch['overlap_s']
    assert sum(serial)==dispatch['span_s'] and sum(serial[1:])==dispatch['active_s']
    totals={card:sum(int(r['seconds']) for r in tasks if r['gpu']==card) for card in ('6','7')}
    assert sum(totals.values())==serial[1]+2*serial[2]==dispatch['total_gpu_s']
    successful={r['task']:r for r in tasks if r['code']=='0'}
    begins=lambda t: stamp(successful[t]['start'])
    ends=lambda t: stamp(successful[t]['end'])
    first, last=edges[0],edges[-1]
    small_end=max(stamp(r['end']) for r in tasks if r['attempt']=='pilot67-01')
    main_start=min(begins(t) for t in ('q-extract','a-extract'))
    phases=dict(small_and_interventions_s=int(small_end-first),
                gate_retries_wait_s=int(main_start-small_end),remaining_main_s=int(last-main_start))
    assert sum(phases.values())==sum(serial)
    track={k:int(ends(v)-main_start) for k,v in [('gpu6','q-full'),('gpu7','x-full')]}
    logs=run/'logs'
    pid_check=(logs/'pilot67-03/restore.log').read_text().splitlines()
    holds={s.split()[2]:stamp(s.split()[0]) for s in pid_check if ' confirmed ' in s}
    assert set(holds)=={'gpu6','gpu7'}
    handoff=stamp((run/'provenance/handoff.started').read_text().strip())
    cpu=(logs/'score-01/stages.log').read_text().splitlines()
    steps={s.split()[2]:stamp(s.split()[0]) for s in cpu if ' start ' in s}
    times={s.split()[2]:int(stamp(s.split()[0])-steps[s.split()[2]]) for s in cpu if ' done ' in s}
    assert min(steps.values()) >= max(holds.values())
    post_end=stamp(cpu[-1].split()[0])
    assert sum(times.values())==post_end-min(steps.values())
    stages=rows('timing_stages.csv')
    prep=[float(r['seconds']) for r in stages if r['name']=='prepare-data' and r['status']=='passed']
    env=(logs/'bootstrap-env.log').read_text().splitlines()
    bootstrap=int(stamp(env[-1].split()[1])-stamp(env[0].split()[1]))
    old_cache={}
    files=['logs/bootstrap-env.log','logs/score-01/stages.log','logs/pilot67-03/restore.log','summary/dispatch.csv',
           'summary/timing_stages.csv','summary/completeness.json','provenance/handoff.started','summary/progress-timing.txt']
    for f in sorted(logs.glob('smoke-extract-*.log')):
        body=f.read_text().splitlines()
        if body and body[0].startswith('START ') and body[-1].endswith('code=0'):
            host='qwen' if 'qwen' in f.name else 'ad'
            t=int(stamp(body[-1].split()[1])-stamp(body[0].split()[1]))
            if t>old_cache.get(host,0):
                old_cache[host]=t
            files.append(str(f.relative_to(run)))
    log=(data/'progress-timing.txt').read_text().splitlines()
    sequence=[]
    for t,key,arms in [('q-full','qwen',9),('a-full','ad',2),('x-full','qwen-ad',7)]:
        starts=begins(t)
        tm=[stamp(s.split()[1]) for s in log if f' main:{key}:base ' in s and starts<=stamp(s.split()[1])<=ends(t)]
        assert len(tm)==64 and tm==sorted(tm)
        spans=[b-a for a,b in zip(tm,tm[1:])]
        r=next(row for row in stages if row['name']=='main:'+key and row['status']=='passed' and
               json.loads(row['counts'])['questions']==189)
        seconds=int(successful[t]['seconds'])
        n=json.loads(r['counts'])['answers']
        assert n==arms*189
        sequence.append(dict(task=t,card=successful[t]['gpu'],arms=arms,questions=189,records=n,seconds=seconds,
                      records_per_second=round(n/seconds,3), to_first_view_s=round(tm[0]-starts,3),
                      next_63_mean_s=round(mean(spans),3),next_63_median_s=round(median(spans),3),
                      next_63_p90_s=round(sorted(spans)[56],3)))
    with (out/'timing_main.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=sequence[0].keys())
        w.writeheader()
        w.writerows(sequence)
    report=dict(phases=phases, wall_s=sum(serial), zero_one_two_task_gpu_s=serial,
                by_gpu_s=totals, gpu_hours=round(sum(totals.values())/3600,5),
                by_lane_remaining_s=track, incremental_pairs=32, incremental_valid_questions=189,
                s_per_incremental_pair=round(phases['remaining_main_s']/32,4),
                confirmed_after_last_s=int(max(holds.values())-last),
                confirmed_after_own_s={c:int(v-main_start-track[c]) for c,v in holds.items()},
                first_gpu_to_both_held_s=int(max(holds.values())-first),
                offline_cpu_s=times, offline_elapsed_s=int(post_end-min(steps.values())),
                first_gpu_to_cpu_done_s=int(post_end-first), handoff_to_first_gpu_s=int(first-handoff),
                bootstrap_s=bootstrap, preparation_success_s=prep, small_cached_extract_s=old_cache,
                evidence_sha256={name:hashlib.sha256((run/name).read_bytes()).hexdigest() for name in files})
    (out/'timing_profile.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print({k:v for k,v in report.items() if k!='evidence_sha256'})

if __name__=='__main__':
    profile(Path(os.environ['E002_RUN']),Path(__file__).resolve().parents[1]/'results')

