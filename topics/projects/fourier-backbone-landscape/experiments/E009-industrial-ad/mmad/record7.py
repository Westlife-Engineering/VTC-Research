"""Register the single extended evaluation with prior inference and diagnostic parents."""
from collections import Counter
import json
import csv
from datetime import datetime
from pathlib import Path
import shutil
import subprocess

from closeout import CFG, CFG_DATA, URI, ROOT, OUT, WORKTREE, read, resource_rows, inventory, sha, lock, dump


def record():
    cfg=CFG_DATA
    assert 'combined_counts' in cfg and sha(CFG)==sha(ROOT/CFG)
    assert lock(cfg)==read('validated.json')['locks']==read('accepted.json')['locks']
    assert read('validated.json')['total']==253 and read('accepted.json')['total']==239877
    assert read('parity.json')['exact'] and read('combined/accepted.json')['requests']==436370
    assert read('combined/coverage.json')['previous_scores_checked']==330
    assert read('mask-audit.json')['valid']==5062
    audit=read('combined/independent-audit.json')
    parity=read('comparison.json')
    assert parity['official_requests']==audit['regenerated_responses']==436370
    assert parity['label_disagreements']==0 and parity['max_absolute_difference_pp']<1e-10
    assert audit['max_abs_error_pp']<1e-10
    use=resource_rows()
    import memory
    memory.main()
    refs=Counter(r['reference_id'] for r in map(json.loads,(ROOT/'manifest.jsonl').read_text().splitlines()))
    assert len(refs)==3554
    with (OUT/'task_results.csv').open() as f:
        metrics=[dict(task=r['task'],arm=r['arm'],split='MMAD seven tasks',name='source_macro_accuracy',
                 unit='percent',value=float(r['estimate']),source='results/mmad7/task_results.csv')
                 for r in csv.DictReader(f) if r['parser']=='fixed' and r['source']=='ALL']
    assert len(metrics)==88
    snapshot=ROOT/'final-source'
    snapshot.mkdir(exist_ok=True)
    with (ROOT/'final-source.sha256').open('w') as hashes:
        for p in sorted(Path('.').iterdir()):
            if p.suffix in ('.py','.sh','.json'):
                shutil.copyfile(p,snapshot/p)
                print(sha(snapshot/p),p.name,sep='  ',file=hashes)
    (ROOT/'final.diff').write_bytes(subprocess.check_output(['git','diff','HEAD','--','.']))
    keys={'formal-source.sha256','final-source.sha256','extended.json','accepted.json','combined/accepted.json',
          'manifest.jsonl','combined/independent-audit.json','comparison.json','validated.json','masks.jsonl',
          'combined/features.csv','parity.json','data-lock.json','mask-audit.json'}
    raw=inventory()
    for e in raw:
        assert sha(ROOT/e['path'])==e['sha256']
    evidence=[dict(uri=URI+'/'+e['path'],retention='key',state='available',
                   sha256=e['sha256'],size_bytes=e['size_bytes']) for e in raw if e['path'] in keys]
    assert len(evidence)==len(keys)
    nbytes=sum(r['size_bytes'] for r in raw)
    assert nbytes<cfg['disk_gib']*2**30
    start=datetime.fromisoformat(cfg['start_utc'].replace('Z','+00:00')).timestamp()
    assert read('accepted.json')['finished']-start < cfg['hard_seconds']
    parents=[cfg['parent'],json.loads(Path('official.json').read_text())['run_id'],
             json.loads(Path('../resolved.json').read_text())['run_id']]
    info=dict(experiment_id='E009',run_id=ROOT.name,kind='evaluation',status='passed',parent_run_ids=parents,
              artifact_uri=URI,git_commit=cfg['base'],config_hash=sha(CFG),working_tree_hash=sha(ROOT/'final-source.sha256'),
              snapshot_uri=URI+'/final-source',model_revision=cfg['revisions'],dataset_revision=cfg['dataset_revision'],
              evaluator_revision=dict(MMAD=cfg['evaluator'],e001=cfg['e001'],stats_sha256=sha('stats.py')),
              command=['python extend.py '+str(ROOT),'bash evaluate.sh check',
                       'E009_MMAD_CFG=extended.json python run.py smoke --devices 0 1 --fourier 1 --suffix smoke-all',
                       'E009_MMAD_CFG=extended.json python run.py smoke --devices 0 --fourier 1 --suffix smoke-dct',
                       'python diagnostic.py '+str(ROOT),
                       'E009_MMAD_CFG=extended.json python verify.py --smoke smoke-dct smoke-all',
                       'bash launch7.sh --devices 0 1 2 3 4 5 6 7 --fourier 2','python masks.py','bash score7.sh','python contrasts7.py','python tables7.py'],
              attempts=[dict(stage=s,status=state,log=log) for s,state,log in [
                  ('smoke','passed','smoke.log'),('DCT import name collision','failed','smoke-dct.log'),
                  ('DCT smoke reference call count','failed','smoke-dct-2.log'),
                  ('DCT on/off parity','passed','parity.json'),('full inference','passed','evaluate.log'),
                  ('LOCO full-field mask guard','failed','mask.log'),
                  ('separate full-field masks','passed','mask-2.log'),('official scoring','passed','official.log')]],
              hardware='gpu41, RTX 3090 24 GiB, BF16 SDPA B1 TF32 off',
              environment=dict(inference='pip-freeze.txt',analysis='analysis-freeze.txt + official.json',
                               s2prune='de3e6d497bc03e286c29fd79a3e443d76864a140 + parent S2Prune.diff'),
              split='MMAD all seven tasks',samples='combined/manifest.jsonl',gpu_hours=use['host_worker_gpu_h'],
              resources=use,evidence=evidence,inventory_sha256=sha(OUT/'evidence.csv'),evidence_bytes=nbytes,
              acceptance=dict(images=8366,references=len(refs),reused_references=sum(n>1 for n in refs.values()),
                              max_reuse=max(refs.values()),questions_per_arm=39670,tasks=cfg['combined_counts'],
                              smoke_requests=253,arms=11,paired_order=True,requests=436370,reused=196493,
                              new=239877,valid_bootstrap_draws=2000,official=parity,**audit),
              source_records=[p.relative_to(WORKTREE).as_posix() for p in sorted(OUT.glob('*.csv'))],
              metrics=metrics)
    print(use,len(raw),nbytes)
    dump(ROOT/'registration.json',info)


if __name__=='__main__':
    record()
