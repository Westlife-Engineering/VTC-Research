"""Register the independent official MMAD re-score as a child of the original inference."""
from pathlib import Path
import csv
import json

from run import CFG, dump, sha

cfg=json.loads(CFG.read_bytes())
info=json.loads(Path('official.json').read_bytes())
src=Path(cfg['root'])
folder=src.parent/info['run_id']
summary=json.loads((folder/'comparison.json').read_bytes())
assert summary['label_disagreements']==0 and summary['official_requests']==196493
assert summary['compared_scores']==220 and summary['max_absolute_difference_pp']<1e-10
assert sha(folder/'official.py')==sha('official.py')
uri='gpu41:'+str(folder)
evidence=[]
for p in [folder/'rescore.log',folder/'comparison.json',folder/'source.sha256',
          *sorted((folder/'upstream-output').glob('*'))]:
    evidence.append(dict(uri=uri+'/'+p.relative_to(folder).as_posix(),retention='key',
                         state='available',size_bytes=p.stat().st_size,sha256=sha(p)))
assert len(evidence)==25
base='topics/projects/fourier-backbone-landscape/experiments/E009-industrial-ad/results/mmad/'
record=dict(run_id=folder.name,parent_run_ids=[src.name],experiment_id='E009',
            kind='score-only',status='passed',git_commit=cfg['base'],config_hash=sha('official.json'),
            command=['MPLBACKEND=Agg python official.py'],artifact_uri=uri,
            working_tree_hash=sha(folder/'source.sha256'),snapshot_uri=uri,
            hardware='gpu41 CPU',gpu_hours=0,model_revision=cfg['revisions'],
            dataset_revision=cfg['dataset_revision'],evaluator_revision=info['revision'],
            environment='Parent analysis-freeze.txt + seaborn 0.13.2 and tqdm 4.70.1',
            split='MMAD three tasks',acceptance=summary,evidence=evidence,
            source_records=[base+name for name in ['official_scores.csv','official_checks.csv']])
dump(folder/'registration.json',record)
