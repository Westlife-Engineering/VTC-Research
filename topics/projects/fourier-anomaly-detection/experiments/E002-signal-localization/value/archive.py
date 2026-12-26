"""Register a local descriptive CPU Run. No model forward pass or final validation readout."""
from __future__ import annotations

from signalops.provenance import HERE, ROOT, checked, read, sha, digest
from transfer.archive import REPO,snapshot,finalize
from . import recheck,release


def main():
    # Replay the source join against the archived bytes even if a caller
    # omitted the standalone --check. A failed replay must block registration.
    release.run(True)
    folder=HERE/'results/value'
    meta,t=recheck.validate(folder)
    assert meta['run']==ROOT.name and meta['protocol']==digest(release.identity())
    seal=read(ROOT/'meta/released.json')
    checked(folder/'evidence.json',seal['evidence'])
    start=read(ROOT/'meta'/('start-'+seal['attempt']+'.json'))
    assert start['protocol']==seal['protocol']==meta['protocol']
    assert meta['env']==sha(ROOT/'meta/pip.freeze')
    selected=[]
    for r in t['headroom']:
        if int(r['method_count']) in (5,16):
            for metric in ('fixed','by_product','by_image','union','no_hit_fraction','missed_fraction'):
                selected.append(dict(name=metric,task='value',split='Real-A0-dev',arm='M/'+r['pool'],
                       unit='fraction',value=float(r[metric]),
                       source=str((folder/'headroom.csv').relative_to(REPO))))
    files=[HERE/'value/review.html',HERE/'transfer/archive.py',HERE/'signalops/provenance.py',HERE/'redistribution/space.py',
           HERE/'redistribution/run.sh',HERE/'redistribution/record.sh']
    snap=snapshot(['value'],files)
    report=dict(**snap,study='value',kind='score-only',parent_run_ids=meta['parents'],config_hash=meta['protocol'],
                launch_snapshot=start['snapshot_uri'],hardware=dict(host='gpu39',cpu='Intel Xeon Gold 6136',
                    gpu_visible=False),gpu_hours=0,model_revision='E001 prior tables only; no new inference',
                dataset_revision=dict(transfer=meta['parents'][-1],scope=meta['restriction'],
                    development='A0 M, 12 Real-IAD C1 products, 1,536 queries, 384 calibration normals',
                    source_evidence=sha(HERE/'results/transfer/evidence.json')),
                environment=dict(python='3.10.18',freeze=meta['env'],threads=1),
                evaluator_revision=meta['versions'],acceptance=dict(outcome='passed',new_mechanism=False,
                    additional_confirmation=False,rows=meta['rows'],evidence_sha256=seal['evidence']),
                metrics=selected)
    finalize(report,[folder/f for f in ['evidence.json','headroom.csv','fusion.csv','model.csv',
                 'concordance.csv','structure.csv','exclusive.csv','geometry.csv']]+[HERE/'value/README.md'])


if __name__=='__main__':
    main()
