"""On gpu39 only, hash the private artifacts named by the five local E002 records."""
from hashlib import sha256
import json
from pathlib import Path
from socket import gethostname

from recheck import BASELINE, RESULTS, read

EXEC = Path.home()/'vtc-runs/fourier-anomaly-detection/E002-signal-localization'
STUDIES = ('redistribution','harmonics','aggregation','ties','illumination')


def confirm(path,expected,length=None):
    if length is not None:
        assert path.stat().st_size==length,path
    h = sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda:file.read(4*1024*1024),b''):
            h.update(chunk)
    assert h.hexdigest()==expected,path


def archive(study,parents):
    output = RESULTS/study/'evidence.json'
    info = read(output)
    name = info['run']
    assert info['study']==study and info['development_only'] and info['status']=='passed'
    assert '-gpu39-' in name and Path(name).name==name
    reg = read(RESULTS/'runs'/(name+'.json'))
    assert reg['config_hash']==info['protocol'] and reg['git_commit']==BASELINE
    confirm(output,reg['acceptance']['evidence_sha256'])
    root = EXEC/name
    assert str(root)==reg['artifact_uri'] and root.resolve()==root and not (root/'stages/P3').exists()
    allowed = {root,*(parents[p] for p in reg['parent_run_ids'] if p in parents)}
    item, = [v for v in reg['evidence'] if v['state']=='persisted']
    manifest = Path(item['uri'])
    assert manifest.resolve().is_relative_to(root/'archive') and manifest.name=='files.json'
    assert read(manifest.with_name('run.json'))==reg
    confirm(manifest,item['sha256'],item['size_bytes'])
    index = read(manifest)
    assert len(index)==item['entries'] and sum(v[1] for v in index.values())==item['indexed_bytes']
    for key,(digest,n) in index.items():
        path = (root/key).resolve(strict=True)
        assert any(path.is_relative_to(p) for p in allowed) and path.name!='anonymous.key'
        confirm(path,digest,n)
    snap = Path(reg['snapshot_uri'])/'fingerprints.json'
    assert snap.relative_to(root).as_posix() in index
    encoded = json.dumps(read(snap),sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    assert sha256(encoded).hexdigest()==reg['working_tree_hash']
    for key,n in reg['command']['attempts'].items():
        assert int((root/'logs'/(key+'.exit')).read_text())==n
    for obj in reg['evidence']:
        if obj['state']=='cleaned':
            path = Path(obj['uri'])
            assert path==Path('/dev/shm')/('fad-e002-'+name) and (not path.exists() or not any(path.iterdir()))
    parents[name] = root
    print(study,name,len(index),'files',item['indexed_bytes'],'bytes',flush=True)


if __name__=='__main__':
    if not __debug__ or gethostname().split('.')[0]!='gpu39':
        raise RuntimeError('Use gpu39 with assertions enabled and all local archives mounted')
    parents = {}
    for study in STUDIES:
        archive(study,parents)
