import hashlib,json
from pathlib import Path
root=Path('/root/autodl-tmp/vtc-lmms-clean')
manifest=json.loads((Path(__file__).resolve().parent/'assets.json').read_text())
rows=[]
for task,repo,n in [('DocVQA','lmms-lab/DocVQA',6),('OCRBench','echo840/OCRBench',1)]:
    files={p.resolve() for p in (root/'datasets'/repo).glob('*.parquet')}
    certified={root/m['path']:m for m in manifest if m['path'].startswith('data/'+task+'/') and m['path'].endswith('.parquet')}
    assert files==set(certified) and len(files)==n
    for f in sorted(files):
        with f.open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        assert digest==certified[f]['sha256'] and f.stat().st_size==certified[f]['size']
        rows.append(dict(path=str(f.relative_to(root)),sha256=digest,bytes=f.stat().st_size))
print(json.dumps(rows,indent=2))
