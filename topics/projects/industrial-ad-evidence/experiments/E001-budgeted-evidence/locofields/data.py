"""Lock NO00 LOCO queries by opaque ticket; annotations stay on the evaluation side."""
from functools import lru_cache
from common import parent_file,read_jsonl,sha
from multitask.panel import rgb
from multitask.release import manifest,MMAD_SHA
from scorecard import read

SOURCE='MVTec-LOCO'
VERSION='NO00.v1'
SAFE=('ticket','category','sha256')

def ticket(row):
    return sha((VERSION+'/'+row['sha256']).encode())

@lru_cache(maxsize=1)
def index():
    rows=[r for r in manifest() if r['source']==SOURCE]
    assert len({r['id'] for r in rows})==len({r['sha256'] for r in rows})==len(rows)==1566
    assert all(r['id'].startswith(SOURCE+'/'+r['category']+'/test/') for r in rows)
    return {ticket(r):r for r in rows}

def get(run,name):
    h=read(run)
    assert h['version']==VERSION and h['manifest']==MMAD_SHA
    p=parent_file(run,name+'.jsonl')
    assert sha(p.read_bytes())==h[name]
    rows=read_jsonl(p)
    refs=index()
    assert len(rows)==len(refs) and [r['ticket'] for r in rows]==sorted(refs)
    for r in rows:
        q=refs[r['ticket']]
        assert r['category']==q['category'] and r['sha256']==q['sha256']
        if name=='fields':
            assert r['id']==q['id'] and r['status']==q['status'] and r['kind']==r['id'].split('/')[3]
        else:assert set(r)==set(SAFE)
    return rows

def queries(run):
    return get(run,'queries')

def fields(run):
    return get(run,'fields')

def load_rgb(row):
    source=index()[row['ticket']]
    assert source['sha256']==row['sha256'] and source['category']==row['category']
    return rgb(source)
