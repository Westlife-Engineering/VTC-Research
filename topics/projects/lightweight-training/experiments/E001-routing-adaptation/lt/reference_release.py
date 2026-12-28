"""Release four verified single-camera reference manifests without changing the parent questions."""
import json

from .locks import ROOT, digest
from .score_io import load_manifest, FIELDS

BASE='c7877d54bc8a6f5006fd9b902405c5f0a886d38909e35813845164c3786af4ff'
SCREEN='01bb66577ecd413aea596cc8606cc98b732489c029ae6bf616455eb83d66c403'


def release():
    source=ROOT/'scores/reference-v1'
    target=ROOT/'manifests'
    assert digest(source/'generate.json')==BASE and digest(source/'screen.json')==SCREEN
    pending=json.loads((source/'generate.json').read_text())['panels']
    assert set(pending)=={f'dev{i}_ref{v}' for i in (1,2) for v in ('swap','2027')}
    for name,rec in pending.items():
        f=source/'draft'/(name+'.jsonl')
        assert digest(f)==rec['sha256'] and rec['unchanged_questions']==768
        a=load_manifest(target/(name[:4]+'.jsonl'),FIELDS,[],2)[0]
        b=load_manifest(f,FIELDS,[],2)[0]
        load_manifest(f,FIELDS,[],1)
        for old,new in zip(a,b,strict=True):
            assert old['questions']==new['questions']
            for k in ('role','visibility','support_role','category','camera','group_id','image_sha256','view_id'):
                assert old[k]==new[k]
            assert new['role']=='design' and new['support_role']=='bank'
            if name.endswith('refswap'):
                for k in ('support_view_ids','support_group_ids','supports','support_sha256s'):
                    assert list(reversed(old[k]))==new[k]
        g=target/f.name
        if not g.exists():
            with g.open('xb') as out:
                out.write(f.read_bytes())
        assert digest(g)==rec['sha256']
        print(g.name,rec['sha256'])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('verification required')
    release()
