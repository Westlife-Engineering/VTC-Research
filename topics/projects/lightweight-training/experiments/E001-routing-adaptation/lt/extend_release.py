"""Publish only verified A2 train permutations in the GPU41 manifest directory."""
from hashlib import sha256
import json
from .locks import ROOT, digest

SUMMARY='874d44941afbbe57c3756799dc7d2b893aca9705a33da009d105f756c2bb488b'
ORDERS='e3a0c836edbadee3e39b64a66f1a1f4e45bc40784563d581ebf76b6106a6b111'


def release():
    src=ROOT/'scores/training-extension-v1'
    dst=ROOT/'manifests'
    assert digest(src/'summary.json')==SUMMARY and digest(src/'orders.json')==ORDERS
    schedule=json.loads((src/'orders.json').read_text())
    approved=json.loads((src/'summary.json').read_text())['outputs']
    raw=(src/'draft/a2_3072.jsonl').read_bytes()
    assert sha256(raw).hexdigest()==schedule['input_sha256']==approved['a2_3072.jsonl']
    lines=raw.splitlines(keepends=True)
    assert len(lines)==3072 and b''.join(lines[:768])==(dst/'warm.jsonl').read_bytes()
    rows=list(map(json.loads,lines))
    assert all(r['role']==r['support_role']=='train' for r in rows)
    queries={r['group_id'] for r in rows}
    assert len(queries)==3072
    assert queries.isdisjoint(x for r in rows for x in r['support_group_ids'])
    for name in ('route','tune','pair_train','dev1','dev2','pair_dev'):
        assert queries.isdisjoint(json.loads(s)['group_id'] for s in (dst/f'{name}.jsonl').read_text().splitlines())
    for kind,values in schedule['orders'].items():
        idx=values['indices']
        assert sorted(idx)==list(range(3072))
        assert all(i//4==j//4 for i,j in enumerate(idx))
        for n in (768,1536,3072):
            contents=b''.join(lines[i] for i in idx[:n])
            sha=sha256(contents).hexdigest()
            assert sha==values['counts'][str(n)]['extra']['hash']
            if kind=='original':
                assert sha==approved[f'a2_{n}.jsonl']
                if n==768:
                    continue
            file=dst/f'a2_{kind}_{n}.jsonl'
            if not file.exists():
                with file.open('xb') as f:
                    f.write(contents)
            assert digest(file)==sha
            print(file.name,sha)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('required verification disabled')
    release()
