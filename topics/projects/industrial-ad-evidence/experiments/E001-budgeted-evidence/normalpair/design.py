"""Reference assignment and cue layout fixed independently of QA responses."""
from itertools import permutations
from common import sha
from multitask.vqa import REFERENCE
from multitask.release import SOURCES

CONTENTS=('match','wrong','copy')
CUES=('compare','show','othercmp','neutral')
labels={k:REFERENCE for k in CUES}
for k,s in labels.items():
    if k in ('show','neutral'):
        s=s.replace('which can be used as a template to compare','which will be shown as an example just before')
    if k in ('othercmp','neutral'):
        s=s.replace('of normal sample','of another sample')
    labels[k]=s
assert len(set(labels.values()))==4

def assign(rows):
    def priority(i):
        return sha(('MO01/42/'+rows[i]['id']).encode())
    result={}
    assert len(rows)==24
    for source in SOURCES:
        seq=sorted([i for i,r in enumerate(rows) if r['source']==source],key=priority)
        assert len(seq)==6
        p=next(p for p in permutations(seq) if all(rows[i]['category']!=rows[j]['category'] for i,j in zip(seq,p)))
        result.update(zip(seq,p))
    assert sorted(result.values())==list(range(len(rows)))
    for i,r in enumerate(rows):
        assert r['reference_id'].split('/')[1]==r['category']
        assert r['reference_sha256']!=rows[result[i]]['reference_sha256']!=r['sha256']
    return result
