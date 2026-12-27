"""PW00. Make both answer omissions on the frozen, disjoint MU panel."""
from collections import Counter
import json
from common import OUT, parent_file, read_jsonl, save, sha
from identical.freeze import restore
from scorecard import parents

LETTERS = 'ABCDE'
NONE = 'None of the above'
NOTE = '"None of the above" means none of the other options fits, regardless of their order.\n'
PANEL = '20261227T071814Z-gpu39-4b90ab16b7e444268ca2760783f60d2d'


def render(options):
    return ''.join(f'{a}. {s}\n' for a,s in zip(LETTERS,options))


def make(d):
    base, swap = d['views']
    opts,targets = base['options'],base['targets']
    n = len(opts)
    assert 3 <= n <= 5 and len(set(opts)) == n and NONE not in opts
    assert len(set(targets)) == 2 and swap['targets'] == targets[::-1]
    foil = min(set(LETTERS[:n])-set(targets),key=lambda a: sha(('PW00/'+d['uid']+a).encode()))
    truth = [opts[LETTERS.index(a)] for a in targets]
    stem = base['prompt'].removesuffix(render(opts))
    rows = []
    for edit in ('intact','foil','x','y'):
        for order,v in enumerate(d['views']):
            seq,ans = list(v['options']),v['targets']
            assert stem+render(seq) == v['prompt']
            assert [seq[LETTERS.index(a)] for a in ans] == truth
            exc = {'intact':None,'foil':foil,'x':ans[0],'y':ans[1]}[edit]
            if exc:
                seq[LETTERS.index(exc)] = NONE
            assert [seq[LETTERS.index(a)] for a in ans] == [s if s in seq else NONE for s in truth]
            rows.append(dict(edit=edit,order=order,exc=exc,targets=ans,n=n,
                             prompt=(NOTE if exc else '')+stem+render(seq)))
    assert len({r['prompt'] for r in rows}) == 8
    return dict(uid=d['uid'],task=d['task'],digests=d['digests'],views=rows)


def jobs(run=None):
    frozen = [(make(d),rs) for d,rs in restore(PANEL)]
    assert len({p['uid'] for p,_ in frozen}) == len(frozen) == 129
    if run:
        assert [p for p,_ in frozen] == read_jsonl(parent_file(run,'edited.jsonl'))
    return frozen


if __name__ == '__main__':
    assert parents()[0] == PANEL
    panel = jobs()
    with (OUT/'edited.jsonl').open('x') as f:
        for p,_ in panel:
            print(json.dumps(p,ensure_ascii=False,separators=(',',':')),file=f)
    save('summary.json',dict(inputs=parents(),pairs=len(panel),tasks=Counter(p['task'] for p,_ in panel),
                             sizes=Counter(p['views'][0]['n'] for p,_ in panel),
                             exceptions=Counter(v['exc'] for p,_ in panel for v in p['views'][4:])))
