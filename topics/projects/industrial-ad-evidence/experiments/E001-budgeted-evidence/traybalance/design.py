"""RD. Diagnostic pair selection is supervised, compression and question order are fixed."""
import torch
from common import save
from scorecard import parents, read

ARMS = ('full', 'local', 'cross', 'blend', 'shared')
KINDS = ('target', 'within', 'matched')
TASKS = ('move', 'give', 'take')
WORDS = ('A','B')


def prompt(task, swap):
    question, choices = {
        'move': ('Is it necessary to move one yellow pushpin from one compartment to the other?',
                 ['Yes', 'No']),
        'give': ('If one yellow pushpin must be moved, which compartment should it come from?',
                 ['First', 'Second']),
        'take': ('If one yellow pushpin must be moved, which compartment should receive it?',
                 ['First', 'Second']),
    }[task]
    a,b = choices[::-1] if swap else choices
    return ('These images show two compartments in order. Each compartment must contain exactly '
            f'one yellow pushpin. {question}\nA. {a}\nB. {b}\nAnswer with A or B only.')


def transform(x, arm):
    """2 x 16 x D. All short arms give identical coordinates to the LLM."""
    assert x.ndim == 3 and x.shape[:2] == (2,16)
    if arm == 'full':
        return x
    assert arm in ARMS
    z = x.float().reshape(2,8,2,-1)
    local = z.mean(2)
    cross = z.mean(0).transpose(0,1)
    if arm == 'shared':
        y = local.mean(0,keepdim=True).expand_as(local)
    elif arm == 'blend':
        y = (local + cross) / 2
    else:
        y = local if arm == 'local' else cross
    return y.contiguous().to(x.dtype)


def triplet(ab, normal):
    assert sorted(ab['gold']) == [0] + [1]*13 + [2] and normal['gold'] == [1]*15
    target = [i for i,x in enumerate(ab['gold']) if x != 1]
    for k in range(1,15):
        shifted = [(i+k)%15 for i in target]
        if not set(shifted).intersection(target):
            break
    return [(ab,target), (ab,sorted(shifted)), (normal,target)]


def select(panel):
    abnormal, healthy = ([r for r in panel if r['role']==k] for k in ('pair','normal'))
    assert (len(abnormal),len(healthy)) == (11,12)
    rows = []
    for i,(ab,normal) in enumerate(zip(abnormal,healthy[:11],strict=True)):
        for key,(r,ix) in zip(KINDS,triplet(ab,normal),strict=True):
            counts = [r['gold'][j] for j in ix]
            assert sum(counts)==2 and (counts!=[1,1])==(key=='target')
            safety = {k:{'content':r[k]['content']} for k in ('4','16')}
            rows.append(dict(group=i,kind=key,cells=ix,query=r['query'],counts=counts,**safety))
    for key in ('ticket','sha256'):
        assert len({r['query'][key] for r in rows})==22
    assert len({(r['query']['ticket'],j) for r in rows for j in r['cells']})==66
    return rows


def queries(rows):
    return [{k:v for k,v in r.items() if k not in ('counts','group','kind')} for r in rows]


if __name__ == '__main__':
    panel, = parents()
    rows = select(read(panel,'panel.json')['rows'])
    save('queries.json',queries(rows))
    save('labels.json',rows)
    save('summary.json',dict(inputs=[panel],n=len(rows),groups=11,
        empty_first=sum(r['counts']==[0,2] for r in rows),arms=ARMS,
        prompts={t:[prompt(t,b) for b in (0,1)] for t in TASKS}))
