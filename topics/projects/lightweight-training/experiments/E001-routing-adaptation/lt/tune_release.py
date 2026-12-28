"""Copy the reviewed 384/1536 training manifests to the run root without replacing prior files."""
from hashlib import sha256
import json

from .locks import ROOT, digest
from .tune_extension import inputs, orders

REPORTS={
    'generate':'b5873cbc2996d836d838b4420d075855c76b59405a71cbcf884cbd8c2cd4bed3',
    'screen':'f4da9e5c2daede1cf496a6657bd72dd225c24f33512fc518c2c97f48a63a4b69',
    'review':'8b41a7c4cc34961dd7ac07764849d71a16cef0b5ae081092401272bbd23f47eb',
    'diagnose':'8f4819373952f2bf90d435e0ce1ef08b91f66205640b86cd4e0b45bfb9f44102',
}


def release():
    source=ROOT/'scores/tune-extension-20261227T234101Z'
    dest=ROOT/'manifests'
    panels=inputs(dest)
    raw={}
    for key,h in REPORTS.items():
        path=source/(key+'.json')
        assert digest(path)==h
        raw[key]=json.loads(path.read_bytes())
    out=raw['generate']['outputs']
    assert raw['generate']['indices']==orders()
    for key in ('screen','review','diagnose'):
        assert raw[key]['input_sha256']==out['tune_plus_1536.jsonl']
    assert raw['review']['screen_sha256']==REPORTS['screen']
    assert len(raw['review']['verified'])==len(raw['screen']['rmse_le_3'])==9
    assert all(x['cv_rmse']>1.5 for x in raw['review']['verified'])
    data=(source/'draft/tune_plus_1536.jsonl').read_bytes().splitlines(keepends=True)
    assert len(data)==1536 and b''.join(data[:384])==(dest/'tune.jsonl').read_bytes()
    rows=[json.loads(x) for x in data]
    group={x['group_id'] for x in rows}
    assert len(group)==1536 and all(x['role']==x['support_role']=='train' for x in rows)
    assert group.isdisjoint(y for x in rows for y in x['support_group_ids'])
    for name,others in panels.items():
        if name!='tune':
            assert group.isdisjoint(x['group_id'] for x in others),name
    for name in ('dev3a','pair_dev','cal'):
        assert group.isdisjoint(json.loads(x)['group_id'] for x in (dest/f'{name}.jsonl').read_bytes().splitlines())
    checked={}
    for name,order in orders().items():
        assert sorted(order)==list(range(len(order)))
        body=b''.join(data[i] for i in order)
        target=name+'.jsonl'
        assert sha256(body).hexdigest()==out[target]==digest(source/'draft'/target)
        checked[dest/target]=body
    for path,body in checked.items():
        if not path.exists():
            with path.open('xb') as f:
                f.write(body)
        assert digest(path)==out[path.name]
        print(path.name,out[path.name])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('required checks disabled')
    release()
