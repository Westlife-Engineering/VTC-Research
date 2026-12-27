def test_coverage():
    import torch
    import numpy as np
    from PIL import Image
    from targetpoint.layout import partitions,pool,shrink,crops
    groups=list(partitions())
    assert len(groups)==15 and all(len(g)==4 for g in groups)
    assert sorted(j for g in groups for s in g for j in s)==list(range(196))
    z=torch.arange(196).reshape(-1,1).half()
    four,one,anchor=pool(z)
    assert list(four.shape)==[15,4,1] and list(one.shape)==[15,1,1] and list(anchor.shape)==[15,4]
    assert torch.allclose(shrink(torch.arange(16).reshape(1,16,1).half()).flatten(),torch.tensor([2.5,4.5,10.5,12.5]).half())
    a=np.arange(1700*1000).reshape(1000,1700).astype(np.int32)
    v=[np.asarray(x).ravel() for x in crops(Image.fromarray(a))]
    assert len(v)==15 and np.array_equal(np.sort(np.concatenate(v)),a.ravel())

def test_ranking():
    import numpy as np
    from targetpoint.local_measure import one,target,parse
    a=target(5,15)
    s=one(a,np.eye(3)[a],5,15)
    assert s['ordered']==s['generated']==s['all15']==s['top0']==s['top2']==1
    a[0]=3
    t=one(a,np.zeros((15,3)),5,15)
    assert t['generated']==t['nonunique']==1 and not t['ordered'] and not t['all15']
    assert t['ties0']==t['ties2']==14 and t['other']==1
    assert parse(dict(raw='1.',stop='eos'))==-1 and parse(dict(raw='1',stop='eos'))==1
