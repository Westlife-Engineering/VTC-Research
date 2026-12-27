import numpy as np
from queryfields.order import layout


def test_all_permutations():
    p = layout()
    assert len(p)==len(set(tuple(x) for x in p.values()))==6
    ids = np.arange(64)
    for a,ix in p.items():
        assert sorted(ix)==list(range(64))
        assert list(ids[ix][ix])==list(ids)
        assert int((ids==ix).sum())==(64 if a=="q64" else 0)
    assert list(ids[p["rows"]][p["cols"]])==list(range(63,-1,-1))


def test_motions():
    p = layout()
    for arm in ("cols","roll8","roll4"):
        for i,j in enumerate(p[arm]):
            assert i//16==j//16
            assert (i//8==j//8)==(arm=="roll4")
    assert all(np.abs(np.arange(64)-p[a]).mean()==8 for a in ("cols","roll8"))
    assert np.abs(np.arange(64)-p["roll4"]).mean()==4
    assert all(i%16==j%16 for i,j in enumerate(p["rows"]))
