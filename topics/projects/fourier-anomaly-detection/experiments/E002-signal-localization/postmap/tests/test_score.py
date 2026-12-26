"""Cross-check the memory-bounded AP accumulation against the parent evaluator."""
import numpy as np
import pytest
from fad.pixel import pixel_ap
from postmap.runner import exact_ap,raw_hash


@pytest.mark.parametrize('levels',[1,2,5,100,100_000])
def test_grouped_precision_vs_e001(levels,tmp_path):
    rng = np.random.default_rng(42)
    entries = []
    for i in range(5):
        grid = (rng.integers(levels,size=(17,23))/levels).astype(np.float32)
        mask = rng.random(grid.shape) < i/20
        row = dict(dataset='a2',category='fixture',id=str(i),group=str(i//2),height=17,width=23,
                   label=int(mask.any()),mask_pixels=int(mask.sum()))
        entries.append((row,grid,mask))
    scores = np.stack([g for _,g,_ in entries]).ravel()
    pos = np.flatnonzero(np.stack([m for _,_,m in entries])).astype(np.int32)
    ref = pixel_ap(entries,tmp_path,chunk_pixels=257)
    assert ref.positives==len(pos) and ref.pixels==len(scores)
    actual = exact_ap(scores,pos)
    assert actual==pytest.approx(ref.ap,abs=1e-14,rel=0)
    if levels==1:
        assert actual==len(pos)/len(scores)


@pytest.mark.parametrize('indices',[[],[2,2],[3,1],[-1,1],[1,10]])
def test_bad_positive_indices(indices):
    with pytest.raises(AssertionError):
        exact_ap(np.arange(10,dtype=np.float32),np.array(indices,np.int32))


def test_finite_and_byte_order():
    x = np.arange(16,dtype=np.float32).reshape(4,4)
    assert raw_hash(x.T)==raw_hash(np.ascontiguousarray(x.T))
    assert raw_hash(x.T)!=raw_hash(x)
    x[2,1] = np.nan
    with pytest.raises(AssertionError):
        exact_ap(x.ravel(),np.array([1,2,6],np.int32))


@pytest.mark.parametrize('role',[False,True])
def test_disjoint_runs(role,tmp_path):
    from postmap.prepare import purpose
    (tmp_path/'meta').mkdir()
    purpose(tmp_path,role,create=True)
    purpose(tmp_path,role)
    with pytest.raises(ValueError):
        purpose(tmp_path,not role,create=True)
    (tmp_path/'meta'/('dev-pixels.json' if role else 'confirm-pixels.json')).touch()
    with pytest.raises(ValueError):
        purpose(tmp_path,role)
