from collections import Counter
from common import save
from latecost.service import stages, ARMS, lock_plan
from reportbank.bank import replace
from transformers import DynamicCache
import torch


def test_stages():
    seq = list(stages())
    assert len(seq) == 30+144
    assert Counter(a for p, i, a in seq if p == "warm") == {a:10 for a in ARMS}
    for phase in ("f", "r"):
        assert len({(i,a) for p, i, a in seq if p == phase}) == 72
    assert [(i,a) for p,i,a in seq if p == "f"] == [(i,a) for p,i,a in reversed(seq) if p == "r"]


def test_splice():
    t = torch.tensor([[[[1], [2], [5], [6]]]])
    v = torch.tensor([[[[7], [8], [3], [4]]]])
    x = replace(DynamicCache.from_legacy_cache(((t,t),)), ((v,v),), 2, 0, 2, True)
    assert x[0][0].flatten().tolist() == [1,2,3,4,5,6]
    assert t.flatten().tolist() == [1,2,5,6]


if __name__ == "__main__":
    lock_plan()
    test_stages()
    test_splice()
    save("summary.json", dict(tests=2))
