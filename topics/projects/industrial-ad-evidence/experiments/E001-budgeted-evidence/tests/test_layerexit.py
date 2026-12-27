from collections import Counter
import torch

from layerexit.service import ARMS, stages, remove, crop_bias, block_visual


def test_order():
    jobs = list(stages())
    assert Counter(a for p, i, a in jobs if p=="warm") == dict.fromkeys(ARMS, 10)
    assert len(jobs) == 424
    for j in ("1", "2"):
        f, r = [[(i, a) for p, i, a in jobs if p == s+j] for s in ("f", "r")]
        assert f == r[::-1]
        assert len(set(f)) == len(f) == 96
        for pos in range(4):
            assert Counter(a for i, a in f[pos::4]) == dict.fromkeys(ARMS, 6)


def test_bias():
    pad = torch.tensor([[1]*10, [1]*8+[0, 0]])
    for step in range(3):
        n = pad.size(1)
        q = n if not step else 1
        all_keys = block_visual(pad, torch.half, 0, 0, q)
        short = crop_bias(all_keys, 2, 4, not step)
        expected = block_visual(remove(pad, 1, 2, 4), torch.half, 0, 0, n-4 if not step else 1)
        assert torch.equal(short, expected)
        oracle = block_visual(pad, torch.half, 2, 4, q)
        assert (oracle[..., 2:6] < -1e4).all()
        assert torch.equal(short, crop_bias(oracle, 2, 4, not step))
        pad = torch.cat((pad, pad.new_ones(2, 1)), dim=-1)


def test_coordinates():
    x = torch.arange(72).view(3, 2, 12)
    assert torch.equal(remove(x, 2, 3, 6), x[:, :, [0, 1, 2, 9, 10, 11]])
    assert crop_bias(None, 3, 6, True) is None
