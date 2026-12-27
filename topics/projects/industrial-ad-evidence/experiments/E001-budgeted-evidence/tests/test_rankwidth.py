"""OW00. CPU smoke check and payload audit."""
import numpy as np
from common import save
from rankwidth.codec import ARMS, GRID, encode, decode, distortion, fixed_basis


def test_basis():
    c = fixed_basis()
    np.testing.assert_allclose(c.T @ c, np.eye(49), atol=1e-12)
    np.testing.assert_allclose(c[:, 0], 1 / 14)
    assert GRID[:, 0].tolist() == [28 * i + 2 * j for i in range(7) for j in range(7)]
    x = np.broadcast_to(np.arange(196, dtype=np.float16)[:, None], (196, 256))
    code, _ = encode(x)
    mean = x.reshape(14, 14, 256).reshape(7, 2, 7, 2, 256).mean((1, 3))
    repeat = mean.repeat(2, 0).repeat(2, 1).reshape(x.shape)
    np.testing.assert_array_equal(decode("repeat", code["repeat"]), repeat)
    constant = np.ones_like(x)
    code, _ = encode(constant)
    for arm in ARMS:
        assert distortion(constant, decode(arm, code[arm])) < 1e-6


def check(d, r):
    rng = np.random.default_rng(20261227)
    x = rng.normal(size=(196, d)).astype(np.float16)
    code, tail = encode(x)
    assert code["rank"][0].shape == (196, r) and code["rank"][1].shape == (r, d)
    assert (196 + d) * r <= 49 * d < (196 + d) * (r + 1)
    s = np.linalg.svd(x.astype(np.float64), compute_uv=False)
    np.testing.assert_allclose(tail, (s[r:] ** 2).sum() / (s ** 2).sum(), atol=1e-11)
    err = {}
    for arm in ARMS:
        z = decode(arm, code[arm])
        assert z.dtype == np.float16 and z.shape == (49 if arm == "mean" else 196, d)
        assert sum(y.nbytes for y in code[arm]) <= 2 * d * (196 if arm == "full" else 49)
        err[arm] = distortion(x, z)
    assert err["mean"] == err["repeat"] and err["full"] == 0
    assert tail - 1e-10 < err["rank"] < tail + 1e-5
    return dict(width=d, rank=r, tail=tail, errors=err)


def test_payload():
    check(2048, 44)
    check(3584, 46)


if __name__ == "__main__":
    test_basis()
    save("summary.json", dict(synthetic=[check(2048, 44), check(3584, 46)]))
