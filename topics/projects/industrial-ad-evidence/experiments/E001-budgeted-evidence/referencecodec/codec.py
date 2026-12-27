"""PA. Reference image or reference directions with a per-image low-rank residual."""
import numpy as np

ARMS = ("full", "solo", "add", "wrong_add", "basis", "wrong_basis")
N = 196
R = 11
RESIDUAL = 8


def width(d):
    return (R - RESIDUAL) * (N + d) // N


def packet_size(d):
    return 2 * R * (N + d)


def factors(y, k, unit=False):
    assert y.dtype == np.float64 and y.shape[0] == N
    _, u = np.linalg.eigh(y @ y.T)
    u = u[:, -k:]
    v = u.T @ y
    if unit:
        n = np.linalg.norm(v, axis=1)
        assert np.all(n > 0)
        u = u * n
        v = v / n[:, None]
    return u.astype(np.float16), v.astype(np.float16)


def library(x):
    return factors(x.astype(np.float64), width(x.shape[1]), unit=True)


def shared(arm, own, wrong):
    if arm == "solo":
        return ()
    ref = wrong if arm.startswith("wrong_") else own
    return ref if arm.endswith("add") else (ref[1],)


def product(a, b):
    return a.astype(np.float64) @ b.astype(np.float64)


def pack(x, ref):
    d = x.shape[1]
    assert x.shape == (N, d) and x.dtype == np.float16 and np.isfinite(x).all()
    y = x.astype(np.float64)
    prefix = ()
    if len(ref) == 2:
        y -= product(*ref)
    elif len(ref) == 1:
        # Fit to the actual rounded dictionary shared by both endpoints.
        v = ref[0].astype(np.float64)
        c = np.linalg.solve(v @ v.T, v @ y.T).T.astype(np.float16)
        y -= product(c, v)
        prefix = (c,)
    else:
        assert not ref
    payload = prefix + factors(y, RESIDUAL if prefix else R)
    raw = b"".join(t.tobytes() for t in payload)
    assert len(raw) <= packet_size(d)
    return raw.ljust(packet_size(d), b"\0"), len(raw)


def unpack(raw, ref, d):
    assert len(raw) == packet_size(d)
    payload = np.frombuffer(raw, np.float16)
    assert np.isfinite(payload).all()
    if len(ref) == 1:
        start = N * width(d)
        base = product(payload[:start].reshape(N, -1), ref[0])
        payload = payload[start:]
        r = RESIDUAL
    else:
        base = product(*ref) if ref else 0.
        r = R
    assert not payload[(N + d) * r:].any()
    u, v = payload[:N*r].reshape(N, r), payload[N*r:(N+d)*r].reshape(r, d)
    x = (base + product(u, v)).astype(np.float16)
    assert x.shape == (N, d) and np.isfinite(x).all()
    return x


REST = ARMS + ("global_basis", "solo19")


def pooled(images):
    # Pooled covariance over every normal row, one normal per product.
    gram = None
    for x in images:
        y = x.astype(np.float64)
        if gram is None:
            gram = np.zeros((y.shape[1], y.shape[1]), dtype=y.dtype)
        gram += y.T @ y
    _, u = np.linalg.eigh(gram)
    return (u[:, -width(len(u)):].T.astype(np.float16),)


def solo19(x):
    d = x.shape[1]
    raw = b"".join(t.tobytes() for t in factors(x.astype(np.float64), 19))
    assert len(raw) == 2*(N+d)*19
    data = np.frombuffer(raw, np.float16)
    z = product(data[:N*19].reshape(N,19), data[N*19:].reshape(19,d)).astype(np.float16)
    return raw, z
