"""Answer-blind scores. The inputs are candidate logits, never gold indices."""
import numpy as np


def center(x):
    z = np.asarray(x, dtype=float)
    assert z.shape[-1] >= 2 and np.isfinite(z).all()
    return z - z.mean(axis=-1, keepdims=True)


def rms(x):
    return np.sqrt(np.mean(np.square(x), axis=-1))


def components(q, r, a, b):
    """q = query, r = reference, a = query local only, b = query surround only."""
    add, drop = a-r, q-b
    local = (add+drop)/2
    outer = (q-r)-local
    return add-drop, local, outer


def features(q, r, a, b, short, edges):
    e, local, outer = components(q, r, a, b)
    m = np.sort(q)
    return dict(even=rms(e), local=rms(local), outer=rms(outer), total=rms(q-r),
                uncertain=m[-2]-m[-1], direct=rms(short-q), edges=edges,
                fraction=rms(e)/(rms(e)+rms(local)+rms(outer)+1e-12))


def seam(x):
    return sum(np.count_nonzero(np.diff(x, axis=k), axis=(-2,-1)) for k in (-2,-1))


def weights(x, strata):
    """Exactly half of each stratum, splitting boundary ties in expectation."""
    w = np.zeros(len(x))
    x = np.asarray(x)
    assert np.isfinite(x).all() and len(strata)==len(x)
    for s in sorted(set(strata)):
        ix = np.array([j for j, t in enumerate(strata) if t==s])
        z = x[ix]
        m = np.median(z)
        w[ix[z>m]] = 1
        eq = z==m
        if eq.any():
            w[ix[eq]] = (len(z)/2 - (z>m).sum())/eq.sum()
        assert abs(w[ix].sum()-len(z)/2)<1e-10
    return w
