"""D143. Necessary and sufficient order constraints for a 2..5 by 3 observation grid."""
from fractions import Fraction
from functools import lru_cache
from itertools import permutations

import numpy as np


EPS = (Fraction(1, 65536), Fraction(1, 16), Fraction(1, 8))


def order(grid, epsilon):
    """Exact disjointness of intervals for the recorded binary64 values."""
    x = np.asarray(grid)
    if (x.ndim != 3 or not (2 <= x.shape[1] <= 5 and x.shape[2] == 3)
            or not len(x) or x.dtype != np.float64 or not np.isfinite(x).all()
            or not isinstance(epsilon, Fraction) or epsilon < 0):
        raise ValueError("expected finite binary64 tables and a nonnegative rational radius")
    n = x.shape[1]
    out = np.zeros((len(x), n*3, n*3), dtype=bool)
    for k,q in enumerate(x):
        pieces = [float(v).as_integer_ratio() for v in q.flat]
        den = max(b for _,b in pieces)
        # Every denominator is a power of two. Python integers avoid overflow.
        integers = [a*(den//b)*epsilon.denominator for a,b in pieces]
        gap = 2*den*epsilon.numerator
        out[k] = [[a-b > gap for b in integers] for a in integers]
    return out.reshape(len(x), n, 3, n, 3)


@lru_cache(maxsize=4)
def levels(n):
    if not 2 <= n <= 5:
        raise ValueError("row count")
    cuts = sorted({Fraction(i,j) for j in range(1,n+1) for i in range(j+1)})
    choices = []
    for a,b in zip(cuts,cuts[1:]):
        # An interior point with denominator at most 2*n.
        t = Fraction(a.numerator+b.numerator, a.denominator+b.denominator)
        assert a < t < b and t.denominator <= 2*n
        choices.extend(permutations((0, n*t.numerator, n*t.denominator)))
    result = np.asarray(choices, dtype=np.int64)
    result.flags.writeable = False
    return result


def fits(rel):
    """For each column order and gap ratio, solve integer row constraints."""
    size,n = rel.shape[:2]
    if rel.dtype != np.bool_ or rel.shape != (size,n,3,n,3) or not size:
        raise ValueError("invalid strict order")
    v = levels(n)
    # (i,b) > (j,d) requires row[i] >= row[j] + 1 + v[d] - v[b].
    # Missing edges remain inert even along the longest checked path.
    edges = np.full((size,len(v),n,n),-10000,dtype=np.int64)
    for b in range(3):
        for d in range(3):
            weights = (1+v[:,d]-v[:,b])[None,:,None,None]
            np.maximum(edges, weights, out=edges, where=rel[:,None,:,b,:,d])
    u = np.zeros((size,len(v),n),np.int64)
    for _ in range(n):
        next_u = np.maximum(u,(edges+u[:,:,None,:]).max(axis=3))
        stable = (u==next_u).all(axis=2)
        u = next_u
    ok = stable.any(axis=1)
    k = np.flatnonzero(ok)
    if len(k):
        choice = stable[k].argmax(axis=1)
        value = u[k,choice,:,None]+v[choice,None,:]
        assert np.all(~rel[k] | (value[:,:,:,None,None] > value[:,None,None,:,:]))
    return ok


def crossing(rel, rows=None, columns=None):
    """Same pair of columns or rows in opposite strict orders."""
    n = rel.shape[1]
    rows = range(n) if rows is None else tuple(rows)
    columns = range(3) if columns is None else tuple(columns)
    row = np.zeros(len(rel),bool)
    col = np.zeros(len(rel),bool)
    for i in rows:
        for j in rows:
            if i >= j:
                continue
            for b in columns:
                for d in columns:
                    if b == d:
                        continue
                    row |= rel[:,i,b,j,b] & rel[:,j,d,i,d]
                    col |= rel[:,i,b,i,d] & rel[:,j,d,j,b]
    return row, col


def evaluate(x, eps):
    """Rows Q,T,t,C,c and columns Q,C,T, matching anchor_dose_stats."""
    if x.shape[1:] != (5,3):
        raise ValueError("expected five anchor levels")
    r = order(x, eps)
    incompatible = ~fits(r)
    # The interaction has no Q anchor. A duplicate column in a two-column
    # subtable adds no constraint: it can be assigned the same latent effect.
    four = ~fits(r[:,1:,:,1:,:])
    def two(i,j):
        pair = np.take(x[:,1:], [i,j,i], axis=2)
        return ~fits(order(pair,eps))
    score = two(1,2)
    shift = two(0,2)
    assert not np.any((score|shift) & ~four) and not np.any(four & ~incompatible)
    rows,cols = crossing(r)
    forward = np.logical_or(*crossing(r,(1,3),(1,2)))
    reverse = np.logical_or(*crossing(r,(2,4),(1,2)))
    any_flip = rows | cols
    assert not np.any((forward|reverse) & ~any_flip)
    assert not np.any(any_flip & ~incompatible)
    assert not np.any((forward | reverse) & ~score)
    return dict(incompatible=incompatible, four=four, score_only=score, shift_only=shift,
                row_flip=rows, column_flip=cols,
                any_flip=any_flip, higher_only=incompatible & ~any_flip,
                forward_flip=forward, reverse_flip=reverse)


def linear_fits(grid, eps):
    """Independent validation via unrestricted scalar effects and unit margins."""
    from scipy.optimize import linprog
    n = len(grid)
    # Separate exact implementation, using Fraction and no enumeration of column gaps.
    q = [Fraction.from_float(float(x)) for x in grid.flat]
    features = np.zeros((n*3,n+3))
    for i in range(n*3):
        features[i,i//3] = features[i,n+i%3] = 1
    edges = [(i,j) for i,x in enumerate(q) for j,y in enumerate(q) if x-y > 2*eps]
    if not edges:
        return True
    a = np.asarray([features[j]-features[i] for i,j in edges])
    # Fix redundant row and column origins. Disable presolve: in this environment
    # a redundant 58-row system with an explicit feasible witness was rejected.
    a = np.delete(a,[0,n],axis=1)
    res = linprog(np.zeros(n+1),A_ub=a,b_ub=-np.ones(len(edges)),bounds=(None,None),
                  method="highs-ds",options={"presolve":False})
    if res.status == 2:
        return False
    if not res.success or not np.all(a@res.x < -.999999):
        raise ValueError("unresolved linear feasibility")
    return True
