"""Independent R46 directed farthest-first verification on exact online Gram values."""
import numpy as np


def witness(gram,order):
    assert gram.shape==(576,576) and gram.dtype==np.float32 and len(order)==192
    d=np.float32(1)-gram
    np.fill_diagonal(d,np.inf)
    nearest=d.min(0)
    active=np.ones(len(d),dtype=bool)
    ties=0
    for i,j in enumerate(order):
        indices=np.flatnonzero(active)
        score=nearest[indices]
        largest=score.max()
        winners=indices[score==largest]
        assert j==winners[0],(i,j,winners[0])
        ties+=int(len(winners)>1)
        active[j]=False
        if i==0:
            nearest=d[j].copy()
        else:
            np.minimum(nearest,d[j],out=nearest)
    return ties
