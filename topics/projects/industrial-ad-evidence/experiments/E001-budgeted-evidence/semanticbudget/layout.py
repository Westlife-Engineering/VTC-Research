"""OS01. No defect labels in the scheduler. Read only two possible texts and a visual activation."""
import numpy as np

from semanticbudget.groups import LEVELS,allocation

SEED = 20261227
N = 128
MASKS = np.stack([np.random.default_rng(SEED+1009*i).permutation(LEVELS) for i in range(N)])
assert np.unique(MASKS,axis=0).shape==(N,36)
ONE = np.ones((36,36),int)
FINE = ONE+np.eye(36,dtype=int)
COARSE = ONE-np.eye(36,dtype=int)
TRIALS = np.vstack([np.full(36,2),np.ones(36,int),np.zeros(36,int),FINE,COARSE,MASKS])
BASELINES = ("full","uniform","coarse")
MAIN = ("semantic","foreign","title","entry","visual","scatter","random",
        "replay","replay_foreign","replay_visual","amplify")
OTHERS = tuple("book"+str(i) for i in range(8))
ALL = (*BASELINES,*MAIN,*OTHERS)


def plan(scores,visual,scatter,c,random):
    assert scores.shape==(len(TRIALS),3,8)
    gain,cost = scores[3:39]-scores[1],scores[39:75]-scores[1]
    assert visual.shape==(len(TRIALS),) and scatter.shape==(2,36)
    foreign = (c+1)%8
    def choose(k,j):
        return allocation(np.abs(gain[:,k,j]),np.abs(cost[:,k,j]))
    def exact(j):
        return MASKS[np.abs(scores[75:,2,j]-scores[0,2,j]).argmin()]
    def extreme(j):
        # Sign of the uncompressed prediction only, never of the true label.
        return MASKS[(scores[75:,2,j]*np.sign(scores[0,2,j])).argmax()]
    result = dict(full=TRIALS[0],uniform=TRIALS[1],coarse=TRIALS[2],
        semantic=choose(2,c),foreign=choose(2,foreign),title=choose(0,c),entry=choose(1,c),
        visual=allocation(visual[3:39],visual[39:75]),scatter=allocation(*scatter),random=MASKS[random],
        replay=exact(c),replay_foreign=exact(foreign),replay_visual=MASKS[visual[75:].argmin()],
        amplify=extreme(c))
    assert tuple(result)==BASELINES+MAIN
    result.update({k:choose(2,j) for j,k in enumerate(OTHERS)})
    assert np.array_equal(result["semantic"],result[OTHERS[c]])
    assert np.array_equal(result["foreign"],result[OTHERS[foreign]])
    return np.stack([result[k] for k in ALL])
