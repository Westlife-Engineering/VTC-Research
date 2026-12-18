"""Run only the historical comparator with the verified E006 archive loaded."""
import sys
from types import SimpleNamespace, FunctionType
import numpy as np
from common6 import require, hashfile
from verification.archived import install
from authority import install as current_authority


def plain(v):
    """Normalize only NumPy integer metadata, never arrays, predictions or thresholds."""
    if isinstance(v,np.integer):
        require(int(v)==v,'lossless archive count')
        return int(v)
    if isinstance(v,(list,tuple)):
        return [plain(x) for x in v]
    if isinstance(v,dict):
        return {k:plain(x) for k,x in v.items()}
    return v


if __name__=='__main__':
    require(len(sys.argv) in (2,3) and sys.argv[1] in ('VisA','MVTec','KSDD2')
            and sys.argv[2:] in ([],['--verify']),'P45 historical overlap command')
    current_authority()
    print('E006 archive',install(),flush=True)
    import ua_replay
    def fixed(path,proof,verify):
        ua_replay.draw.fixed(path,dict(plain(proof),archive_loader=hashfile(__file__)),verify)
    module=SimpleNamespace(**dict(vars(ua_replay.draw),fixed=fixed))
    original=ua_replay.prior
    prior=FunctionType(original.__code__,dict(original.__globals__,draw=module),original.__name__)
    prior(sys.argv[1],len(sys.argv)==3)
