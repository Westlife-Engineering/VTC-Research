"""Native pixel centres retained after integer shifts on the already resized input."""
import ctypes as ct
from pathlib import Path
import subprocess
from functools import lru_cache
import numpy as np
from common import OUT,sha
from reviewpath.live import style


@lru_cache(None)
def box(side,kind,dy,dx):
    j=(2*np.arange(1024)+1)*side
    def lo(l):
        return int(j.searchsorted(l*2048))
    def span(d):
        return lo(max(-d,0)),lo(min(side,side-d))
    if kind=="frame":
        assert dy==0 and abs(dx)<=28
        return 0,1024,lo(28),lo(side-28)
    assert kind in ("mirror","edge")
    return (*span(dy),*span(dx))


class Ordered:
    def __init__(self):
        src=Path(__file__).with_name("pixels.cpp")
        so=OUT/"translated.so"
        assert not so.exists()
        cmd=["g++","-std=c++17","-O3","-Wall","-Wextra","-Werror","-fPIC","-shared",str(src),"-o",str(so)]
        subprocess.run(cmd,check=True)
        self.meta=dict(cmd=cmd,source=sha(src.read_bytes()),library=sha(so.read_bytes()))
        self.library=ct.CDLL(str(so.resolve()))
        self.fn=self.library.ranked
        self.fn.argtypes=[ct.c_int]*10+[ct.c_void_p]
        self.fn.restype=ct.c_int

    def __call__(self,pair,side,kind,dy,dx):
        a,b=map(int,pair)
        axis=style([a,b],side//14*15,"inverse")=="axis"
        dest=np.empty(2048,np.int32)
        k=self.fn(side,a,b,int(axis),dy,dx,*box(side,kind,dy,dx),dest.ctypes.data)
        assert k>0
        return dest
