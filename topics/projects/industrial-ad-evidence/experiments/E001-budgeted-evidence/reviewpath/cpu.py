"""C++17 single-thread ordered square-pixel materialization. Build the logged source snapshot."""
import ctypes as ct
from pathlib import Path
import subprocess
import numpy as np
from common import OUT,sha


class Review:
    def __init__(self,root=OUT):
        src=Path(__file__).with_name("pixels.cpp")
        shared=root/"pixels.so"
        assert not shared.exists()
        compiler="g++"
        args=[compiler,"-std=c++17","-O3","-Wall","-Wextra","-Werror","-fPIC","-shared",
              str(src),"-o",str(shared)]
        subprocess.run(args,check=True)
        self.meta=dict(command=args,compiler=subprocess.check_output([compiler,"--version"],text=True).splitlines()[0],
              source=sha(src.read_bytes()),library=sha(shared.read_bytes()))
        self.library=ct.CDLL(str(shared.resolve()))
        self.fn=self.library.ordered_pixels
        self.fn.argtypes=[ct.c_int]*5+[ct.c_void_p]
        self.fn.restype=ct.c_int

    def __call__(self,pair,n,shape="circle",budget=2048):
        k=int(budget)
        if not 0<k<=8192 or not 0<int(n)<=840 or len(pair)!=2 or not 0<=min(pair)<=max(pair)<int(n)**2:
            raise ValueError("Invalid pixel request")
        dst=np.empty(k,np.int32)
        mode={"circle":0,"axis":1,"normal":2}[shape]
        r=self.fn(int(n),int(pair[0]),int(pair[1]),mode,k,dst.ctypes.data)
        assert r>0
        return dst
