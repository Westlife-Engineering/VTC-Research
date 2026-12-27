import ctypes as ct
from pathlib import Path
import subprocess
import numpy as np
from common import OUT,sha

class Rectangle:
    def __init__(self,build=False):
        src=Path(__file__).with_suffix(".cpp")
        obj=OUT/"rectangle.so"
        if build:
            assert not obj.exists()
            args=["g++","-std=c++17","-Wall","-Wextra","-Werror","-shared","-O3","-fPIC",str(src),"-o",str(obj)]
            subprocess.run(args,check=True)
            self.meta=dict(args=args,source=sha(src.read_bytes()),library=sha(obj.read_bytes()),
                compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0])
        self.lib=ct.CDLL(str(obj.resolve()))
        self.fn=self.lib.rect
        self.fn.argtypes=[ct.c_int]*8+[ct.c_void_p]*2
        self.fn.restype=ct.c_int
    def __call__(self,h,w,n,pair,square,mode,k):
        ids=np.empty(k,np.int32)
        radius2=np.empty(k,float)
        ok=self.fn(h,w,n,int(pair[0]),int(pair[1]),int(square),mode,k,ids.ctypes.data,radius2.ctypes.data)
        assert ok>0,(h,w,n,pair,square,mode,k,ok)
        assert np.all(radius2[1:]>=radius2[:-1])
        return ids,radius2
