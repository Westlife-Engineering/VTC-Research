"""D60e. Integer double-disc engine and independent exhaustive synthetic checks."""
import ctypes as ct
from pathlib import Path
import subprocess
import numpy as np
from common import OUT,expired,save,sha
from crossdata.records import LOCK,V03
from scorecard import parents,read,table

S=53760

class Engine:
    def __init__(self):
        src=Path(__file__).with_suffix(".cpp")
        obj=OUT/"cert.so"
        args=["g++","-std=c++17","-O3","-Wall","-Wextra","-Werror","-shared","-fPIC",str(src),"-o",str(obj)]
        assert not obj.exists()
        subprocess.run(args,check=True)
        self.meta=dict(args=args,source=sha(src.read_bytes()),library=sha(obj.read_bytes()),
            compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0])
        self.lib=ct.CDLL(str(obj.resolve()))
        i,p=ct.c_int,ct.c_void_p
        self.lib.solve.argtypes=[i,i,i,p,i,i,i,p]
        self.lib.solve.restype=i
        self.lib.evaluate.argtypes=[i,i,i,p,i,p,p]
        self.lib.evaluate.restype=None

    def frame(self,h,w,k,ids):
        assert 2*np.ceil(np.sqrt(k))<=min(h,w) and len(ids)==len(np.unique(ids))
        self.ps=np.zeros((h,w+1),np.int32)
        y,x=np.divmod(ids,w)
        self.ps[y,x+1]=1
        self.ps.cumsum(axis=1,out=self.ps)
        self.args=h,w,k,self.ps.ctypes.data
        self.need=(len(ids)+1)//2

    def score(self,pts):
        a=np.ascontiguousarray(pts,dtype=np.int64).reshape(-1,2,2)
        n=len(a)
        out=np.empty(n,np.int32)
        self.lib.evaluate(*self.args,n,a.ctypes.data,out.ctypes.data)
        return out

    def solve(self,step=16,limit=30000):
        out=np.empty(8,np.int64)
        rc=self.lib.solve(*self.args,self.need,limit,step,out.ctypes.data)
        if rc==1:
            assert np.any(out[4:6]!=out[6:])
            assert self.score(out[4:])[0]==out[3]>=self.need
        else:
            assert out[3]==0 and rc in (0,-1)
        return dict(code=rc,nodes=out[0],unknown_bins=out[1],depth=out[2],pixels=out[3],
                    y1=out[4],x1=out[5],y2=out[6],x2=out[7])

def exhaustive(h,w,k,ids,xy):
    y,x=np.indices((h,w)).reshape(2,-1)*S+S//2
    gt=np.zeros(h*w,bool)
    gt[ids]=True
    distance=lambda q:(q[0]-y)**2+(q[1]-x)**2
    return np.array([gt[np.argsort(np.minimum(distance(a),distance(b)),kind="stable")[:k]].sum() for a,b in xy])

def main():
    v03,c3=parents()[:2]
    assert v03==V03 and read(c3)["manifest"]==LOCK
    f=Engine()
    rng=np.random.default_rng(60001)
    rows=[]
    for h,w,k in ((16,28,1),(24,28,28),(28,112,80),(65,47,101)):
        q=np.array([[0,0],[h*S,w*S],[h*S//2,w*S//2],[0,w*S//2],[1,1],[0,w*S],[h*S,0]])
        a=rng.integers([0,0],[h*S+1,w*S+1],size=(300,2,2),dtype=np.int64)
        a[:48]=a[:48]//S*S
        a[:16,1]=a[:16,0]
        pairs=np.concatenate([a,np.array([[i,j] for i in q for j in q])])
        for j,ids in enumerate((rng.choice(h*w,k,False),rng.choice(h*w,2*k+1,False),np.array([0,h*w-1]),
                                np.arange(k),rng.choice(h*w,max(3,k//2),False))):
            expired()
            f.frame(h,w,k,ids)
            expected=exhaustive(h,w,k,ids,pairs)
            np.testing.assert_array_equal(expected,f.score(pairs))
            cert=f.solve(8,limit=2000)
            assert cert["code"] or expected.max()<f.need
            if cert["code"]==1:
                pts=np.array([cert[x] for x in ("y1","x1","y2","x2")]).reshape(1,2,2)
                assert exhaustive(h,w,k,ids,pts)[0]==cert["pixels"]
            limited=f.solve(8,limit=0)
            if not limited["code"]:
                assert expected.max()<f.need
            rows.append(dict(h=h,w=w,k=k,j=j,pairs=len(pairs),best=expected.max(),need=f.need,
                             code=cert["code"],limited=limited["code"],nodes=cert["nodes"]))
    h=w=144
    k=9
    for j,(ids,step,expected) in enumerate(((np.arange(4),144,-1),
             (np.array([i*w+j for i in range(5,144,40) for j in range(5,144,40)]),8,0),
             (np.array([72*w+72]),144,1))):
        f.frame(h,w,k,ids)
        check=f.solve(step,limit=0)
        assert check["code"]==expected
        full=f.solve(step,limit=2000)
        assert full["code"]==int(expected!=0)
        rows.append(dict(h=h,w=w,k=k,j=j,pairs=0,best="",need=f.need,code=full["code"],
                         limited=expected,nodes=full["nodes"]))
    assert {-1,0,1}<=set(r["limited"] for r in rows)
    table("checks.csv",rows)
    save("summary.json",dict(manifest=LOCK,compiler=f.meta,checks=sum(r["pairs"] for r in rows),
        tests=len(rows),mismatches=0,scale=S))
if __name__=="__main__":
    main()
