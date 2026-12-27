"""Preset depth interventions and offline actions, all at B1."""
import numpy as np
from dataclasses import dataclass
from common import parent_file
from scorecard import read
from contrast.score import P
from smalltower.encoder import TAPS
from smalltower.pairs import cutoff_law
from depthbudget.dense import evaluate,need
from depthbudget.positions import keys,DEPTHS


@dataclass(frozen=True)
class Arm:
    side:int
    depth:int
    key:str
    mode:str="only"
    route:str="fixed"

    @property
    def name(self):
        return f"{self.side}.{self.key}.{self.depth}.{self.mode}.{self.route}"

    @property
    def first(self):
        return f"{self.side}.{self.key}.{self.depth}"

    @property
    def last(self):
        return f"{self.side}.{self.key}.12"


def design():
    for side in DEPTHS:
        for key in keys(side):
            for depth in DEPTHS[side]:
                yield Arm(side,depth,key)
                if side not in (588,784) or depth==12:
                    continue
                for mode in ("r15","r05","veto","rescue","mean"):
                    for route in (("need","full","first","last","draw") if mode!="mean" else ("last",)):
                        yield Arm(side,depth,key,mode,route)


def shapes(pair,n):
    a,b=map(int,pair)
    d2=(a//n-b//n)**2+(a%n-b%n)**2
    return "axis" if d2*1024**2*np.pi>4096*n*n else "circle"


def data(p,job):
    cfg=read(job)
    with np.load(parent_file(cfg["source"],p+".npz")) as f:
        raw={k[:-4]:f[k] for k in f if k.endswith(".raw")}
        pairs={k[:-3]:f[k] for k in f if k.endswith(".ix")}
        ids=f["ids"].tolist()
    where={}
    for side in DEPTHS:
        with np.load(parent_file(job,f"{p}.{side}.npz")) as f:
            assert f["ids"].tolist()==ids[16:]
            for k in f["tags"]:
                where[k]=f[k]
    return ids,raw,pairs,where


def derive(a,raw,neg=None):
    def norm(x):
        return (x-x[:16].mean())/x[:16].std()
    x=norm(raw[a.first])
    y=norm(raw[a.last])
    z=x if a.mode=="only" else evaluate(x,y,a.mode)
    cut=max(z[:16])
    mass=None
    if neg is not None:
        vals,mass=cutoff_law(z[16:][neg])
        cut=np.r_[cut,vals][:,None]
    x=x[16:];z=z[16:]
    alarm=z>cut
    required=np.zeros_like(alarm) if a.mode=="only" else need(x,cut,a.mode)
    return cut,mass,x,z,alarm,required


def ranks(p,n,count=1):
    ix=np.random.default_rng(36000+P.index(p)).random((count,n)).argsort(1)
    return ix.argsort(1)


def choose(a,head,cut,alarm,required,rank=None):
    query=required
    late=required
    if a.route in ("full","first","last"):
        query=np.ones_like(required)
        if a.route=="last":
            late=query
        elif a.route=="first":
            late=np.zeros_like(required)
    if a.route=="draw":
        query=rank<required.sum(-1,keepdims=True)
        late=query
        alarm=np.where(query,alarm,head>cut)
    return alarm,query,late
