"""P44, use the original two-threshold statistics with the signed P39 image risks."""
from pathlib import Path
from functools import lru_cache
from types import FunctionType
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/k)for k in ('threshold_surface','tail_mixture')]
import su_grid as previous
import su_run as original
import tm_run as mixture
from su_grid import (R,CP,BACKGROUNDS,TRIPLES,LINES,ENDPOINTS,EIDS,LOW,HIGH,COUNT,RANK,BATCH,
    FIELDS,HOST,AUTH,DS,V,M,K,REF,checked_csv,install,csv_rows,SPLITS,labels,Product,Library,
    reduce_state,g,co,ev,p,s,rd,hf,pr,scan,sha,load,digest,hashfile,run_dir,allocate,require)

TAG='mixture-surface'
ROOT=R/'extension/mixture_surface'
LOCK=ROOT/'protocol.json'
OUT=HERE/'results'
RISK=('TM0133','TM0148','TM0177','TM0190','TM0448')
axis_arrays=FunctionType(previous.axis_arrays.__code__,globals(),'axis_arrays')
require(tuple(mixture.LINES)==tuple(LINES) and tuple(mixture.t.REF)==tuple(REF) and
        tuple(mixture.FIELDS)==tuple(FIELDS),'comparison scope and action indices')


@lru_cache(maxsize=1)
def history():
    return mixture.open_grid()


def inputs():
    source,_,old,refs,exact=previous.inputs()
    _,_,axes=history()
    signals={}
    grids={}
    for tag in (*RISK,CP):
        values={k:axes[f'{tag}-{k[0]}-{k[1]}']for k in SPLITS}
        grids[tag]=rd.grid({k:v[None]for k,v in values.items()},0)
        signals[tag]=values
        if tag==CP:
            require(len(grids[tag][0])==16398 and np.array_equal(old[tag][0],grids[tag][0]),'concentration domain')
            for d in DS:
                for part in source[d].values():
                    for phase,j,c in zip(('cal','test'),part['indices'],part['c'],strict=True):
                        require(np.array_equal(values[phase,d][j],c),'P34/P39 concentration mismatch')
        else:
            require(len(grids[tag][0])==16400 and np.array_equal(axes[tag],grids[tag][0]),'risk domain')
    return source,signals,grids,refs,exact
