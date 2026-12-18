"""Register a draw with the signed configuration nested under 'design'.

The frozen bootstrap entry point also uses the name 'parents' inside the design.
Keep the Run's ordered parent IDs separate from the design's keyed receipt hashes.
This wrapper is purely orchestration, all numerical work uses route_statistics.
"""
import multiprocessing as mp
import os
import time

from common6 import allocate, digest, hashfile, load, require, run_dir
from statistics6 import _prepare, calibrate
import route_statistics as rs


def registered(name,ds,arms,caldata,testdata,calibration,stamp,inputs,workers,verify):
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and 1<=workers<=24 and rs.DATA is None,
            'CPU workers')
    config=rs.versioned(ds,arms,stamp,inputs)
    parent_ids=[run_dir(k).name for k in inputs]
    envelope=dict(design=config,coordinator=hashfile(__file__))
    folder=run_dir(name) if verify else allocate(name,parent_ids,**envelope)
    origin=load(folder/'config.json')
    require(origin['scope']==envelope and origin['parents']==parent_ids,'wrong design')
    cal=_prepare(ds,'cal',*caldata,arms,None)
    test=_prepare(ds,'test',*testdata,arms,None)
    require(calibration.arm_ids==tuple(arms) and calibrate(ds,*caldata,arm_ids=arms)==calibration,
            'calibration differs')
    cal.scores.flags.writeable=False
    test.scores.flags.writeable=False
    slices=rs.pieces(len(arms))
    start=time.time()
    rs.DATA=cal,test,calibration.cuts,folder,digest(config),verify
    print('resampling',name,len(arms),len(slices),workers,start,flush=True)
    try:
        if workers==1:
            for pair in slices:
                rs.estimate(pair)
        else:
            with mp.get_context('fork').Pool(workers) as pool:
                pool.map(rs.estimate,slices,chunksize=1)
    finally:
        rs.DATA=None
    info=dict(config=config,run=folder.name,categories=list(test.products),
              inputs=cal.sha256,outputs=test.sha256,thresholds=calibration.digest,
              batches={str(i):hashfile(folder/'batches'/f'{i:05}'/'accepted.json') for i,_ in slices},
              registered=hashfile(folder/'config.json'))
    require(rs.versioned(ds,arms,stamp,inputs)==config and hashfile(__file__)==envelope['coordinator'],
            'changed receipts')
    rs.fixed(folder/'accepted.json',info,verify)
    print('verified draws',name,digest(info),time.time()-start,flush=True)
