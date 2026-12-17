"""Descriptive layout groups for A5 and SETS. Only the normal bank defines groups."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import numpy as np
from PIL import Image

from common6 import (DS, HERE, R, allocate, check_image, cohort, digest, hashfile, keyset,
                     load, put, require, run_dir)


# Assigned by inspecting the first six bank images in the locked E005 order.
# No test, calibration or development query enters these product annotations.
LAYOUTS={
    'VisA':{
        'aligned':('candle','cashew','chewinggum','macaroni1','pcb2','pcb3','pcb4','pipe_fryum'),
        'variable':('capsules','macaroni2','fryum','pcb1')},
    'MVTec':{
        'aligned':('bottle','cable','capsule','pill','toothbrush','transistor','zipper'),
        'variable':('hazelnut','metal_nut','screw'),
        'texture':('carpet','grid','leather','tile','wood')},
    'KSDD2':{'texture':('surface',)}
}


def layout(ds,product):
    group,=[k for k,v in LAYOUTS[ds].items() if product in v]
    return group


def luminance(s):
    require(s['gold']==0 and s['split']=='dev','normal bank only')
    with check_image(s) as im:
        gray=im.convert('L').resize((48,48),Image.Resampling.BOX)
        g=np.asarray(gray,dtype=np.float64).reshape(-1)
    g-=g.mean()
    norm=np.linalg.norm(g)
    require(norm>0.,'flat reference')
    return g/norm


def compute():
    result=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for ds in DS:
            banks=cohort(ds,'cal')[0]
            require(set(banks)=={x for group in LAYOUTS[ds].values() for x in group},'unknown product')
            for prod,rows in banks.items():
                arr=np.stack(list(pool.map(luminance,rows)))
                gram=arr @ arr.T
                pairs=gram[np.triu_indices(len(arr),1)]
                result.append(dict(dataset=ds,category=prod,layout=layout(ds,prod),
                                   bank_images=len(rows),reference_sha256=keyset(rows),
                                   inspected_first_six=keyset(rows[:6]),
                                   mean_gray_correlation=float(pairs.mean()),
                                   median_gray_correlation=float(np.median(pairs)),
                                   template_gray_correlation=float(gram[0,1:].mean())))
                print(ds,prod,result[-1]['layout'],round(result[-1]['mean_gray_correlation'],3),flush=True)
    return result


def run():
    from contract6 import check
    stamp=check()
    folder=allocate('layouts',[run_dir('inputs').name],stamp=stamp,script=hashfile(__file__),
                    groups=LAYOUTS,normal_only=True)
    start=time.time()
    result=compute()
    path=folder/'accepted.json'
    if path.is_file():
        require(load(path)['rows']==result,'normal bank analysis drift')
    else:
        put(path,dict(stamp=stamp,start=start,end=time.time(),rows=result,
                      digest=digest(result),script=hashfile(__file__)),pretty=True)
    print('Verified',folder,hashfile(path))


if __name__=='__main__':
    run()

