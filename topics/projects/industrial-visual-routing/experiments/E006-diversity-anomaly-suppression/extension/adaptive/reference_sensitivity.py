"""Do the two reference implementations lead to different branch decisions?"""
import sys
import os
import numpy as np

from analysis6 import checked_csv
from common6 import DS, cohort, hashfile, load, require, run_dir
from contract6 import read_row, unpack
from cache_maps import open_column
from normal_support import MAP_ORDER, reference
from policy import GATE, LEVEL, ROUTES, risks
from policy_run import OUT, install
from response_plan import TAG


def compare():
    folder=run_dir(TAG)
    require(hashfile(folder/'index.json')==load(folder/'accepted.json')['index_sha256'],'normal rows')
    index=load(folder/'index.json')
    tests=list(dict.fromkeys((x,q) for _,_,x,q in ROUTES.values() if x!='hash50'))
    for ds in DS:
        banks={}
        refs=cohort(ds,'cal')[0]
        for name,images in refs.items():
            records=[read_row(index[f'{ds}/{name}/{i}']) for i in range(len(images))]
            require([r['id'] for r in records]==[r['id'] for r in images],'normal order')
            banks[name]=np.asarray([[unpack(r['maps'][k]) for k in MAP_ORDER] for r in records])
        for phase in (('dev',) if ds=='KSDD2' else ())+('cal','test'):
            q=cohort(ds,phase)[1]
            maps=open_column(ds,phase,'input')
            categories=np.array([s['category'] for s in q])
            for cat in refs:
                use=maps[categories==cat,:4]
                base,counts=risks(use,reference(ds,cat))
                alt,counts_alt=risks(use,banks[cat])
                n=len(refs[cat])
                for key,quant in tests:
                    old=counts[key]*1000>=quant*n
                    new=counts_alt[key]*1000>=quant*n
                    yield dict(dataset=ds,phase=phase,category=cat,signal=key,q_milli=quant,n=len(old),
                               cpu_count=int(old.sum()),gpu_count=int(new.sum()),
                               changed=int((old!=new).sum()),
                               max_abs_risk_change=float(abs(base[key]-alt[key]).max()))


if __name__=='__main__':
    require(sys.argv[1:] in ([],['--verify']) and os.environ['CUDA_VISIBLE_DEVICES']=='','usage [--verify]')
    install()
    result=list(compare())
    print(checked_csv(OUT/'reference_sensitivity.csv',result,bool(sys.argv[1:])))
    print('changes',sum(r['changed'] for r in result))
    print('default',sum(r['changed'] for r in result if (r['signal'],r['q_milli'])==(GATE,LEVEL)))
