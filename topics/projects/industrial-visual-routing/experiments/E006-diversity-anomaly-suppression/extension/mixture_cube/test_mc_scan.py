"""Check P42 group identity and matched signed gates, using the full P40 kernel."""
from argparse import ArgumentParser
import numpy as np
import mc_run as run
from mc_run import scan, f, h, require, GATES, DS, WIDTH


def checks():
    grid=scan.grid()
    data=f.inputs()
    require(len(run.order())==len(set(run.order()))==len(GATES)==320 and
            len([g for g in range(len(GATES))if scan.coincident(g)is not None])==15,'gate set')
    for gate in range(len(GATES)):
        key=scan.key(gate)
        for d in DS:
            for part in data.products[d]:
                codes=scan.grouping(part,d,gate)
                direct=[]
                for phase,ix in zip(('cal','test'),part.indices,strict=True):
                    tail='-'+phase+'-'+d
                    high=grid[2][key['risk']+tail][ix]>=key['t']
                    side=grid[2]['CP31'+tail][ix]>=key['u']
                    direct.append(high.astype(int)*(2-side.astype(int)))
                np.testing.assert_array_equal(codes,np.concatenate(direct))
        prior=scan.coincident(gate)
        if prior is not None:
            for d in DS:
                for part in data.products[d]:
                    np.testing.assert_array_equal(scan.grouping(part,d,gate),scan.old.grouping(part,d,prior))
    print('groups',len(GATES),len(DS),sum(map(len,data.products.values())),flush=True)
    return data


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--real',action='store_true')
    args=parser.parse_args()
    h.install()
    data=checks()
    if args.real:
        shared=scan.prepare(data)
        for g in run.order()[:3]:
            x,tally,mark=scan.evaluate(data,g,shared)
            require(tally['states']==WIDTH**3 and tally['prior']==8 and
                    len(x['full'])==tally['spare_iso_omit'],'full pilot')
            print(scan.key(g),len(x['full']),tally['prior_full'],mark,flush=True)
            del x
