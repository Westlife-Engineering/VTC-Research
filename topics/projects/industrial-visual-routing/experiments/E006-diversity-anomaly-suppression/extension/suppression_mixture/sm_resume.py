"""P48 convert only historical lane-counter metadata to JSON integers before attestation."""
from argparse import ArgumentParser
import fcntl
import os
from types import SimpleNamespace

import numpy as np
import sm_run as scan
from sm_run import ROOT,require,hashfile


class Witness(scan.witness.Witness):
    def __call__(self,*args,**kwargs):
        super().__call__(*args,**kwargs)
        for key,number in self.matches.items():
            require(isinstance(number,(int,np.integer))and 0<=int(number)==number,'integral witness count')
            self.matches[key]=int(number)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(1<=args.workers<=len(scan.RISK)and os.environ.get('CUDA_VISIBLE_DEVICES')=='','P48 CPU only')
    # Process-local witness binding. Raw cells, their hashes, and accepted sources stay frozen.
    scan.witness=SimpleNamespace(**dict(vars(scan.witness),Witness=Witness))
    with (ROOT/'scan.lock').open('a')as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print('P48 witness metadata adapter',hashfile(__file__),scan.check(),flush=True)
        scan.run(args.workers,args.verify)
