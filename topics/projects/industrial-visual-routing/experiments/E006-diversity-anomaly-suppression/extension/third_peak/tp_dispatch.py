"""Restore the execution namespace expected by the inherited scanner, without changing any cells."""
from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
import tp_run as scan

if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--workers',type=int,default=8)
    cli.add_argument('--verify',action='store_true')
    a=cli.parse_args()
    scan.require(os.environ['CUDA_VISIBLE_DEVICES']=='' and 1<=a.workers<=len(scan.RISK),'P62 CPU only')
    with (scan.ROOT/'scan.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        scan.require(scan.run.__globals__ is scan.tile_task.__globals__ is scan._scope,'one dispatch scope')
        scan._scope['_scope']=scan._scope
        print('P62 dispatch',scan.hashfile(Path(__file__)),scan.check(),flush=True)
        scan.run(a.workers,a.verify)
