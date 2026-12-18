"""P63. Compare receipt structures in the same JSON representation already used by digest()."""
from argparse import ArgumentParser
import fcntl
import json
import os
from pathlib import Path

import sg_run as sg
from common6 import encode

original=sg.draw.fixed


def canonical(path,record,verify):
    obj=json.loads(encode(record))
    sg.require(sg.digest(obj)==sg.digest(record),'json roundtrip changed signed content')
    return original(path,obj,verify)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=('seal',*sg.DS))
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    sg.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    sg.s.lk_index.install()
    sg.draw.fixed=canonical
    print('P63 dispatcher',sg.hashfile(Path(__file__)),flush=True)
    with (sg.ROOT/(a.stage+'.lock')).open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.stage=='seal':
            sg.seal(a.verify)
            print(sg.check())
        else:
            sg.process(a.stage,a.verify)
