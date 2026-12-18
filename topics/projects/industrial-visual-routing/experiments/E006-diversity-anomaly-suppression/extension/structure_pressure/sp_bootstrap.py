"""P35. Use the signed per-product P33 estimators on exact P35 score codes."""
from argparse import ArgumentParser
import os
from types import SimpleNamespace

import sp_index as ix
from sp_index import prior,ROOT,HERE,hashfile,require,DS,draw,REF
from sp_positions import install

boot=prior.private_stage('te_bootstrap')
require(boot.REF==REF and boot.DS==DS and boot.draw is draw and draw.DRAWS==2001,'P35 draw specification')
boot.g=SimpleNamespace(HERE=prior.P33,ROOT=ROOT,tag=ix.tag,check=ix.check,
                       read_index=ix.read_index,library=ix.library)
boot.ROOT=ROOT
boot.tag=lambda d:'structure-bootstrap-'+d
boot.alerts=prior.private_stage('te_alarms')
boot.alerts.g=ix
boot.precision=prior.private_stage('te_precision')
original=boot.spec


def spec(d):
    return dict(original(d),structure=hashfile(__file__),adapter=hashfile(prior.HERE/'sr_index.py'))


boot.spec=spec
joint=prior.private_stage('te_joint')
joint.boot=boot


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('dataset',choices=DS)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 1<=args.workers<=20,'CPU')
    install()
    boot.run(args.dataset,args.workers,args.verify)
