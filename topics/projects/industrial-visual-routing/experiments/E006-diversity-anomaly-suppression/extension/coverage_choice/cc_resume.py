"""P52 after an inherited default selected 112 masks. Only dispatch the eight sealed columns."""
from argparse import ArgumentParser
import fcntl
import os
import cc_run as study
import cc_grid as u


def correct_default():
    take=u.mask_cells
    u.require(u._scope['mask_cells']is take and take.__defaults__==(range(u.base.WIDTH),)
              and u.WIDTH==8 and u.base.WIDTH==112 and u.TOTAL==1198080,'bound mask inventory')
    take.__defaults__=(range(u.WIDTH),)
    u.require(u.base.mask_cells.__defaults__==(range(112),),'untouched historical method')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    u.require(os.environ.get('CUDA_VISIBLE_DEVICES')==''and 1<=a.workers<=13,'CPU only')
    with (u.ROOT/'scan.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        correct_default()
        proof=dict(protocol=study.check(),wrapper=u.hashfile(__file__),masks=u.mask_labels(),
                   previous_run=u.hashfile(u.ROOT/'run-01.log'),prior_code=u.hashfile(u.HERE/'cc_grid.py'))
        u.s.rs.fixed(u.ROOT/'dispatch.json',proof,a.verify or (u.ROOT/'dispatch.json').exists())
        print('P52 sealed dispatch',u.digest(proof),flush=True)
        study.run(a.workers,a.verify)
