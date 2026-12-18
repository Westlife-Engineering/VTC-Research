"""Execute the frozen P6 sampler, then its reporting and read-only replay checks."""
import argparse
from common6 import DS, hashfile, load, require, run_dir
import assess_local as study
from draw_run import registered


def execute(ds,workers,verify):
    study.install()
    stamp=study.check()
    parents=(study.tag('cal',ds),study.tag('test',ds))
    path=run_dir(parents[0])/'cuts.json'
    require(hashfile(path)==load(run_dir(parents[1])/'accepted.json')['cuts'],'cut binding')
    cal=study.read_calibration(path)
    registered(study.NAME+ds,ds,study.ARMS,study.data('cal',ds,stamp)[:2],
               study.data('test',ds,stamp)[:2],cal,stamp,parents,workers,verify)
    require(stamp==study.check(),'version mismatch')
    study.run(ds,'rebuild',workers,verify)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=DS)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    execute(args.dataset,args.workers,args.verify)
