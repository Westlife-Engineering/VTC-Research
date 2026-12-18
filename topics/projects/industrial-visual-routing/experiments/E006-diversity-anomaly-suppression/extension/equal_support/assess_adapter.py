"""Pass the sealed integrated policy to the shared assessment API as its design."""
from types import SimpleNamespace
import argparse
import assess_equal as sealed

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=sealed.DS)
    parser.add_argument('--mode',choices=('run','tables','audit'),default='run')
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    p=sealed.study
    report=SimpleNamespace(study=SimpleNamespace(design=p,data=p.data,tag=p.tag,check=p.check),
            NAME=sealed.NAME,diagnostics=sealed.diagnostics,families=sealed.families,contrasts=sealed.contrasts)
    sealed.stats.run(report,a.dataset,a.mode,a.workers,a.verify)
