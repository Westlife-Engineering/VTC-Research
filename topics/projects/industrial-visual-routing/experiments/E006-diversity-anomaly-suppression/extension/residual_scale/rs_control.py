"""Use the current E006 scheduler for a single additional isolated P25 queue."""
import argparse
import time
from pathlib import Path
import rs_context as ctx


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('watch','check'))
    args=ap.parse_args()
    ctx.register()
    import control
    ctx.require(Path(control.__file__).resolve()==ctx.OPS/'control.py' and
                control.setup is ctx.setup and control.sources is ctx.sources,'controller import')
    control.predecessor=ctx.predecessor
    if args.action=='check':
        f=ctx.setup(ctx.SCOPE)
        print(control.GUARD,f.F,control.charges(ctx.SCOPE,time.time()),ctx.sources())
    else:
        control.serve(ctx.SCOPE)


if __name__=='__main__':
    main()
