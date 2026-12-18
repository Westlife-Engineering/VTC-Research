"""Activate the P25 queue then enter the signed GPU lane with the original arguments."""
from pathlib import Path
import runpy
import sys
import rs_context as ctx


if __name__=='__main__':
    ctx.register()
    slot=Path(sys.argv[1]).resolve()
    ctx.require(ctx.base.scope_for(slot)==ctx.SCOPE,'foreign slot')
    runpy.run_path(str(ctx.OPS/'lane6.py'),run_name='__main__')
