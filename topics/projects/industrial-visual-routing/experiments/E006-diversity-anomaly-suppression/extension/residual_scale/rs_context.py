"""Process-local registry for P25, leaving all prior controller and evidence files intact."""
import importlib
from pathlib import Path
import sys

LOCAL=Path(__file__).resolve().parent
OPS=LOCAL.parent/'operations'
SCOPE='residual_scale'
sys.path.insert(0,str(OPS))
import context as base
from common6 import require, hashfile

require(Path(base.__file__).resolve()==OPS/'context.py' and LOCAL.name==SCOPE,'unexpected operational module')
ORIGINAL_SETUP=base.setup
ORIGINAL_FILES=base.sources
SPEC=(SCOPE,'rs_fleet','ResidualScale','rs_session')


def sources():
    files={str(Path('../operations')/k):v for k,v in ORIGINAL_FILES().items() if k!='../authority.py'}
    files['../authority.py']=hashfile(LOCAL.parent/'authority.py')
    files.update({k:hashfile(LOCAL/k) for k in ('rs_context.py','rs_control.py','lane6.py')})
    return files


def predecessor(name):
    require(name==SCOPE,'wrong queue')
    module=importlib.import_module('rs_fleet')
    require(Path(module.__file__).resolve()==LOCAL/'rs_fleet.py','wrong queue module')
    require(module.predecessor_release() is not None,'check P19 signatures and shutdown')


def setup(name):
    require(name==SCOPE,'P25 only')
    f=ORIGINAL_SETUP(name)
    require(f.F==base.ROOT/SCOPE/'fleet','registry redirected')
    f.HERE=LOCAL
    return f


def register():
    """Only called in a fresh P25 scheduler or worker process."""
    require(tuple(base.SCOPES)[-1]=='spatial_coverage' and SCOPE not in base.SCOPES,'unexpected predecessor')
    base.SCOPES[SCOPE]=SPEC
    base.sources=sources
    base.setup=setup
