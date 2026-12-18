"""Load a sealed scientific session, with the current execution scope kept separate."""
import importlib
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE))
from authority import AUTH, END, GUARD, install
from common6 import R, hashfile, load, require
from fleet6 import elapsed_hours

ROOT=R/'extension'
SCOPES={'primary':('','dispatch','Extension','inference'),
        'challengers':('challengers','challenger_fleet','Challenger','challenger_session'),
        'wide':('wide','wide_fleet','Wide','wide_session'),
        'expanded_normal':('expanded_normal','en_fleet','Expanded','en_session'),
        'site_intervention':('site_intervention','site_fleet','Site','site_session'),
        'spatial_coverage':('spatial_coverage','wc_fleet','Coverage','wc_session')}


def setup(name):
    folder,source,kind,module=SCOPES[name]
    sys.path.insert(0,str(BASE/folder))
    install()
    scope=importlib.import_module(source)
    f=scope.fleet
    require(f.F==ROOT/folder/'fleet','wrong queue')
    f.HERE=HERE
    f.WALL=END
    f.GUARD=GUARD
    f.elapsed_hours=elapsed_hours
    return f


def session(name):
    _,_,kind,module=SCOPES[name]
    return getattr(importlib.import_module(module),kind)


def sources():
    return {n:hashfile(HERE/n) for n in ('context.py','control.py','lane6.py','../authority.py')}


def scope_for(slot):
    matches=[k for k,(f,*_) in SCOPES.items() if slot.parent==ROOT/f/'fleet/slots']
    require(len(matches)==1,'unknown slot')
    return matches[0]


def stop(f,now):
    """Only a marked one-time stop addressed to the earlier, empty scheduler is ignored."""
    path=f.CONTROL/'stop'
    if not path.exists():
        return False
    try:
        record=load(path)
        return not (record.get('retire_scheduler')==AUTH and -1.<=now-record['time']<45)
    except FileNotFoundError:
        return False
    except (ValueError,AttributeError,KeyError,TypeError):
        return True


def charges(name,now):
    """Cumulative GPU hours are a measurement, never a dispatch gate."""
    sys.path.insert(0,str(BASE/'challengers'))
    from challenger_fleet import historical, slots
    hours=historical(now)
    for key,(folder,*_) in SCOPES.items():
        if key!='primary':
            hours+=elapsed_hours(slots(ROOT/folder/'fleet'),now)
        if key==name:
            break
    return hours
