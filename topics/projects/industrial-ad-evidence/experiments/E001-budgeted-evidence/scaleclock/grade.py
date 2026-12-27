"""Report pilot quality before looking at any service timings."""
import runpy
from pathlib import Path
from common import save
from scorecard import read,parents,table
from multitask.panel import panel
from scaleclock.audit import inspect,hit_table,gains,assertions
from scaleclock.service import PLAN,lock_plan

def main():
    lock_plan()
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_scaleclock.py'))
    names=[t for t in tests if t.startswith('test_')]
    for t in names:tests[t]()
    ids=parents()
    q=ids[2]
    assertions(q)
    h=read(q)
    assert h['inputs'][:2]==ids[:2] and h['plan']==PLAN
    arms=h['arms']
    by,metrics=inspect(q,arms,panel(ids[0],'pilot'))
    table('quality.csv',hit_table(arms,metrics))
    table('change.csv',list(gains(arms,metrics)))
    save('summary.json',dict(inputs=ids,plan=PLAN,calls=len(by),tests=names,arms=arms))

if __name__=='__main__':main()
