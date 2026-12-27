"""R139. Build one explicit configuration. The launcher retains the normal handover."""
import argparse
from configure import setup
from control import R, get
from designs import OUTPUTS, write, design
from launch import FROZEN
from study import path_for
import depth_plan as p


CODE=["depth_worker.py","depth_model.py","depth_plan.py","depth_source.py","depth_verify.py",
      "test_depth_model.py","test_depth_source.py","test_depth_verify.py","DEPTH_MODEL.md","DEPTH_SOURCE.md",
      "directed_model.py","directed_evidence.py","directed_verify.py","stage_depth.py",
      "worker.py","study.py","configure.py","designs.py","paired.py"]


def build(name,level,prev=None,retry=None,index="D139i"):
    assert (level=="smoke")==(prev is None)
    ranks=str(path_for(index,"out/choices.jsonl").relative_to(R))
    plan={p.arm(l,m):p.schedule(l,m) for l in p.LAYOUTS for m in p.modes(l)}
    setup(name,p.PARENTS+([prev] if prev else []),p.ARMS,stage=p.STAGE,round_id="R139",
          decision=p.DOC,samples=p.LEVELS[level],k=0,level=level,audit=level!="complete",
          cache=level=="complete",reference_run=get(FROZEN/"R01.json")["run_id"],
          workers=6 if level=="smoke" else 8,
          amount=dict(smoke=100_000_000,regression=200_000_000,complete=1_500_000_000)[level],
          repeat_parent=prev,extra=CODE,assets=[ranks],cpu_parents=[index],ranks=ranks,
          schedule=plan,layouts=p.LAYOUTS,**({"retry_parent":retry} if retry else {}))


def score(name,prev):
    obj=dict(arms=p.NAMES,pairs=[list(v) for v in p.PAIRS],factorials=p.FACTORS,
             budgets={a:(192 if a in ("r69_mad","ag_random_16","P61-160510") else 0) for a in p.NAMES})
    design(obj)
    write(name+"_design",obj)
    pred=p.PARENTS+["R105",prev]
    write(name,dict(name=name,kind="score-only",program="paired.py",parents=pred,pred=pred,timing=[],
                    samples=p.LEVELS["complete"],decision=p.DOC,outputs=OUTPUTS,reserve_bytes=3_000_000_000,
                    design=f"configs/{name}_design.json",allow_extra=True,
                    code=["test_paired.py","STATS.md","depth_plan.py","stage_depth.py"]))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("level",choices=["index",*p.LEVELS,"score","effects"])
    a.add_argument("--prev")
    a.add_argument("--retry")
    a.add_argument("--score",default="S139")
    a.add_argument("--index",default="D139i")
    opts=a.parse_args()
    if opts.level=="index":
        import depth_source
        write(opts.name,depth_source.config(opts.name))
    elif opts.level=="score":
        score(opts.name,opts.prev or "R139")
    elif opts.level=="effects":
        import depth_effects
        write(opts.name,depth_effects.config(opts.name,opts.prev or "R139",opts.score))
    else:
        build(opts.name,opts.level,opts.prev,opts.retry,opts.index)
