"""R80. Cross gate banks with action banks, then decompose the action into A and the LF center."""
from configure import setup, indexed
from control import E, R, get, sha
from designs import P, M, paired, write
from stage_b01 import impact
from stage_codes import CODE as PREVIOUS
from study import path_for
from verify_run import state_for
from shared_codes import PARENT, ANCHOR, ALL, ARMS, ACTION, GATE, BOTH, A_ONLY
import one_side


def main():
    doc="records/R80.md"
    code=sorted(set([*PREVIOUS,"code_router.py","support.py","shared_code_verify.py","test_shared_codes.py",
                     "SHARED_CODES.md","stage_shared_codes.py"]))
    assert all((E/x).is_file() for x in code)
    joint=R/"build/joint_v1.so"
    assert sha(joint)==state_for("R79")[1]["assets"][str(joint)]
    base=["build/joint_v1.so","logs/shared-code-01.log",str(path_for("D79","out/orders.json").relative_to(R))]
    for name,prev,part in (("R80s",None,"smoke"),("R80v","R80s","regression"),("R80","R80v",None)):
        opts={} if part else indexed()
        opts["cpu_parents"]=["D79",*opts.get("cpu_parents",[])]
        assets=base+([] if part else [opts["reuse_index"]["path"]])
        setup(name,["R01","R12","R19","R79"]+([prev] if prev else []),ALL if part else ARMS,
              decision=doc,round_id="R80",samples=[part] if part else None,extension="shared_codes",
              extra=code,assets=assets,cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500_000_000 if part else 2_500_000_000,check_arms=True,repeat_parent=prev,**opts)
    pairs=[(a,b) for a in ARMS for b in (PARENT,ANCHOR,P,M,"ag","A192","b6_p_bin")]
    pairs.extend([(BOTH,GATE),(BOTH,ACTION),(ACTION,A_ONLY),(GATE,ACTION),(BOTH,A_ONLY),(A_ONLY,ANCHOR)])
    paired("S80",["R01","G06","R19","R79","R80"],doc,pairs,
           {"action_gate":[PARENT,ACTION,GATE,BOTH],"a_center":[PARENT,A_ONLY,ANCHOR,ACTION]},
           amount=3_000_000_000)
    impact("S80",risk=True)


if __name__=="__main__":
    main()
