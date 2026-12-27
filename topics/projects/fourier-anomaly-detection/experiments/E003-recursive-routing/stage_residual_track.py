"""R46. Pure distance and the LF weight / remapping / coverage controls."""
from residual_track import ALL,ARMS,PARENT
from control import R,sha
from configure import setup,indexed
from designs import paired,write,P,M
from stage_b01 import impact
from verify_run import state_for
import one_side

DOC="records/R46.md"
CODE=["test_residual_track.py","RESIDUAL_TRACK.md","test_residual_verify.py","residual_track_verify.py",
      "online_equivalence.py","stage_residual_track.py","farthest.py","tracks.py","TRACKS.md",
      "test_tracks.py","study.py","joint.py","joint.cpp","test_joint.py","live_cuts.py",
      "binary_gate.py","gate_replay.py","paired.py","arm_checks.py","reuse.py","one_side.py","impact.py","tables.py"]


def design():
    noc,plain,rank_only,raw_only,plain_only,raw,raw_off=ARMS
    zero="r27_zero"
    local=[(a,b) for a in ARMS for b in (PARENT,zero)]
    local.extend([(noc,plain),(rank_only,raw_only),(plain_only,raw_only),(rank_only,plain_only),
                  (raw_off,noc),(raw_off,plain),(rank_only,noc),(raw_only,raw_off),
                  (plain_only,plain),(raw_off,raw)])
    facts=dict(mapping_by_coverage=[PARENT,zero,noc,plain],
               raw_by_coverage=[PARENT,raw,noc,raw_off],
               raw_by_zero=[noc,raw_off,rank_only,raw_only],
               plain_by_zero=[noc,plain,rank_only,plain_only])
    pairs=local+[(a,b) for a in ARMS for b in (P,M,"ag","A192","uniform","b6_p_bin")]
    return pairs,local,facts


def main():
    assert sha(R/"build/joint_v1.so")==state_for("R19")[1]["assets"][str(R/"build/joint_v1.so")]
    for name,prior,part in (("R46s",None,"smoke"),("R46v","R46s","regression"),("R46","R46v",None)):
        ext={} if part else indexed()
        assets=["build/joint_v1.so","logs/track-check-02.log"]+([] if part else [ext["reuse_index"]["path"]])
        setup(name,["R01","R19","R27"]+([prior] if prior else []),ALL if part else ARMS,
              decision=DOC,round_id="R46",samples=[part] if part else None,extension="residual_track",
              extra=CODE,assets=assets,cache=not part,audit=bool(part),workers=6 if part=="smoke" else 8,
              amount=500000000 if part else 2000000000,check_arms=True,repeat_parent=prior,**ext)
    pairs,local,facts=design()
    paired("S46",["R01","G06","R19","R27","R46"],DOC,pairs,facts,amount=2700000000)
    impact("S46",risk=True)
    write("D46h",one_side.config("S46","D46h",local,"L"))


if __name__=="__main__":main()
