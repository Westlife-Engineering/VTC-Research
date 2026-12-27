"""R35. Dispersion, local statistics, and binary consolidation."""
from designs import paired,study,write,P,M
import diffuse_effects as d
import diffuse_replay as g
from stage_b01 import impact


DOC="records/R35.md"
CODE=["stage_diffuse.py","test_diffuse_replay.py","diffuse_replay.py","diffuse_effects.py","component_replay.py",
      "gate_replay.py","binary_inputs.py","switches.py","paired.py","impact.py","tables.py","TRACKS.md",
      "SURGERY.md","LIVE_CUTS.md"]


def design():
    pairs=list(d.comparisons())
    for arm,(h,m) in g.SPECS.items():
        if arm in g.ARMS:
            pairs.extend((arm,ref) for ref in (g.name(h,"absorb"),P,M,"ag","A192"))
        if m=="low":
            pairs.append((arm,g.name(h,"plain")))
        if h=="j":
            pairs.append((arm,g.name("ub",m)))
    facts={}
    for m in g.MODES[1:]:
        facts["side_"+m]=[g.name(h,side) for h in g.HIGH for side in ("local",m)]
    return pairs,facts


def main():
    study("G35",g.PRED,DOC,"diffuse_replay.py",CODE,outputs=g.cr.OUT,kind="replay",
          amount=800_000_000,arms=g.ARMS)
    paired("S35",["R01",*d.TARGETS],DOC,*design())
    impact("S35")
    write("D35",dict(name="D35",kind="analysis",program="diffuse_effects.py",decision=DOC,
          parents=d.PARENTS,pred=d.TARGETS,samples=["A","calibration"],code=CODE,
          reserve_bytes=150_000_000,outputs=d.OUTPUTS))


if __name__=="__main__":main()
