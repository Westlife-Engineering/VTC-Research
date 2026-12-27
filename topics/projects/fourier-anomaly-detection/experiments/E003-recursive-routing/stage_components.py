"""R34 matched deletion paths. Reuse only identical physical readouts."""
import component_replay as cr
from designs import study,paired,P,M
from stage_b01 import impact


def comparisons():
    pairs=[]
    facts={}
    for k in cr.g.PARENTS:
        cells=cr.cells(k)
        for mode,arm in cells.items():
            for i,bit in enumerate(mode):
                if bit=="1":
                    pairs.append((arm,cells[mode[:i]+"0"+mode[i+1:]]))
            for ref in (cells["000"],P,M):
                if ref!=arm and mode in cr.NEW:
                    pairs.append((arm,ref))
        for i,title in ((2,"low_cover_schedule"),(1,"low_high_cover")):
            for fixed in "01":
                keys=[x[:i]+fixed+x[i:] for x in ("00","10","01","11")]
                facts[f"{k}_{title}_at_{fixed}"]=[cells[key] for key in keys]
        pairs.extend([(f"b6_{k}_bin",cells["111"]),(cells["111"],cells["101"])])
    return pairs,facts


def build():
    doc="records/R34.md"
    study("G34",cr.PRED,doc,"component_replay.py",
          ["binary_inputs.py","gate_replay.py","switches.py","paired.py","surgery.py","tracks.py",
           "SURGERY.md","TRACKS.md","test_component_replay.py","stage_components.py"],
          outputs=cr.OUT,kind="replay",amount=900_000_000,arms=cr.ARMS)
    paired("S34",[*cr.PRED,"G34"],doc,*comparisons())
    impact("S34")


if __name__=="__main__":build()
