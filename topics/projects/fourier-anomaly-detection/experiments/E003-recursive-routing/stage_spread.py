"""R66. Single calibrated threshold versus original gate, and two spread estimators."""
from itertools import product
from designs import write,paired,P,M
from stage_b01 import impact
import spread_gate as sg


def main():
    cfg=sg.config()
    write("G66",cfg)
    pairs=[];facts={}
    def name(bank,bg,scale):
        return sg.DESIGN[bank,bg,scale]
    for bank in sg.BANKS:
        facts[bank+"_gate_scale"]=[name(bank,b,m) for m,b in product(sg.SCALES,sg.BACKGROUNDS)]
        for bg in sg.BACKGROUNDS:
            pairs.append((name(bank,bg,"pair"),name(bank,bg,"mad")))
        for m in sg.SCALES:
            pairs.append((name(bank,"uen",m),name(bank,"rpb",m)))
    for a,b in (("typical","whole"),("whole","full"),("typical","full")):
        for bg in sg.BACKGROUNDS:
            facts[f"{a}_{b}_{bg}_scale"]=[name(r,bg,m) for r,m in product((b,a),sg.SCALES)]
            for m in sg.SCALES:
                pairs.append((name(a,bg,m),name(b,bg,m)))
    for a in sg.ARMS:
        pairs.extend((a,b) for b in (P,M,"ag","A192","b6_p_bin","r60_uen"))
    paired("S66",["R01","G06","G22","G60","G66"],cfg["decision"],pairs,facts,amount=3_000_000_000)
    impact("S66",risk=True)


if __name__=="__main__":main()
