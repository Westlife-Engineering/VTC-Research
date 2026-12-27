"""R41. Split the bin intervention by branch with matched recalibration."""
import band_partial as bp
from stage_b01 import impact
from designs import paired,write,P,M
import one_side


def main():
    l,h=bp.ARMS
    c=bp.config()
    write("G41",dict(c,reserve_bytes=600_000_000,code=c["code"]+["stage_bands.py"]))
    q=[(a,k) for a in (l,h) for k in (bp.PARENT,bp.BIN,P,M,"b6_p_bin","ag","A192","uniform")]
    q.extend([(bp.BIN,l),(bp.BIN,h),(bp.BIN,bp.PARENT),(l,h)])
    paired("S41",["R01","G06","R19","R23","G41"],c["decision"],q,
           {"bin_by_branch":[bp.PARENT,l,h,bp.BIN]},amount=1600000000)
    impact("S41",risk=True)
    for a,b in bp.SPECS.items():
        tag="D41"+b.lower()
        write(tag,one_side.config("S41",tag,[(a,bp.PARENT)],b))


if __name__=="__main__":main()
