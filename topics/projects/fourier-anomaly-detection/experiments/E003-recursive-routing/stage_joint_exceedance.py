"""G53. Two layers at one or two common positions, with position-free controls."""
from designs import paired,write,P,M
from stage_b01 import impact
import joint_exceedance as je


def main():
    cfg=je.config()
    write("G53",cfg)
    pairs=[(a,r) for a in je.ARMS for r in
           ("b6_p_bin","e17_p_no_mean","e17_p_second",P,M,"ag","A192","X_RO_2_FO","X_OO_8_FO")]
    l1,l2,a1,a2=je.ARMS
    pairs.extend([(l1,a1),(l2,a2),(l2,l1),(a2,a1),(l2,a1),(l1,a2)])
    paired("S53",["R01","G06","G17","G53"],cfg["decision"],pairs,dict(coincident_repeat=[a1,l1,a2,l2]))
    impact("S53",risk=True)


if __name__=="__main__":main()
