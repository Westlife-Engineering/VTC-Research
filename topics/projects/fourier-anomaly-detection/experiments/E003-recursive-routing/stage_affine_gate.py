"""R60. Relative layer scales, weights of two maxima, and global mean."""
from itertools import product
from designs import paired,write,P,M
from stage_b01 import impact
import affine_gate as af


def main():
    cfg=af.config()
    write("G60",cfg)
    axes=("ru","pe","bn")
    def name(x):
        return "r60_"+"".join(a[i] for a,i in zip(axes,x,strict=True))
    keys=list(product((0,1),repeat=3))
    assert af.ARMS==[name(x) for x in keys]
    pairs=[(a,r) for a in af.ARMS for r in
           ("b6_p_bin","e17_p_no_mean",P,M,"ag","A192","X_RO_2_FO","X_OO_8_FO")]
    faces={}
    for i in range(3):
        for x in keys:
            if x[i]:
                y=list(x);y[i]=0
                pairs.append((name(x),name(y)))
        for fixed in (0,1):
            # A toggles faster than B in paired.effects.
            a,b=[j for j in range(3) if j!=i]
            cells=[]
            for xb,xa in product((0,1),repeat=2):
                x=[0,0,0];x[i]=fixed;x[a]=xa;x[b]=xb
                cells.append(name(x))
            faces[f"{axes[a]}_{axes[b]}_fixed_{axes[i][fixed]}"]=cells
    paired("S60",["R01","G06","G17","G60"],cfg["decision"],pairs,faces,amount=3_000_000_000)
    impact("S60",risk=True)


if __name__=="__main__":main()
