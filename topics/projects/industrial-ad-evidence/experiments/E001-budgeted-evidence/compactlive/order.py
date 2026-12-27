"""D44d. Within-product balanced sequential requests with two RGB reuse regimes."""
from contrast.score import P


def sequence(dev,keys,p):
    n=len(dev)
    m=len(keys)
    assert m==7 and n>=2*m
    offset=P.index(p)
    def blocks(regime):
        for j in range(n):
            r=(j+offset)%m
            for slot,t in enumerate((0,1,6,2,5,3,4)):
                a=(t+r)%m
                i=(j+(a*n//m if regime=="shift" else 0))%n
                yield keys[a],i,j,slot
    warm=list(blocks("same"))[:70]
    which=["shift","same"] if offset%2 else ["same","shift"]
    frames=[("warm",warm)]
    for name in which:
        frames.append((name+".forward",list(blocks(name))))
    for name in reversed(which):
        frames.append((name+".reverse",list(reversed(list(blocks(name))))))
    prev=None
    last={}
    seq=0
    for phase,frame in frames:
        for rank,(k,i,row,col) in enumerate(frame):
            marker=dict(seq=seq,frame=row,position=(6-col if phase.endswith("reverse") else col),
                        previous=None if prev is None else prev[0],
                        following=frame[rank+1][0] if rank+1<len(frame) else None,
                        same_image=prev is not None and prev[1]==i,
                        revisit=None if i not in last else seq-last[i])
            yield phase,k,i,marker
            prev=k,i
            last[i]=seq
            seq+=1
