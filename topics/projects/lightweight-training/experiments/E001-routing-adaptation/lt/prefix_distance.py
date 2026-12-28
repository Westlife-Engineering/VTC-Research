"""R6. Edit only M-RoPE IDs of a suffix; never re-index compacted visual blocks."""
import torch

ALL=(0,1,2)
# Boundaries are in the compacted, already projected, native B4 one-shot sequence.
PLANS={
    'original': (0,()), 'global': (0,ALL), 'first': (1,ALL), 'system': (3,ALL),
    'user': (11,ALL), 'title': (14,ALL), 'gap': (16,ALL), 'reference': (18,ALL),
    'after_ref': (34,ALL), 'inspection': (41,ALL), 'after_query': (105,ALL),
    'question': (107,ALL), 'time': (16,(0,)), 'plane': (16,(1,2)),
    'height': (16,(1,)), 'width': (16,(2,)),
}
HEAD=(151644,8948,198,2610,525,264,10950,17847,13,151645,198,151644,872,198,12206,5785,510,151652)
MID=(151653,198,15474,16076,2168,510,151652)
TAIL=(151653,198)


def check_template(text,q):
    ids,_,spans,_,_=text.encode(q['prompt'],tuple(q['letters']),1)
    (s,a),(b,c),(d,e)=spans
    assert s==0 and a==18 and b-a==d-c==256 and e>d+2
    assert tuple(ids[:a].tolist())==HEAD and tuple(ids[b:c].tolist())==MID
    assert tuple(ids[d:d+2].tolist())==TAIL


def intervene(packed,policy):
    if policy not in PLANS:
        raise ValueError('unknown prefix treatment')
    x,p,o,v=packed
    assert list(map(tuple,v))==[(18,34),(41,105)] and p.shape==(3,len(x)) and len(x)>107
    start,axes=PLANS[policy]
    z=p.clone()
    if axes:
        z[list(axes),start:]+=2
    return (x,z,o,v),dict(policy=policy,start=start,axes=list(axes),delta=2 if axes else 0)
