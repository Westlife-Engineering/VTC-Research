"""R140. All translations of four regular density 1/3 patterns on the 24×24 grid."""
DOC="records/R140.md"
STAGE="phase_grid"
LEVELS={"smoke":["smoke"],"regression":["regression"],"complete":["A","calibration"]}
FAMILIES=("H","V","D","M")
NATIVE="uniform"
PARENT="r69_mad"
SIMPLE="ag_random_16"
REFS=[NATIVE,SIMPLE,PARENT,"Full","P61-160510"]
PARENTS=["R01","R03","R69"]


def arm(f,j):
    assert f in FAMILIES and j in (0,1,2)
    return NATIVE if (f,j)==("H",1) else f"g140_{f}{j}"


def fields(f):
    return [arm(f,j) for j in range(3)]


def cells(f,j):
    a,b={"H":(0,1),"V":(1,0),"D":(1,-1),"M":(1,1)}[f]
    ids=[24*y+x for y in range(24) for x in range(24) if (a*x+b*y)%3==j]
    assert len(ids)==192
    return ids


POSITIONS={arm(f,j):cells(f,j) for f in FAMILIES for j in range(3)}
ARMS=[a for a in POSITIONS if a!=NATIVE]
NAMES=ARMS+REFS
# Rotationally corresponding D0 and M2 plus the original centred H1 and V1.
CENTERS=["g140_D0","g140_M2",NATIVE,"g140_V1"]
PAIRS=[(a,b) for a in ARMS for b in REFS]
PAIRS.extend([(a,b) for a in CENTERS[:2] for b in ["g140_V1"]])
PAIRS.append(("g140_D0","g140_M2"))
assert len(ARMS)==11 and len(PAIRS)==len(set(PAIRS))
