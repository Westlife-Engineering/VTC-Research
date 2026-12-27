"""R139. Only time along the LM axis and initial visual breadth change."""
DOC="records/R139.md"
STAGE="depth"
LEVELS={"smoke":["smoke"],"regression":["regression"],"complete":["A","calibration"]}
DEPTHS=(7,14,21)
LAYOUTS={"R":"r69_mad","A":"ag_random_16","F":"Full"}
SOURCE={"R":"R69","A":"R03","F":"R01"}
PARENTS=["R01","R69","R03"]
REPLAY="m105_none"
EXTRA=["P61-160510",REPLAY]


def modes(layout):
    assert layout in LAYOUTS
    return [f"stop{d}" for d in DEPTHS]+([] if layout=="F" else [f"thin{d}" for d in DEPTHS])


def arm(layout,mode):
    assert mode in modes(layout)
    return f"z139_{layout}_{mode}"


def schedule(layout,mode):
    assert mode in modes(layout)
    d=int(mode[4:])
    stop=mode.startswith("stop")
    k=(576 if layout=="F" else 192) if stop else 192*d//28
    cut=d if stop else 28
    return dict(visual=k, cut=cut, projected=37 if stop else k+37,
                visual_layer_rows=k*cut,lm_layer_rows=k*cut+28*37,
                lm_dense_pairs=(k+37)**2*cut+37**2*(28-cut))


ARMS=[arm(l,m) for l in LAYOUTS for m in modes(l)]
NAMES=ARMS+list(LAYOUTS.values())+EXTRA
PAIRS=[(arm(l,m),ref) for l,ref in LAYOUTS.items() for m in modes(l)]
for l in ("R","A"):
    PAIRS.extend((arm(l,f"stop{d}"),arm(l,f"thin{d}")) for d in DEPTHS)
    PAIRS.extend((arm(l,m),ref) for m in modes(l)
                 for ref in ["P61-160510","Full",LAYOUTS["A" if l=="R" else "R"]])
for d in DEPTHS:
    PAIRS.extend([(arm("F",f"stop{d}"),REPLAY),
                  (arm("R",f"stop{d}"),arm("A",f"stop{d}")),
                  (arm("R",f"thin{d}"),arm("A",f"thin{d}"))])
    for l in ("R","A"):
        for m in (f"stop{d}",f"thin{d}"):
            PAIRS.append((arm(l,m),arm("F","stop7")))
for l in LAYOUTS:
    PAIRS.extend([(arm(l,"stop14"),arm(l,"stop7")),(arm(l,"stop21"),arm(l,"stop14"))])
PAIRS=list(dict.fromkeys(PAIRS))
FACTORS={f"timing_{d}":[arm(l,f"{m}{d}") for l in ("A","R") for m in ("thin","stop")] for d in DEPTHS}
assert len(ARMS)==15 and len(set(NAMES))==20
