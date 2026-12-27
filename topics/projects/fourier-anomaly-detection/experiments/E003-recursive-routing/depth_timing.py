"""Verification of the single conditional TA12 depth comparison, on A only."""
import math
from control import digest
import depth_plan as d
import packed_plan as p
import overlap_verify as ov
import timing_budget_evidence as full

DOC = "records/TA12.md"
LAYOUT = {"R":"r94_11", "A":"ag_random_16"}
CHOICES = [(l,x) for l in LAYOUT for x in (14,21)]
MODE = {d.arm(l,op+str(n)):(l,op+str(n),n)
        for l,n in CHOICES for op in ("stop","thin")}
READOUT = {"arm","k","selected","position_hash","score","yes","no"}
SPEC = {"priority","schedule"}


def parse(arm):
    assert arm in MODE
    return MODE[arm]


def base(arm):
    return arm if arm in p.BASE else LAYOUT[parse(arm)[0]]


def roster(n):
    assert type(n) is int and n in (14,21)
    s,t = "stop"+str(n),"thin"+str(n)
    return ["Full",d.arm("R",s),d.arm("A",t),LAYOUT["R"],
            d.arm("A",s),d.arm("R",t),LAYOUT["A"]]


def pairs(n):
    out = []
    for l,a in LAYOUT.items():
        s,t = d.arm(l,f"stop{n}"),d.arm(l,f"thin{n}")
        out.extend([[s,a],[t,a],[s,"Full"],[t,"Full"],[s,t]])
    assert len(out)==10 and {x for pair in out for x in pair}==set(roster(n))
    return out


def choice(values):
    keyed = {}
    for r in values:
        key = r["candidate"],r["reference"],r["dataset"]
        assert key not in keyed
        keyed[key] = r
    good = []
    for l,n in CHOICES:
        flags = []
        for ds in ("VisA","MVTec"):
            q = keyed[d.arm(l,f"stop{n}"),d.LAYOUTS[l],ds]
            a,b,c = [q[k]["point"] for k in ("tiny_recall","recall","fpr")]
            assert all(math.isfinite(v) for v in (a,b,c))
            flags.append(a >= -2 and b >= -2 and c <= 1)
        if all(flags):
            good.append((l,n))
    return good[0] if good else None


def check_library(arm,product,metadata):
    full.check_library(base(arm),product,metadata)


def check_setup(setup,arms):
    assert "tower" not in setup
    assert set(arms)==set(setup["library"])==set(setup["resident_bytes"])
    for a in arms:
        b = base(a)
        assert setup["library"][a]==setup["library"][b]
        assert setup["resident_bytes"][a]==setup["resident_bytes"][b]
    assert setup["execution_payload_bytes"]>=max(setup["resident_bytes"].values())>0


def check_row(row,sample,j,arm,k):
    from timing_verify import check_row as original
    assert k==192
    if arm not in p.BASE:
        l,m,_ = parse(arm)
        spec = d.schedule(l,m)
        assert spec==row["schedule"]
        k = spec["visual"]
        rank = row["priority"]
        assert len(rank)==len(set(rank))==192 and all(type(i) is int and 0<=i<576 for i in rank)
        assert row["selected"]==sorted(rank[:k])
    else:
        assert not SPEC.intersection(row)
    original(row,sample,j,arm,k)


def check_request(row,metadata,*,product,split="A"):
    assert split=="A"
    if row["arm"] in p.BASE:
        full.check_request(row,metadata,product=product,split=split)
    else:
        check_library(row["arm"],product,metadata)
        assert row["steps"]==192 and row["bank_bytes"]==metadata["tensor_bytes"]


def payload(row,exclude=()):
    return {k:v for k,v in row.items() if k not in ov.TIMING and k not in exclude}


def match_path(timed,reference,*,repeat=False,split="A"):
    assert repeat and split=="A"
    assert digest(payload(timed))==digest(payload(reference))
    if timed["arm"] in p.BASE:
        full.match_path(timed,reference,repeat=True)


def check_same(bykey,arms):
    assert bykey and arms==roster(parse(arms[1])[2])
    images = {k[0] for k in bykey}
    assert len(bykey)==len(images)*len(arms)
    text = set()
    for sid in images:
        ranks = {}
        for a in arms:
            row = bykey[sid,a]
            assert (row["arm"],row["id"])==(a,sid)
            if a in p.BASE:
                continue
            l,m,_ = parse(a)
            # Compare all non-readout fields to the actual, independently verified
            # parent request (including transfer count, route, action, bank, prompt).
            parent = bykey[sid,base(a)]
            assert digest(payload(row,READOUT|SPEC))==digest(payload(parent,READOUT))
            assert ranks.setdefault(l,row["priority"])==row["priority"]
            assert sorted(row["priority"])==parent["selected"]
            if m.startswith("stop"):
                text.add(row["position_hash"])
    assert len(text)==1


def match_quality(cfg,bykey):
    from timing_verify import match_quality as previous
    from study import select_paths
    from verify_run import readlines
    from control import R
    from depth_source import load
    assert cfg["pool"]=="latency_A"
    arms = cfg["arms"]
    check_same(bykey,arms)
    ids = {i for i,a in bykey}
    assert len(ids)==200
    original = {k:v for k,v in bykey.items() if k[1] in p.BASE}
    matched = previous(dict(cfg,arms=p.BASE,quality=p.NATIVE),original,full.match_path)
    assert matched==600
    # ID-based ranking retrieval is confined to this post-run verifier.
    from verify_run import state_for
    job = cfg["depth_job"]
    frozen = state_for(job)[1]
    src = R/frozen["config"]["ranks"]
    from control import sha
    assert sha(src)==frozen["assets"][str(src)]
    expected = load(src,ids)
    seen = set()
    for path in select_paths([job]):
        for q in readlines(path):
            sid,a = key = q["id"],q["arm"]
            if key not in bykey:
                continue
            assert key not in seen and a not in p.BASE
            seen.add(key)
            row = bykey[key]
            l,m,_ = parse(a)
            assert q["layout"]==l and q["mode"]==m and q["readout_arm"]==a
            assert q["initial_cells"]==row["selected"] and not q["selected"]
            assert expected[sid]["layouts"][l]["order"]==row["priority"]
            for k in ("id","role","sha256","arm","schedule","visual_hash","position_hash_full",
                      "position_hash","ids_hash","mask_hash","text_rows","n","grid",
                      "action","branch","yes","no","score"):
                assert q[k]==row[k],(key,k)
    assert seen==set(bykey)-set(original)
    return matched+len(seen)
