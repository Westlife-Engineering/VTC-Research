"""Where camera effects occur. J7 fixed decisions, descriptive, no threshold refitting."""
from collections import Counter
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .config import digest
from .inc_account import table
from .inc_camera_stats import design
from .runlog import write_json

METRICS = "D C mN mV rank first_hit first_fp batch_hit10 batch_fp10 control_hit10 control_fp10".split()


def involved(batch, camera):
    """The rejected view is the next (+1) or previous (-1) camera, cyclically."""
    assert batch in ("expand_1", "expand_2") and camera in ("C1", "C2", "C3", "C4", "C5")
    return camera in (("C1","C5") if batch=="expand_1" else ("C1","C2"))


def run(root, out):
    assert not out.exists()
    hashes = {}

    def read(folder, name, cols):
        audit = root/folder/"audit.json"
        f = root/folder/(name+".csv")
        hashes[str(audit)] = digest(audit)
        hashes[str(f)] = digest(f)
        assert json.loads(audit.read_bytes())["sha"][f.name]==hashes[str(f)]
        result = {}
        with f.open() as stream:
            for z in csv.DictReader(stream):
                key = tuple(z[c] for c in cols.split())
                assert key not in result
                result[key] = z
        return result

    raw = read("camera-policy","decisions","pair_id arm")
    geom = read("camera-qwen","geometry","pair_id role selector")
    assert geom==read("camera-ad","geometry","pair_id role selector")
    ids = sorted({k[0] for k in geom})
    assert len(ids)==360 and len(geom)==2880 and len(raw)==11520
    counts = Counter()
    units = []
    _,effects = design("J7")
    for i in ids:
        source = raw[i,"qwen.aa"]
        item = dict(pair_id=i, **{k:source[k] for k in ("batch","product","camera")})
        item["stratum"] = "involves_C1" if involved(item["batch"],item["camera"]) else "rest"
        counts[item["product"],item["stratum"]] += 1

        def calc(roles, pairs, key):
            vs = []
            for s in roles.split():
                for a,b in pairs.split():
                    z = geom[i,s,a]
                    assert all(z[k]==item[k] for k in ("batch","product","camera"))
                    vs.append(float(z[key+b]))
            return np.mean(vs)

        item.update(right=calc("visible","aa cc","coverage_shared_"),
                    wrong=calc("visible","bb dd","coverage_shared_"),
                    both=calc("visible","ab cd","coverage_shared_"),
                    same_cam=calc("visible","ac","coverage_shared_"))
        for s in ("normal","visible"):
            item[s+"_same"] = calc(s,"ac","overlap_")
            item[s+"_mismatch"] = calc(s,"ab cd","overlap_")
            item[s+"_wrong"] = calc(s,"bd","overlap_")
        for model in ("ad","qwen"):
            for factor in ("select","read","interaction","both"):
                terms = effects["all."+factor]
                for metric in METRICS:
                    item[model+"."+factor+"."+metric] = sum(
                        f*float(raw[i,model+"."+c][metric]) for c,f in terms.items())
        units.append(item)
    assert len(counts)==36 and Counter(counts.values())=={8:18,12:18}
    groups = [("all","all")]
    for field in ("batch","camera","stratum","product"):
        groups += [(field,v) for v in sorted({u[field] for u in units})]
    rows = []
    for field,v in groups:
        subset = [z for z in units if field=="all" or z[field]==v]
        row = dict(by=field,group=v,n=len(subset))
        row.update({k:np.mean([z[k] for z in subset]) for k in units[0] if k not in
                    ("pair_id","batch","product","camera","stratum")})
        rows.append(row)
    for (_,m,c,k),x in read("camera-policy","factor","n model contrast metric").items():
        key = m+"."+c.removeprefix("all.")+"."+k
        if c.startswith("all.") and key in rows[0]:
            assert abs(float(x["value"])-rows[0][key])<1e-9
    out.mkdir()
    table(out/"units.csv",units)
    table(out/"main.csv",rows)
    write_json(out/"audit.json",dict(inputs=hashes, module=digest(__file__),
               sha={f.name:digest(f) for f in out.glob("*.csv")},
               comment="C1 screen specified after J5. Descriptive rates use the locked J7 gate decisions. "
                       "Coverage is visible-only, overlap is number of 24 cells shared."))
    print(len(units),"pairs",len(rows),"strata")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
