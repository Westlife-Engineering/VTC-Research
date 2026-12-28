"""Re-extract selected A2 panels from registered paired, interaction and prior scores."""
import argparse
from collections import defaultdict
import csv
from io import StringIO
from pathlib import Path

from .locks import digest
from .records import EXP, REGISTER, labels, read


def gather(tag,filename,panel):
    d=labels(f"S{panel}-A2{tag}")[0]
    file=d/"score"/f"{filename}.csv"
    assert read(REGISTER/(d.name+".json"))["evidence"][0]["sha256"]==digest(d/"evidence.json")
    assert read(d/"evidence.json")["score/"+file.name]["sha256"]==digest(file)
    with file.open() as f:
        for r in csv.DictReader(f):
            yield dict(score_run=d.name,panel="dev"+str(panel),**r)


def tables():
    out=defaultdict(list)
    for panel in (1,2):
        for name,output in [("paired","exposure_prior"),("matched","exposure_pairs")]:
            for r in gather("crossPriors",name,panel):
                if r["route"]!="wide" or r["field"] not in ("type","loc","joint"):
                    continue
                if name=="paired" and (r["pair"] not in ("fresh","fresh2","schedule","trained") or
                      r["subset"] not in ("all","prior_00","prior_01","prior_11","prior_10","joint_never","seen_never")):
                    continue
                out[output].append(r)
        for tag,prefix in (("matched","exposure"),("savings","exposure_savings")):
            for name in ("paired","interaction"):
                output=prefix+"_interaction" if name=="interaction" else (
                    prefix+"_matched" if tag=="matched" else prefix)
                for r in gather(tag,name,panel):
                    if tag=="matched" and name=="paired" and "_to_" in r["pair"]:
                        continue
                    if ((r["mode"]=="first" and r["subset"]=="visible" and
                          r["field"] in ("vis","type","loc","type_loc","singles") and r["metric"]=="accuracy") or
                        (r["mode"]=="constrained" and r["subset"]=="visible" and r["metric"]=="specific_top1"
                         and r["field"] in ("type","loc","type_loc")) or
                        (r["mode"]=="margin" and r["subset"]=="visible_vs_both" and r["metric"]=="auroc") or
                        (r["mode"]=="first" and r["subset"] in ("normal","invisible") and r["metric"]=="alarm")):
                        out[output].append(r)
    assert len(out)==6
    return out


def extract(outdir):
    for key,rows in tables().items():
        assert rows and len(set(r["score_run"] for r in rows))==2
        f=StringIO()
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        target=outdir/(key+".csv")
        data=f.getvalue().encode()
        if target.exists():
            assert target.read_bytes()==data, target
        else:
            with target.open("xb") as stream:
                stream.write(data)
        print(key,len(rows),digest(target))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=EXP/"results")
    extract(cli.parse_args().out)

