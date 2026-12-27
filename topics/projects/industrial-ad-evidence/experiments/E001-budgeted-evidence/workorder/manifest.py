"""Q12a. Materialize the actual 5 x 2 x 2 language controls from the frozen MG01 generator."""
import json
import os
from pathlib import Path

from common import OUT,parent_file,save,sha
from scorecard import parents,read
from workorder.gold import TEMPLATES,order


HISTORICAL = "20261227T061649Z-gpu39-fda613ea67494974859e4c737fb642ed"
GENERATOR = "acecfe25d2cc763e890e65b7af208c95c42a57b39c5862047f9717f64928b1d3"


def examples():
    assert sha(Path(__file__).with_name("gold.py").read_bytes())==GENERATOR
    return [dict(note=i,inspect=work,swap=swap,prompt=order(work,swap,note))
            for i,note in enumerate(TEMPLATES) for work in range(2) for swap in range(2)]


def main():
    assert parents()[0]==HISTORICAL
    path = parent_file(HISTORICAL,"summary.json")
    assert path==Path(os.environ["IED_MANIFEST"])
    assert sha(path.read_bytes())=="7fb72c3155ce4f08194f3b09588b59c98a41aa12fd7eefa9a9c275ba544b7efd"
    assert sha((path.parent/"source/workorder/gold.py").read_bytes())==GENERATOR
    assert tuple(read(HISTORICAL)["notes"])==TEMPLATES
    items = examples()
    assert len({r["prompt"] for r in items})==len(items)==20
    p = OUT/"prompts.jsonl"
    with p.open("x") as f:
        for r in items:
            print(json.dumps(r,sort_keys=True),file=f)
    save("summary.json",dict(inputs=parents(),source=GENERATOR,questions=len(items),sha=sha(p.read_bytes())))


if __name__=="__main__":
    main()
