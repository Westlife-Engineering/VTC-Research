"""A2/A3. Count actual supervised inputs, packed lengths and work from the matched training ledger."""
import csv
import gzip
from io import StringIO
import json

import numpy as np
from tokenizers import Tokenizer

from .records import EXP, ROOT, labels, digest, read
from . import specialization as spec


def rows():
    files = []
    path = ROOT/"manifests"/(spec.PANEL+".jsonl")
    panel,_,_ = spec.load_manifest(path,spec.FIELDS,files,1)
    assert files[-1]["sha256"]==spec.LOCKS[spec.PANEL] and len(panel)==3072
    assert digest(spec.fo.TOKENIZER)==read(ROOT/"provenance/model.json")["files"][str(spec.fo.TOKENIZER)][0]
    tok = Tokenizer.from_file(str(spec.fo.TOKENIZER))
    plan,locks = spec.jobs(),{}
    for k in spec.BUDGETS:
        for train in spec.TRAIN:
            name = "A2-"+spec.A2[k,train] if (k,train) in spec.A2 else f"A3-{k}-{train}"
            trial, = labels(name)
            card = spec.train_run(trial,k,train,panel,tok,plan,locks)
            stats = read(trial/"result.json")
            updates = [json.loads(v) for v in (trial/"updates.jsonl").read_bytes().splitlines()]
            with gzip.open(trial/"inputs.jsonl.gz","rt") as f:
                ce = np.asarray([json.loads(row)["ce"] for row in f])
            assert ce.shape==(3072,3) and np.isfinite(ce).all()
            assert abs(float(ce.mean())-stats["mean_ce"])<1e-5
            row = dict(label=name,run=trial.name,kq=k,kr=16,train=train,steps=len(updates),
                       images=3072,questions=ce.size,raw_input_tokens=card["packed_total"],
                       visual_tokens=(k+16)*ce.size,unique_lengths=len(card["lengths"]),
                       step_s_median=float(np.median([u["seconds"] for u in updates])),
                       optimizer_s=card["optimizer_s"],wall_s=card["wall_s"],peak_bytes=stats["peak_bytes"],
                       model=card["weights"],stream_sha256=card["hashes"]["stream.json"])
            # The loss is measured before each update, not at the final checkpoint.
            for j, part in enumerate(np.split(ce,4),1):
                for metric,value in zip(spec.FIELDS[:3],part.mean(0)):
                    row[f"q{j}_{metric}_ce"] = round(float(value),8)
            yield row


def main():
    data = list(rows())
    assert len(data)==12 and len(set(v["model"] for v in data))==12
    assert len(set(v["raw_input_tokens"]-v["visual_tokens"] for v in data))==1
    stream = StringIO()
    w = csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(data)
    path = EXP/"results/specialization_cost.csv"
    if path.exists():
        assert path.read_bytes()==stream.getvalue().encode()
    else:
        with path.open("x") as f:
            f.write(stream.getvalue())
    print(len(data),digest(path))


if __name__=="__main__":
    main()
