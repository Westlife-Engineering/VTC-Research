"""D5. Direct top-two using frozen training artifacts. No language readout here."""

import argparse
import json

import numpy as np
import torch

from common import OUT, EXPAND, product_rows, paired, expired, save
from roles.data import load_rgb
from engine import Engine
from synth.edits import base_image
from synth.proposal import features, reference
from synth.deploy import heads, choose


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("product", choices=EXPAND)
    p = parser.parse_args().product
    runs = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    assert len(runs) == 2
    params = [heads(run) for run in runs]
    engine = Engine()
    bank = reference(engine, p)
    rows = product_rows(p, "extension", roles=("fit", "dev"))
    seq = rows["fit"] + rows["dev"]
    assert all(r["cohort"] == "expand" for r in seq)
    records = []
    features_by_id = []
    with (OUT / "visual.jsonl").open("x") as f:
        for i, row in enumerate(seq):
            expired()
            image = base_image(load_rgb(row))
            prep = engine.prepare(image, taps=(16,))
            feat = features(image, prep, bank)
            features_by_id.append(feat)
            values = {}
            for name, model in zip(("d3", "d4"), params):
                _, score = choose(feat, model)
                values.update({name + "." + k: v for k, v in score.items()})
            assert values["d3.direct"] == values["d4.direct"]
            obj = dict(id=row["id"], role=row["role"], product=p, values=values)
            print(json.dumps(obj, allow_nan=False), file=f, flush=True)
            records.append(obj)
            if i % 15 == 0:
                print(i + 1, len(seq))
    paired(records, seq)
    np.save(OUT / "features.npy", np.stack(features_by_id))
    save("summary.json", dict(n=len(seq), heads=list(values)))


if __name__ == "__main__":
    main()
