"""OW01/02. One image per batch. Verify against pinned MF01 controls."""
import json
import sys

import torch
from PIL import Image

from common import OUT, expired, parent_file, read_jsonl, save, sha
from contrast.language import Sharded
from engine import Engine, tensor_hash
from multitask.panel import panel, rgb
from multitask.precision import recover
from multitask.vqa import Answer, template
from rankwidth.codec import ARMS, GRID, decode, distortion, encode
from scorecard import parents, read


@torch.inference_mode()
def main():
    model, part = sys.argv[1:]
    assert model in ("3B", "7B") and part in ("pilot", "rest")
    # OW02b follows the pilot localization switches with just one new readout per image.
    active = ("full", "mean", "rank") if (model, part) == ("7B", "rest") else ARMS
    roots = parents()
    anchor = roots[-1]
    mf = read(anchor)
    assert mf["panel"] == roots[0] and mf["model"] == model and mf["part"] == part
    assert mf["side"] == 392 and mf["cap"] == 8 and not mf["reference_in_prompt"]
    jobs = panel(roots[0], part, mf["sources"])
    old = read_jsonl(parent_file(anchor, "answers.jsonl"))
    e = Engine() if model == "3B" else Sharded(read(roots[1])["source"])
    reader = Answer(e)
    assert e.lock == mf["lock"] and reader.ids == mf["tokens"]
    repairs = []
    with (OUT / "answers.jsonl").open("x") as f:
        for j, (row, prev) in enumerate(zip(jobs, old, strict=True)):
            expired()
            assert row["id"] == prev["id"] and row["sha256"] == prev["image"]
            assert [q["id"] for q in row["questions"]] == prev["questions"]
            im = rgb(row).resize((392, 392), Image.Resampling.BICUBIC)
            p = e.prepare(im, 392, taps=(16,))
            repair = recover(e, p)
            if repair:
                repairs.append(dict(index=j, **repair))
            assert tensor_hash(p["visual"]) == prev["visual"]
            ts = [template(e, p, im, q["prompt"], j == 0) for q in row["questions"]]
            assert [t["template"] for t in ts] == prev["template"]
            x = p["visual"].cpu().numpy()
            code, tail = encode(x)
            arms = {}
            for arm in active:
                z = decode(arm, code[arm])
                k = len(z)
                rows = torch.from_numpy(z).to(e.device)
                ix = torch.tensor(GRID[:, 0], device=e.device) if k == 49 else torch.arange(196, device=e.device)
                digest = tensor_hash(rows)
                control = arm in ("full", "mean")
                if control:
                    assert digest == prev["arms"][arm]["content"] and ix.tolist() == prev["arms"][arm]["selected"]
                reuse = control and part == "rest" and j > 0
                if reuse:
                    pred = prev["arms"][arm]["answers"]
                else:
                    pred = reader.run(p, ts, rows, ix, arm, (0,) if not j else ())
                    if control:
                        assert pred == prev["arms"][arm]["answers"]
                payload = code[arm]
                arms[arm] = dict(k=k, content=digest, code=[sha(y.tobytes()) for y in payload],
                                 scalars=sum(y.size for y in payload), error=distortion(x, z),
                                 answers=pred, reuse=reuse)
            data = dict(id=row["id"], image=row["sha256"], questions=prev["questions"], template=prev["template"],
                        tail=tail, arms=arms)
            print(json.dumps(data, allow_nan=False, separators=(",", ":")), file=f, flush=True)
            print(model, part, j + 1, len(jobs), round(tail, 6))
    save("summary.json", dict(model=model, width=e.width, part=part, sources=mf["sources"], panel=roots[0],
                              anchor=anchor, lock=e.lock, mapping=getattr(e, "mapping", {"": 0}),
                              arms=active, n=len(jobs), questions=mf["questions"], tokens=reader.ids,
                              checks=reader.checks, calls=reader.calls, repairs=repairs, cap=8, side=392,
                              peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__ == "__main__":
    main()
