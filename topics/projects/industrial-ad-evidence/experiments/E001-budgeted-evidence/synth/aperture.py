"""D4b. Matched L2 nuisance width sweep, only RGB head choices are evaluated."""

import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common import OUT, parent_file, save
from roles.data import load_rgb
from synth.edits import base_image
from synth.proposal import edit_at, population
from synth.train import network

WIDTHS = (1.0, 0.8, 0.6, 0.5)


def crop_light(base, light, edit, scale):
    x, y = edit["xy"]
    win = np.s_[y - 16 : y + 17, x - 16 : x + 17, :]
    tile = np.asarray(base)[win].astype(float)
    goal = np.linalg.norm(np.asarray(light)[win] - tile)
    angle = edit["angle"]
    yy, xx = np.mgrid[-16:17, -16:17]
    u, v = xx * np.cos(angle) + yy * np.sin(angle), yy * np.cos(angle) - xx * np.sin(angle)
    field = np.exp(-0.5 * ((u / (5 * scale)) ** 2 + (v / (4 * scale)) ** 2))
    lo, hi = 0.0, 255.0
    for _ in range(16):
        amp = (lo + hi) / 2
        pix = (tile + edit["polarity"] * amp * field[..., None]).round().clip(0, 255)
        norm = np.linalg.norm(pix - tile)
        if norm > goal:
            hi = amp
        else:
            lo = amp
    if abs(norm / goal - 1) > 0.02:
        return None
    arr = np.asarray(base).copy()
    arr[win] = pix
    return Image.fromarray(arr)


def rgb(image):
    g = torch.tensor(np.asarray(image).copy()).float().mean(-1) / 255
    cells = g.view(24, 28, 24, 28).transpose(1, 2).reshape(576, 28, 28)
    hd = torch.diff(cells, dim=2).abs()
    vd = torch.diff(cells, dim=1).abs()
    raw = torch.stack(
        [
            cells.mean((1, 2)),
            cells.std((1, 2)),
            hd.mean((1, 2)),
            vd.mean((1, 2)),
            hd.amax((1, 2)),
            vd.amax((1, 2)),
        ],
        -1,
    )
    pool = F.avg_pool2d(raw.T.reshape(1, 6, 24, 24), 3, 1, 1, count_include_pad=False)
    return torch.cat([raw, raw - pool.flatten(2)[0].T], -1)


@torch.inference_mode()
def main():
    (run,) = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    meta = json.loads(parent_file(run, "settings.json").read_text())
    assert meta["features"] == "rgb"
    mask = torch.tensor(meta["mask"])
    mu = torch.tensor(meta["mu"])[mask]
    sigma = torch.tensor(meta["sigma"])[mask]
    nets = {}
    old = {}
    for arm in meta["arms"]:
        m = network()
        m.load_state_dict(torch.load(parent_file(run, arm + "-best.pt"), weights_only=False)["net"])
        m[0].weight = torch.nn.Parameter(m[0].weight[:, mask], requires_grad=False)
        nets[arm] = m.eval()
        old[arm] = np.load(parent_file(run, arm + "-preds.npy"))
    raw = []
    for row in population():
        if row["part"] != "test":
            continue
        base = base_image(load_rgb(row))
        for t in range(12):
            (base, defect, light), edit = edit_at(row, base, t)
            lamps = [crop_light(base, light, edit, w) for w in WIDTHS]
            if any(v is None for v in lamps):
                continue
            x = torch.stack([rgb(im)[edit["candidates"]] for im in [defect, light] + lamps])
            x = (x - mu) / sigma
            active = {}
            idx = meta["ids"].index([row["id"], t])
            for arm, model in nets.items():
                outputs = model(x).squeeze(-1)
                pred = outputs[:, 1] > outputs[:, 0]
                assert np.array_equal(pred[:2].numpy(), old[arm][idx, 1:] > 0)
                active[arm] = (pred.long() == edit["edited"]).tolist()
            raw.append(dict(id=row["id"], t=t, source=edit["norm"], chosen=active))
    save("chosen.json", raw)
    summary = {}
    for arm in nets:
        stat = np.array([r["chosen"][arm] for r in raw]).sum(0).tolist()
        print(arm, len(raw), stat)
        summary[arm] = stat
    save("summary.json", dict(n=len(raw), widths=WIDTHS, counts=summary))


if __name__ == "__main__":
    main()
