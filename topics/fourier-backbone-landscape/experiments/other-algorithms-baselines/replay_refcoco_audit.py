"""Re-score gpu39's accepted RefCOCO answers on the verified UNC validation split."""

import argparse
import hashlib
import json
import math
from pathlib import Path


# Multiset of (ann_id as string, unmodified expression) in the public UNC val
# annotation snapshot jxu124/refcoco@9fba8200c5326e996f789191f095bd464ef1d09e.
UNC_SHA = "03e4249cbdc63ecff7961bfed4a6789963322bea6649eb9c10fbf696d8280508"
ARMS = ("vanilla", "f144", "mqt", "tokenpacker", "visionzip", "cdpruner")
METRICS = ("IoU", "ACC@0.1", "ACC@0.3", "ACC@0.5", "ACC@0.7", "ACC@0.9", "Center_ACC")


def metrics(gt, pred):
    left, top, right, bottom = pred
    x1, y1, x2, y2 = gt
    inter = max(0, min(x2, right) - max(x1, left)) * max(0, min(y2, bottom) - max(y1, top))
    union = (right - left) * (bottom - top) + (x2 - x1) * (y2 - y1) - inter
    iou = inter / union
    center_hit = x1 <= (left + right) / 2 <= x2 and y1 <= (top + bottom) / 2 <= y2
    return (iou, *(iou >= t for t in (0.1, 0.3, 0.5, 0.7, 0.9)), center_hit)


def replay(arm):
    scores = {s: [0.0] * len(METRICS) for s in ("all_native", "unc_native", "unc_unpadded")}
    identities = []
    for key, block in sorted(arm["chunks"].items()):
        folder = Path(block["path"])
        with (folder / "trace.jsonl").open() as stream:
            sizes = {row["doc_id"]: row["size"] for row in map(json.loads, stream)}
        sample_file, = folder.glob("*_samples_*.jsonl")
        seen = set()
        with sample_file.open() as stream:
            for row in map(json.loads, stream):
                idx = row["doc_id"]
                if idx in seen:
                    raise ValueError(f"Duplicate sample {key}/{idx}")
                seen.add(idx)
                data = row["refcoco_IoU"]
                box, pred = data["bbox"], data["pred"]
                native = metrics(box, pred)
                scores["all_native"] = [a + b for a, b in zip(scores["all_native"], native)]
                if int(key) > 15 or (int(key) == 15 and idx >= 205):
                    continue
                identities.append((str(data["ann_id"]), data["answer"]))
                width, height = sizes[idx]
                side = max(width, height)
                offset_x, offset_y = (side - width) // 2, (side - height) // 2
                original = [
                    (pred[0] * side - offset_x) / width, (pred[1] * side - offset_y) / height,
                    (pred[2] * side - offset_x) / width, (pred[3] * side - offset_y) / height,
                ]
                for name, values in (("unc_native", native), ("unc_unpadded", metrics(box, original))):
                    scores[name] = [a + b for a, b in zip(scores[name], values)]
        if seen != set(range(block["n"])) or seen != sizes.keys():
            raise ValueError(f"Missing or misaligned records in {folder}")
    payload = json.dumps(sorted(identities), ensure_ascii=True, separators=(",", ":")).encode()
    if len(identities) != 10834 or hashlib.sha256(payload).hexdigest() != UNC_SHA:
        raise ValueError("UNC membership differs from the verified public annotations")
    if arm["n"] != 25080 or len(arm["chunks"]) != 36:
        raise ValueError("Unexpected source split")
    for metric, total in zip(METRICS, scores["all_native"]):
        if not math.isclose(total / arm["n"], arm["scores"][metric], abs_tol=1e-12):
            raise ValueError(f"Native score disagrees with the acceptance record for {metric}")
    return {name: dict(zip(METRICS, (round(100 * v / (25080 if name == "all_native" else 10834), 4)
                                      for v in values))) for name, values in scores.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("acceptance", type=Path, nargs="?",
                        default=Path.home() / "vtc-runs/other-algorithms-baselines/acceptance/refcoco/refcoco.json")
    arms = json.loads(parser.parse_args().acceptance.read_text())["arms"]
    print(json.dumps({name: replay(arms[name]) for name in ARMS}, indent=2))
