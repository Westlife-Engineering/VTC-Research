"""Build disposable shape/gradient fixtures from the named cached RefCOCO shard."""
import argparse
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = next(pq.ParquetFile(args.shard).iter_batches(batch_size=8)).to_pylist()
    items = []
    for i, row in enumerate(rows):
        image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        name = f"{i}.png"
        image.save(args.out / name)
        items.append({"id": f"prescreen-{i}", "source_id": row["question_id"], "image": name,
                      "conversations": [{"from": "human", "value": "<image>\n" + row["question"]},
                                        {"from": "gpt", "value": row["answer"][0]}]})
    Image.open(args.out / "0.png").resize((1344, 1344)).save(args.out / "cap.png")
    fat = dict(items[0], id="prescreen-cap", image="cap.png")
    pair = dict(fat, id="prescreen-pair", image=["cap.png", "1.png"],
                conversations=[{"from": "human", "value": "<image>\n<image>\nDescribe the marked region in the first image."},
                               items[0]["conversations"][1]])
    text = dict(items[0], id="prescreen-text", image=[],
                conversations=[{"from": "human", "value": "Write the word bowl."},
                               {"from": "gpt", "value": "bowl"}])
    for name, examples in (("stress", [fat, pair]), ("mixed", [fat, pair, text, *items])):
        with (args.out / (name + ".jsonl")).open("w") as output:
            for i in range(640):
                row = examples[i % len(examples)]
                print(json.dumps(dict(row, id=f"{row['id']}-{i}")), file=output)


if __name__ == "__main__":
    main()
