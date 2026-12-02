import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import requests

SOURCES = [
    ("models", "Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3", ""),
    ("models", "whyisverysmart/Fourier-Qwen2.5-VL-3B-0.67", "efa34af7f4a8a63503d700e5e8595235960f8a67", ""),
    ("datasets", "lmms-lab-encoder/DocVQA", "539088ef8a8ada01ac8e2e6d4e372586748a265e", "DocVQA/validation-"),
    ("datasets", "echo840/OCRBench", "92a54bd1384387c178d5a07140a2d85e0a3d12e1", "test-"),
    ("datasets", "lmms-lab-encoder/RefCOCO", "a5dff0b3194715fda69b2d6a0d2aaafb41eaa407", "data/val-"),
]
REMOTE = "zengzx@10.10.0.39"
ROOT = "/home/zengzx/vtc-fourier-eval"


def main():
    records = []
    with TemporaryDirectory() as tmp:
        for kind, repo, rev, split in SOURCES:
            response = requests.get(f"https://huggingface.co/api/{kind}/{repo}/revision/{rev}", params={"blobs": "true"}, timeout=40)
            response.raise_for_status()
            info = response.json()
            assert info["sha"] == rev
            start = len(records)
            for item in info["siblings"]:
                name = item["rfilename"]
                if kind == "datasets":
                    if split not in name or not name.endswith(".parquet"):
                        continue
                elif "/" in name or not name.endswith((".json", ".jinja", ".txt", ".model", ".safetensors")):
                    continue
                directory = ("data" if split else "models") + "/" + repo.split("/")[-1] + "/" + rev
                url = (("datasets/" if split else "") + repo + "/resolve/" + rev + "/" + name)
                lfs = item.get("lfs", {})
                record = dict(path=directory + "/" + name, url=url, size=item["size"], sha256=lfs.get("sha256"), blob=item["blobId"])
                records.append(record)
                if not (name.endswith(".safetensors") or split):
                    r = requests.get("https://huggingface.co/" + url, timeout=60)
                    r.raise_for_status()
                    data = r.content
                    assert len(data) == record["size"]
                    assert hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == record["blob"]
                    dest = Path(tmp, record["path"])
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)
            assert len(records) > start, (repo, info["siblings"])
        output = Path(__file__).resolve().parents[1] / "configs/assets.json"
        output.write_text(json.dumps(records, indent=2)+"\n", encoding="utf-8")
        subprocess.run(["scp", "-rq", str(Path(tmp, "models")), REMOTE + ":" + ROOT + "/"], check=True)
        subprocess.run(["scp", "-q", str(output), REMOTE + ":" + ROOT + "/assets.json"], check=True)
        print(len(records), sum(x["size"] for x in records))

if __name__ == "__main__":
    main()
