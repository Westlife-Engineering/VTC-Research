"""Verify model weight maps, split footprints, and Arrow metadata on CPU."""
import json
from pathlib import Path
import pyarrow.parquet as pq
from safetensors import safe_open

root = Path("/home/zengzx/vtc-fourier-eval")
report = {"models": {}, "splits": {}}
for index in sorted(root.glob("models/*/*/model.safetensors.index.json")):
    mapping = json.loads(index.read_text())["weight_map"]
    for shard in sorted(set(mapping.values())):
        expected = {k for k,v in mapping.items() if v == shard}
        with safe_open(str(index.parent/shard), framework="pt", device="cpu") as f:
            assert set(f.keys()) == expected, shard
    report["models"][str(index.parent.relative_to(root))] = len(mapping)
for directory in sorted((root/"data").iterdir()):
    parts = sorted(directory.rglob("*.parquet"))
    assert parts
    items = {p.name:pq.ParquetFile(p).metadata.num_rows for p in parts}
    report["splits"][directory.name] = {"files":items,"rows":sum(items.values()),"columns":pq.ParquetFile(parts[0]).schema_arrow.names}
assert len(report["models"]) == 2 and len(report["splits"]) == 3
print(json.dumps(report,indent=2))
