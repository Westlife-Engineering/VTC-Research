"""Pinned development population, paired metrics, strict manifest and artifact checks."""
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np

ROOT = Path(os.environ.get("IED_ROOT", str(Path.home() / "vtc-runs/industrial-ad-evidence/E001-budgeted-evidence")))
OUT = Path(os.environ.get("IED_OUT", "."))
P0_SHA = "ae2c09067306f3eb936d52db455f895e37c894a62f368b60299a754bed200c53"
PRODUCTS = ("bottle_cap", "usb_adaptor")
EXPAND = ("end_cap", "tape", "plastic_plug", "audiojack")
P1_SHA = "d31479a0e57fbef62bb29b88033ef97bb3680322cf69e38aab4fbb455493b750"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def product_rows(product, domain="manifest", roles=("ref", "fit", "dev"), seed="E001/42"):
    # Development-only API. Frozen confirmation uses a separate explicit cohort loader.
    assert product in PRODUCTS+EXPAND
    assert domain in {"manifest","extension","extra","visibility","trainfit"}
    assert set(roles) <= {"ref","fit","dev","extra","hidden","trainfit"}
    assert domain != "extension" or product in EXPAND
    path = ROOT / "roles" / (domain + ".jsonl")
    if domain == "manifest":
        assert product in PRODUCTS and sha(path.read_bytes()) == P0_SHA
    if domain == "extension":
        assert sha(path.read_bytes()) == P1_SHA
    if domain == "visibility":
        assert sha(path.read_bytes()) == "33094bfcf396128064c1fe5135ef897a00797b54ec39b4d01d301f3d0c8eb75a"
    if domain == "trainfit":
        assert sha(path.read_bytes()) == "e0b09fdcc0675cb75141972af6db52241799083edd3effbf43cec4b85b206581"
    if domain == "extra":
        assert sha(path.read_bytes()) == "7c89dfaf7ec3d2bbb6cef81b4c7b21d83e20ddc1d4dec3da6502ed79486c54ad"
    rows = [r for r in read_jsonl(path) if r["product"] == product and r["role"] in roles]
    assert {r["role"] for r in rows} == set(roles) and all(r.get("cohort") != "transfer" for r in rows)
    for key in ["id", "group", "rgb_sha256", "file_sha256"]:
        assert len({r[key] for r in rows}) == len(rows)
    assert all(r["camera"] == "C1" and (r["role"] not in ("ref", "fit", "cal") or not r["label"]) for r in rows)
    return {role: sorted([r for r in rows if r["role"] == role],
                         key=lambda x: sha(f"{seed}/{x['id']}".encode()) if role not in ("ref", "extra", "trainfit") else x["p0_rank"])
            for role in roles}


def paired(records, targets):
    assert len(records) == len(targets) and len({r["id"] for r in records}) == len(records)
    for r, target in zip(records, targets, strict=True):
        assert r["id"] == target["id"]
        for k in ("label", "tiny", "product", "role"):
            if k in r:
                assert r[k] == target[k]


def cutoff(normal, plus=False):
    a = np.sort(np.asarray(normal, dtype=float))
    assert len(a) and np.isfinite(a).all()
    pos = (95 * (len(a) + int(plus)) + 99) // 100
    return None if pos > len(a) else float(a[pos - 1])


def auc(scores, label):
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(label, dtype=np.int8)
    assert s.shape == y.shape and np.isfinite(s).all() and set(y) == {0, 1}
    d = s[y == 1, None] - s[y == 0]
    return float(np.mean((d > 0) + 0.5 * (d == 0)))


def metrics(scores, label, tiny, fit, base=None, plus=False):
    s, y, m = np.asarray(scores), np.asarray(label).astype(bool), np.asarray(tiny).astype(bool)
    assert (m <= y).all() and y.shape == m.shape == s.shape
    cut = cutoff(fit, plus)
    result = dict(auc=auc(s, y), cut=cut, n_cal=len(fit), n_pos=int(y.sum()), n_neg=int((~y).sum()),
                  n_tiny=int(m.sum()))
    if cut is None:
        return result, None
    b = s > cut
    result.update(cal_ties=int(np.sum(np.asarray(fit) == cut)), ties=int((s == cut).sum()),
                  tp=int((b & y).sum()), fp=int((b & ~y).sum()), micro=int((b & m).sum()))
    if base is not None:
        for name, mask in [("pos", y), ("neg", ~y), ("micro", m)]:
            result[name+"_up"] = int((mask & b & ~base).sum())
            result[name+"_down"] = int((mask & ~b & base).sum())
    return result, b


def expired():
    if time.monotonic() >= float(os.environ["IED_STOP_AT"]):
        raise SystemExit(75)


def save(name, obj):
    path = OUT / name
    path.write_text(json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n")


def parent_file(run_id, name):
    folder = ROOT / "runs" / run_id
    meta = json.loads((folder / "run.json").read_text())
    assert meta["run_id"] == run_id and meta["status"] == "passed"
    receipt = json.loads((folder / "artifacts.json").read_text())[name]
    path = folder / name
    assert path.stat().st_size == receipt["size_bytes"] and sha(path.read_bytes()) == receipt["sha256"]
    return path
