"""Anonymous synthetic-grid tests for CPU packets. No external inputs."""

import hashlib
import zlib

import numpy as np
import pytest

from postmap import blind
from postmap.operators import SPECS, transform
from signalops.audit import axes, replay_packet
from signalops.pixels import sealed_predictions
from signalops.provenance import read, sha, write
from signalops.windows import AREAS, cpu_select


def _uid(index):
    return f"{index:064x}"


@pytest.mark.parametrize("kind", ["flat", "steps", "noise", "ties"])
def test_exact_selection_and_integrals(kind):
    uid = _uid(1)
    rng = np.random.default_rng(73)
    a = rng.random((43, 77), dtype=np.float32)
    if kind == "flat":
        a.fill(.5)
    elif kind == "steps":
        a = np.floor(4*a)
    elif kind == "ties":
        a.fill(.25)
        a[2:4, 1:5] = 1
        a[17:21, 12:22] = .75
    rec, packet = blind._select(a, uid)
    assert rec["windows"] == cpu_select(a, uid, AREAS)
    assert rec["empty"] is (kind == "flat")
    threshold = sorted(a.ravel(), reverse=True)[(a.size-1)//100]
    assert packet.dtype == np.dtype("<i4")
    assert packet[:4].tolist() == [int((a > threshold).sum()), int((a == threshold).sum()),
                                   int(kind == "flat"), 0]
    # Rebuild the independent candidate lattice. Also verify unsuccessful
    # candidates, which a comparison of the two winning windows cannot cover.
    cursor = 4
    for area, _ in AREAS:
        xs, ys, side, _ = axes(a.shape[1], a.shape[0], area)
        expected = []
        for x, y in zip(xs, ys):
            square = a[y:y+side, x:x+side]
            expected.extend((np.count_nonzero(square > threshold), np.count_nonzero(square == threshold)))
        np.testing.assert_array_equal(packet[cursor:cursor+len(expected)], expected)
        cursor += len(expected)
    assert cursor == len(packet)


def _case(tmp_path, monkeypatch, arm="N"):
    monkeypatch.setattr(blind, "ROOT", tmp_path)
    directory = tmp_path / "packet"
    directory.mkdir()
    folder = tmp_path / "grids" / arm
    folder.mkdir(parents=True)
    w, h = 63, 41
    meta = blind.geometry(w, h, arm)
    valid = meta.valid_fractions(14) > 0
    values = np.arange(valid.size, dtype=np.float32).reshape(valid.shape) % 256 / 512
    values.flat[:3] = [1.75, 1.5, 1.25]
    values[~valid] = 2
    inputs = [np.flipud(values).copy(), np.zeros_like(values), values]
    keys = []
    for i, a in enumerate(inputs):
        uid = _uid(i+1)
        path = folder / (uid + ".npy")
        np.save(path, a, allow_pickle=False)
        keys.append(dict(uid=uid, effective=sha(path)))
    req = dict(protocol="synthetic-1", op="Raw", arm=arm, native=[w, h],
               size=list(valid.shape[::-1]), methods=list(SPECS), reference=[dict(uid=_uid(0))],
               support=keys[:1], queries=keys[1:])
    write(directory / "request.json", req)
    return directory, req, meta, valid, inputs


@pytest.mark.parametrize("arm", ["N", "M"])
def test_sealed_grid_packet_scores_hashes_and_independent_replay(tmp_path, monkeypatch, arm):
    folder, req, meta, valid, inputs = _case(tmp_path, monkeypatch, arm)
    seal = blind.quality(folder)
    assert seal == read(folder / "seal.json")
    assert seal["reference"]["uids"] == [_uid(0)] and seal["device"] == "cpu"
    assert seal["queries"] == 2 and seal["support"] == 1
    assert set(seal["files"]) == {"request.json", "pred.jsonl", "grid.z", _uid(2)+".npz", _uid(3)+".npz"}
    actual_req, rows = sealed_predictions(folder)
    assert actual_req == req and len(rows) == 3
    assert rows[0].keys() == {"uid", "effective", "scores", "failed", "meta"}
    assert not (folder / (_uid(1)+".npz")).exists()
    stats = replay_packet(folder)
    assert stats["window_pairs"] == 2 * len(SPECS) * len(AREAS)
    assert stats["tied_pairs"] >= len(SPECS) * len(AREAS)
    assert stats["grid_candidates"] > stats["window_pairs"]
    raw_packet = (folder / "grid.z").read_bytes()
    n = int(valid.sum())
    if arm == "M":
        assert n > 1000  # exercises ceil(n/1000) > 1 and a different cutoff from E001
    else:
        assert not valid.all() and np.any((meta.valid_fractions(14) > 0) & (meta.valid_fractions(14) < 1))
    quota = (n + 999) // 1000
    for i, (a, row) in enumerate(zip(inputs, rows)):
        maps, diagnostics = transform(a, valid)
        assert row["meta"]["diagnostics"] == diagnostics
        assert row["meta"]["solver_ms"] >= 0
        for name, response in maps.items():
            value = np.sort(response[valid].astype(np.float64))[-quota:].mean()
            actual = row["methods"][name]["score"] if i else row["scores"][name]
            assert actual == pytest.approx(value, rel=2e-7)
        if i == 0:
            continue
        with np.load(folder / (row["uid"]+".npz"), allow_pickle=False) as bundle:
            assert set(bundle.files) == set(SPECS) == set(row["meta"]["native_hashes"])
            for name in SPECS:
                saved = bundle[name]
                np.testing.assert_array_equal(saved, maps[name])
                assert saved.dtype == np.float32 and saved.shape == valid.shape
                assert not saved[~valid].any()
                item = row["methods"][name]
                native = blind.restore(saved, meta).clip(0, 2)
                assert item["map_sha256"] == hashlib.sha256(saved.tobytes()).hexdigest()
                assert row["meta"]["native_hashes"][name] == hashlib.sha256(native.tobytes()).hexdigest()
                assert item["windows"] == cpu_select(native, row["uid"], AREAS)
                assert item["empty"] == (native.max() == native.min())
                start, size = item["integrals"]
                packet = np.frombuffer(zlib.decompress(raw_packet[start:start+size]), dtype="<i4")
                assert packet[2] == item["empty"]
    with pytest.raises(FileExistsError):
        blind.quality(folder)
    with (folder / (_uid(2)+".npz")).open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(ValueError, match="fingerprint"):
        sealed_predictions(folder)


@pytest.mark.parametrize("error", ["uid", "extra_key", "extra_field", "duplicate", "methods", "arm", "size"])
def test_invalid_request_rejected_before_output(tmp_path, monkeypatch, error):
    folder, req, _, _, _ = _case(tmp_path, monkeypatch)
    key = req["queries"][0]
    if error == "uid":
        key["uid"] = "../not-a-key"
    elif error == "extra_key":
        key["label"] = 1
    elif error == "extra_field":
        req["class"] = "forbidden"
    elif error == "duplicate":
        key["uid"] = req["support"][0]["uid"]
    elif error == "methods":
        req["methods"].pop()
    elif error == "arm":
        req["arm"] = "../"
    else:
        req["size"].reverse()
    write(folder / "request.json", req)
    with pytest.raises(ValueError):
        blind.quality(folder)
    assert not (folder / "seal.json").exists()
    assert not (folder / "pred.jsonl").exists()


@pytest.mark.parametrize("error", ["checksum", "precision", "shape", "negative", "nonfinite", "invalid_pad"])
def test_corrupt_input_never_sealed(tmp_path, monkeypatch, error):
    folder, req, meta, valid, inputs = _case(tmp_path, monkeypatch)
    key = req["support"][0]
    path = tmp_path / "grids" / meta.arm / (key["uid"] + ".npy")
    value = inputs[0]
    if error == "precision":
        value = value.astype(np.float64)
    elif error == "shape":
        value = value.T
    elif error == "negative":
        value[0, 0] = -1
    elif error == "nonfinite":
        value[0, 0] = np.inf
    elif error == "invalid_pad":
        value[~valid] = 2.1
    else:
        value.fill(0)
    np.save(path, value)
    if error != "checksum":
        key["effective"] = sha(path)
        write(folder / "request.json", req)
    with pytest.raises(ValueError):
        blind.quality(folder)
    assert not (folder / "seal.json").exists()
