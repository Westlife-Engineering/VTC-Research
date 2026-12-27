"""Synthetic CPU-only checks of the C1 pool. No dataset paths required."""
from hashlib import sha256
import json

from PIL import Image
import pytest

from transfer import real


def fixture():
    doc = dict(meta=dict(prefix="cat/", normal_class="OK", pre_transform=False), train=[], test=[])
    files = {}

    def add(index, split="test", defect="OK", views=None):
        directory = "OK" if defect == "OK" else f"NG/{defect}"
        status = directory.replace("/", "_")
        name = f"{index:04d}"
        for i in range(1, 6):
            rel = f"{directory}/S{name}/cat__{name}_{status}_C{i}_20231021130716.jpg"
            mask = rel[:-4]+".png" if views and i in views else None
            doc[split].append(dict(category="cat", image_path=rel, mask_path=mask,
                                   anomaly_class=defect if mask else "OK"))
            files[rel] = dict(sha256=rel, rgb_sha256="rgb/"+rel)
            if mask:
                files[mask] = dict(sha256=mask, levels=2, pixels=views[i], pixels128=views[i])
    return doc, files, add


def product(doc, files):
    return real._product("cat", json.dumps(doc).encode(), files)


def test_normal_train_and_c1_visible_only():
    doc, files, add = fixture()
    add(1, "train")
    add(2)
    add(3, defect="QS", views={1: 123, 3: 0})
    add(4, defect="QS", views={2: 10})
    add(5, defect="QS", views={1: 0})
    add(6, "train", "QS", {1: 55})
    add(7, defect="QS")
    rows, bad, problems, counts, groups = product(doc, files)
    assert len(groups) == 7 and counts["empty_masks"] == 2
    assert not bad and not problems
    eligible, issues, isolated, duplicates = real.select(rows, bad)
    assert not isolated and not duplicates
    assert len(eligible) == 3
    by_id = {item["group"]: item for item in eligible}
    assert by_id["real/cat/OK/S0001"]["split"] == "train"
    assert by_id["real/cat/OK/S0002"]["mask"] is None
    assert by_id["real/cat/OK/S0002"]["pixels"] == 0
    r = by_id["real/cat/NG/QS/S0003"]
    assert r["mask"] == r["path"][:-4]+".png"
    assert r["path"].startswith("Real-IAD/realiad_1024/cat/NG/QS/S0003/")
    assert r["positive"] is True and r["pixels"] == 123
    assert {x["reason"] for x in issues} == {
        "c1_invisible_other_view_visible", "real_empty_anomaly_mask",
        "train_not_all_views_normal", "abnormal_all_views_empty"}


@pytest.mark.parametrize("problem", ["code", "digits", "camera", "repeat", "pool", "missing", "badmask"])
def test_entire_group_quarantined(problem):
    doc, files, add = fixture()
    add(1, defect="QS", views={1: 1})
    add(2)
    item = doc["test"][3]
    if problem in {"code", "digits"}:
        old = item["image_path"]
        new = old.replace("_QS_", "_HS_") if problem == "code" else old.replace("_0001_", "_001_")
        files[new] = files.pop(old)
        item["image_path"] = new
    elif problem == "camera":
        del files[doc["test"].pop(3)["image_path"]]
    elif problem == "repeat":
        doc["test"].append(item)
    elif problem == "pool":
        doc["train"].append(doc["test"].pop(3))
    elif problem == "missing":
        del files[item["image_path"]]
    elif problem == "badmask":
        files[doc["test"][0]["mask_path"]]["error"] = "decode failure"
    rows, bad, problems, counts, _ = product(doc, files)
    assert bad and problems and counts["invalid_groups"] == 1
    assert [r["group"] for r in real.select(rows, bad)[0]] == ["real/cat/OK/S0002"]


@pytest.mark.parametrize("field", ["sha256", "rgb_sha256"])
@pytest.mark.parametrize("rejected", [False, True])
def test_duplicate_in_any_view_even_in_rejected_group(field, rejected):
    doc, files, add = fixture()
    add(1, "train")
    add(2)
    add(3)
    train = files[doc["train"][4]["image_path"]]
    train[field] = files[doc["test"][2]["image_path"]][field]
    if rejected:
        del files[doc["train"].pop(0)["image_path"]]
    rows, bad, *_ = product(doc, files)
    eligible, _, isolated, duplicate = real.select(rows, bad)
    assert isolated == {"real/cat/OK/S0001", "real/cat/OK/S0002"}
    assert len(duplicate) == 1
    assert [x["group"] for x in eligible] == ["real/cat/OK/S0003"]


def test_raster_hash_and_mask_nonzero(tmp_path):
    p = tmp_path/"rgb.jpg"
    Image.new("RGB", real.SIZE, (127, 50, 99)).save(p)
    r = real._raster(p)
    with Image.open(p) as source:
        assert r["rgb_sha256"] == sha256(source.convert("RGB").tobytes()).hexdigest()
    assert r["sha256"] == sha256(p.read_bytes()).hexdigest()
    mask = Image.new("L", real.SIZE)
    for i, v in enumerate((1, 127, 128, 255)):
        mask.putpixel((0, i), v)
    q = tmp_path/"mask.png"
    mask.save(q)
    r = real._raster(q)
    assert (r["pixels"], r["pixels128"], r["levels"]) == (4, 2, 5)
    mask.crop((0, 0, 80, 80)).save(q)
    assert "error" in real._raster(q)


def test_duplicate_json_keys_rejected():
    with pytest.raises(ValueError, match="duplicate keys"):
        real._product("cat", b'{"test":[],"test":[]}', {})
