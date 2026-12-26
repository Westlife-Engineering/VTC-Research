"""CPU-only synthetic packets, including deliberately resealed data errors."""
from hashlib import sha256
import json
import zlib

import numpy as np
from PIL import Image
import pytest

from signalops import windows
from signalops.provenance import canonical, digest, read, sha, write
from transfer import evaluate, pixels


def _entry(image, uid, grid):
    k = (image.size+99)//100
    cutoff = np.sort(image.ravel())[-k]
    gt, eq = image > cutoff, image == cutoff
    empty = bool(eq.all())
    arrays = [[gt.sum(), eq.sum(), int(empty), 0]]
    h, w = image.shape
    for area, _ in windows.AREAS:
        arrays.append(np.stack([windows.rectangle_counts(v,w,h,area) for v in (gt,eq)], axis=1).ravel())
    blob = zlib.compress(np.concatenate(arrays).astype("<i4").tobytes())
    offset = grid.tell()
    grid.write(blob)
    return dict(windows=windows.cpu_select(image, uid, windows.AREAS), map_sha256=sha256(image).hexdigest(),
                empty=empty, score=float(np.sort(image.ravel())[-((image.size+999)//1000):].mean()),
                integrals=[offset, len(blob)])


def _ap(keys, n):
    packed = keys.numpy().view(np.uint32)
    pos = (packed & 1).astype(bool)
    score = (packed >> 1).view(np.float32)
    assert int(pos.sum()) == n
    return sum(pos[score >= t].mean() for t in score[pos])/n


def _seal(path, req, preds):
    write(path/"request.json", req)
    (path/"pred.jsonl").write_bytes(b"".join(canonical(r)+b"\n" for r in preds))
    write(path/"seal.json", dict(request=digest(req), methods=req["methods"], support=len(req["support"]),
                                 queries=len(req["queries"]),
                                 files={k:sha(path/k) for k in ("pred.jsonl", "grid.z")}))


def _accept(path):
    receipt = dict(task=path.parent.name, attempt=path.name, kind="quality", request=digest(read(path/"request.json")),
                   files={k:sha(path/k) for k in ("request.json","seal.json","pixel.json")})
    write(path/"done.json", receipt)
    write(path.parent/"accepted.json", receipt)


def _synth(root, monkeypatch, *, cal=20, tiny=True):
    monkeypatch.setattr(pixels, "DB", root)
    monkeypatch.setattr(pixels, "ROOT", root)
    monkeypatch.setattr(pixels, "gpu_ap", _ap)
    monkeypatch.setattr(pixels, "to_native", lambda image,h,w,out: out.copy_(image))
    roster, frames, paths = {}, {}, []
    req = dict(round="C", arm="N", support=[], queries=[], size=[64,40], protocol=digest("transfer"))
    layout = [(10, 10, [])]*cal + [(21, 20, []), (64, 40, [0,1,2559] if tiny else list(range(8))),
                                 (27, 34, [0,1,27,28])]
    for i, (w,h,positive) in enumerate(layout):
        uid = f"{i:064x}"
        key = dict(uid=uid, width=w, height=h, sha256=digest(uid))
        path = root/(uid+".png")
        mask = np.zeros((h,w), dtype=np.uint8)
        mask.flat[positive] = 1
        Image.fromarray(mask).save(path)
        row = dict(**key, category="sample", db="ksdd2", fold="C", group="part"+uid, mask=path.name,
                   mask_sha=sha(path), pixels=len(positive), positive=bool(positive),
                   tiny=0 < 400*len(positive) < w*h, split="train" if i < cal else "test",
                   role="cal" if i < cal else "query")
        roster[uid] = row
        fp = digest(["rgb",uid])
        details = dict(size=[w,h], effective=fp)
        frames[uid] = dict(**key, rgb=fp, arms=dict(N=details))
        req["support" if i<cal else "queries"].append(dict(**key, rgb=fp, **details))
    for name, table in (("private/roster.json", roster), ("blind/frames.json", frames)):
        write(root/name, table)
    write(root/"meta/cohort.json", dict(frames=sha(root/"blind/frames.json"), roster=sha(root/"private/roster.json")))
    for names in (["hot","flat"], ["weak"]):
        req["methods"] = names
        path = root/digest(["quality",req])/"attempt"
        scratch = path/"scratch"
        scratch.mkdir(parents=True)
        preds = []
        with (path/"grid.z").open("wb") as grid:
            for i, key in enumerate(req["support"]+req["queries"]):
                uid = key["uid"]
                pred = dict(uid=uid, failed=False, effective=key["effective"])
                if i < cal:
                    pred["scores"] = {m: (0. if m=="flat" else i/32.) for m in names}
                else:
                    pred["methods"] = {}
                    for m in names:
                        raw = np.zeros((key["height"],key["width"]), dtype=np.float32)
                        if m=="hot":
                            if i == cal:
                                raw.fill((cal-1)/32.)
                            else:
                                raw.flat[:3] = 1.
                        if m=="weak":
                            raw.flat[-1] = 1.
                        pred["methods"][m] = _entry(raw, uid, grid)
                        with (scratch/(m+".f32")).open("ab") as f:
                            f.write(raw.tobytes())
                preds.append(pred)
        _seal(path, req, preds)
        pixels._evaluate(path, scratch, "cpu")
        _accept(path)
        paths.append(path)
    return paths, {u:dict(r,frame=frames[u]) for u,r in reversed(list(roster.items()))}


def test_paired_packets_native_and_ties(tmp_path,monkeypatch):
    folders, roster = _synth(tmp_path,monkeypatch)
    images, regions, classes = evaluate.packets(folders,roster)
    assert (len(images),len(regions),len(classes)) == (9,6,3)
    total = 21*20 + 64*40 + 27*34
    for c in classes:
        assert (c["n"],c["positive"],c["pixels"]) == (3,7,total)
        if c["method"]=="flat":
            assert c["ap"] == pytest.approx(7/total) and c["threshold"]==0.
    data = {(r["method"],int(r["uid"],16)):r for r in images}
    assert data["hot",20]["threshold"] == data["hot",20]["score"] == 19/32
    assert data["hot",20]["opened"] == 0 and data["hot",21]["opened"] == 1
    for name in ("coverage","miss","region_miss","first","cov5","cov20","auc_bg","top01"):
        assert data["hot",20][name] is None
    assert data["hot",22]["coverage"] == 1 and data["hot",22]["auc_bg"] is None
    assert data["flat",21]["empty"] == 1 and data["flat",21]["auc_bg"] == .5
    assert data["flat",21]["top01"] == .01
    for m in ("hot","flat","weak"):
        component = [r for r in regions if r["method"]==m]
        assert [(r["component"],r["pixels"]) for r in component] == [(1,2),(2,1)]
        a = data[m,21]
        assert a["coverage"] == sum(r["covered"] for r in component)/2
        assert a["region_miss"] == sum(r["miss"] for r in component)/2
        assert a["miss"] == int(all(r["miss"] for r in component))
        for metric in ("auc_bg", "top01"):
            assert a[metric] == sum(r[metric] for r in component)/2
    # Direct foreground intersections verify all three area labels independently.
    for folder in folders:
        for line in (folder/"pred.jsonl").read_text().splitlines():
            p = json.loads(line)
            if not roster[p["uid"]]["positive"]:
                continue
            mask = pixels._mask(roster[p["uid"]])
            yy, xx = np.nonzero(mask)
            for method, pred in p["methods"].items():
                a = data[method,int(p["uid"],16)]
                def inside(x,y,s):
                    return (xx>=x)&(xx<x+s)&(yy>=y)&(yy<y+s)
                def fraction(hit):
                    if len(hit)==3:
                        return (int(hit[:2].sum()>=1)+int(hit[-1]))/2
                    return float(hit.sum()>=2)
                for area,_,x,y,u,v,s,*_ in pred["windows"]:
                    first = inside(x,y,s)
                    field = {10:"coverage",5:"cov5",20:"cov20"}[area]
                    assert a[field] == fraction(first|inside(u,v,s))
                    if area==10:
                        assert a["first"] == fraction(first)


def test_no_tiny_and_uncalibrated(tmp_path,monkeypatch):
    paths, roster = _synth(tmp_path,monkeypatch,cal=18,tiny=False)
    images, regions, classes = evaluate.packets(paths,roster)
    assert not regions and all(x["threshold"] is None for x in classes)
    assert all(x["opened"] is x["top01"] is x["auc_bg"] is None for x in images)


@pytest.mark.parametrize("problem", ["repeat","frame","group","mask","uid","cal","tag","grid","trailing",
                                     "reorder","identity","lock","attempt","active",
                                     "area10","area5","area20","order","rates","size","seal","gt","ap",
                                     "pixels","positive","tiny","regions","n"])
def test_reject_bad_evidence(tmp_path,monkeypatch,problem):
    paths, roster = _synth(tmp_path,monkeypatch)
    path = paths[0]
    req = read(path/"request.json")
    p = [json.loads(line) for line in (path/"pred.jsonl").read_text().splitlines()]
    pixel = read(path/"pixel.json")
    uid = p[-2]["uid"]
    if problem == "repeat":
        paths.append(path)
    elif problem == "frame":
        roster[uid]["frame"]["arms"]["N"]["effective"] = digest("changed")
    elif problem == "group":
        roster[uid]["group"] = roster[p[0]["uid"]]["group"]
    elif problem == "mask":
        (tmp_path/roster[uid]["mask"]).write_bytes(b"wrong mask")
    elif problem == "uid":
        p.reverse()
    elif problem in ("reorder","identity","lock"):
        if problem=="reorder":
            req["support"].reverse()
            p[:20] = p[19::-1]
        elif problem=="lock":
            req["protocol"] = digest("wrong stage")
        else:
            req["size"][1] += 1
        parent = tmp_path/digest(["quality",req])
        path.parent.rename(parent)
        path = paths[0] = parent/"attempt"
    elif problem == "cal":
        p[0]["scores"]["hot"] = -1.
    elif problem=="tag":
        p[0]["effective"] = digest("changed")
    elif problem=="grid":
        p[-1]["methods"]["hot"]["integrals"][0] -= 1
    elif problem=="trailing":
        with (path/"grid.z").open("ab") as f:
            f.write(b"extra")
    elif problem.startswith("area"):
        k = {"area10":0,"area5":1,"area20":2}[problem]
        p[-1]["methods"]["flat"]["windows"][k][2] += 1
    elif problem in ("order","rates","size"):
        f = path/"ranking.jsonl"
        rows = [json.loads(line) for line in f.read_bytes().splitlines()]
        if problem=="order":
            rows.reverse()
        elif problem=="size":
            rows[0]["regions"].reverse()
        else:
            rows[0]["regions"][0]["auc"] = .13
        f.write_bytes(b"".join(canonical(r)+b"\n" for r in rows))
        pixel["ranking"] = sha(f)
    elif problem=="ap":
        pixel["ap"]["hot"] = 1.1
    elif problem=="gt":
        pixel["gt"] = digest("wrong")
    elif problem not in ("seal","attempt","active"):
        pixel[problem] += 1
    _seal(path,req,p)
    pixel["seal"] = sha(path/"seal.json") if problem!="seal" else "wrong"
    write(path/"pixel.json",pixel)
    _accept(path)
    if problem in ("active","attempt"):
        proof = read(path/"done.json")
        proof["attempt"] = "other"
        write(path/"done.json",proof)
        if problem=="attempt":
            write(path.parent/"accepted.json",proof)
    with pytest.raises((ValueError,AssertionError)):
        evaluate.packets(paths,roster)
