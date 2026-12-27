"""V03. Export exactly the scene sets approved by the V02 metadata audit."""
import json
import os
from pathlib import Path
from crossdata.a2 import P0,SOURCES,CATS,rows,checked,fingerprint
from common import OUT,parent_file,save,sha
from scorecard import parents

BASE=Path.home()/"vtc-assets/datasets/industrial/MVTec-AD-2"
V02="20261226T204901Z-gpu39-038ea8cc1235463d87aed52610b1d90a"


def select():
    assert parents()==[V02]
    src=parent_file(V02,"summary.json")
    assert src==Path(os.environ["IED_MANIFEST"])
    evidence=json.loads(src.read_bytes())
    audit=json.loads(checked(P0/"audit/sources.json",SOURCES))
    result=[]
    for cat in CATS:
        spec,=[x for x in audit["categories"] if (x["dataset"],x["category"])==("a2",cat)]
        path=P0/f"audit/a2-{cat}.jsonl"
        assert spec["row_audit_sha256"]==evidence["hashes"][str(path)]
        records=rows(checked(path,spec["row_audit_sha256"]))
        train=[x for x in records if x["official_partition"]=="train"]
        train.sort(key=lambda r:(sha(("E001/42/a2/"+cat+"/train/normal/"+r["group"]).encode()),r["canonical_path"]))
        train=sorted(train[16:],key=lambda r:(sha(("IED/E001/V02/42/"+r["group"]).encode()),r["group"]))
        dev=[x for x in records if x["official_partition"]=="test_public"]
        dev.sort(key=lambda r:sha(("IED/E001/V03/42/"+r["id"]).encode()))
        for part,role,batch in (("ref","extra",train[:8]),("fit","trainfit",train[8:24]),("dev","dev",dev)):
            assert fingerprint(batch,"id" if role=="dev" else "group")==evidence["digests"][cat][part]
            for i,x in enumerate(batch,1):
                assert x["category"]==cat and x["id"]=="a2/"+x["canonical_path"]
                assert role=="dev" or not x["label"] and x["official_pool"]=="train"
                key=BASE/x["canonical_path"]
                assert str(key)==x["image_path"] and key.resolve(strict=True)==key
                assert key.is_relative_to(BASE/cat/("test_public" if role=="dev" else "train"))
                if x["label"]:
                    mask=key.parent.parent/"ground_truth"/"bad"/(key.stem+"_mask.png")
                    assert str(mask)==x["mask_path"] and mask.resolve(strict=True)==mask
                else:
                    assert not x["mask_path"]
                keep="group width height image_mode label tiny mask_path mask_pixels mask_sha256 rgb_sha256 file_sha256 official_pool source_lighting"
                result.append(dict(id=sha(("IED/E001/V03/"+x["id"]).encode()),path=x["image_path"],
                                   product=cat,role=role,p0_rank=i,rgb_schema="size_and_rgb",
                                   **{k:x[k] for k in keep.split()}))
    assert len(result)==638
    assert all(len({x[k] for x in result})==638 for k in ("id","file_sha256","rgb_sha256","path"))
    assert len({x["group"] for x in result})==183
    return result


if __name__=="__main__":
    rows_out=select()
    target=OUT/"a2.jsonl"
    with target.open("x") as f:
        for r in rows_out:
            f.write(json.dumps(r,sort_keys=True)+"\n")
    target.chmod(0o600)
    save("summary.json",dict(source=V02,manifest_sha256=sha(target.read_bytes()),products=CATS,
         groups=dict(extra=32,trainfit=64,dev=87),images=dict(extra=32,trainfit=64,dev=542),
         opened_rasters=0,scope="public development and disjoint train normals only"))
