"""V02. Audit existing records. Do not open rasters or export sample identities."""
import json
from pathlib import Path
from collections import Counter,defaultdict
from crossdata.audit import FAD,TRANSFER,TRACK,artifact,checked,reader
from common import save,sha
from scorecard import table

E2=Path.home()/"vtc-runs/fourier-anomaly-detection/E002-signal-localization"
P0=E2/"20261226T063244Z-gpu39-a762e02d4e2441e7be846ec3750d4b73"/"parent"
SOURCES="13d63d8faa94304202a19f2c832474e72bcd4893a7c035ae3e6fe00681e8ef68"
HISTORY="1e6036696de82592c79fb371f28b7bfb4a45df0123e3726b4da4dc6413180ab8"
CATS=("fabric","rice","sheet_metal","vial")


def rows(raw):
    return [json.loads(x) for x in raw.splitlines()]


def fingerprint(rr,k="rgb_sha256"):
    return sha(json.dumps(sorted(x[k] for x in rr),separators=(",",":")).encode())


def sources():
    metadata=json.loads(checked(P0/"audit/sources.json",SOURCES))
    for name,entry in metadata["a2"]["local_release"].items():
        assert name in {"SOURCE.txt","license.txt","readme.txt"}
        checked(Path(entry["path"]),entry["sha256"])
    primary={}
    real=[]
    for entry in metadata["categories"]:
        db,cat=entry["dataset"],entry["category"]
        if db=="a2" and cat not in CATS:
            continue
        rr=rows(checked(P0/f"audit/{db}-{cat}.jsonl",entry["row_audit_sha256"]))
        assert len(rr)==entry["rows"]
        if db=="real":
            real.extend(rr)
        else:
            assert db=="a2" and cat in CATS
            primary[cat]=rr
    records=rows(checked(P0/"history/manifest.jsonl",HISTORY))
    old={r["id"]:r for r in records if r["dataset"]=="a2" and r["category"] in CATS}
    migration=reader(artifact(FAD,TRANSFER.replace("transfer/","migration/")+"dev-inputs.csv"))
    prior={(r["category"],r["role"]):r for r in migration if r["db"]=="a2"}
    return primary,old,prior,real


def overlaps(primary,real):
    ev=json.loads(artifact(FAD,TRANSFER+"evidence.json"))
    base=E2/ev["run"]
    def meta(k):
        return json.loads(checked(base/k,ev["receipts"][k]))
    scan=meta("overlap/scan.json")
    full=rows(checked(base/"overlap/images.jsonl",scan["files"]["images.jsonl"]))
    idx={x["path"]:x for x in full}
    assert len(idx)==len(full)==scan["images"]
    source={"MVTec-AD-2/"+x["canonical_path"]:x for pool in primary.values() for x in pool}
    assert len(source)==sum(map(len,primary.values()))
    for path,r in source.items():
        x=idx[path]
        assert (r["file_sha256"],r["width"],r["height"])==(x["sha256"],x["width"],x["height"])
    # Scan RGB hashes are for raw RGB bytes. P0 includes a dimensions prefix.
    for k,origin in (("sha256","file_sha256"),("rgb_sha256","rgb_sha256")):
        frequencies=Counter(x[k] for x in full)
        assert all(frequencies[idx[path][k]]==1 for path in source)
        assert not {r[origin] for r in source.values()} & {r[origin] for r in real}
    files={idx[p]["sha256"] for p in source}
    rgb={idx[p]["rgb_sha256"] for p in source}
    receipts=meta("real/summary.json")
    inventory=base/"real/inventory"
    real_scan=json.loads(checked(inventory/"scan.json",receipts["files"]["inventory/scan.json"]))
    real_total=0
    for cat,v in real_scan["categories"].items():
        for item in rows(checked(inventory/(cat+".jsonl"),v["source_sha256"])):
            if item["path"].lower().endswith(".jpg"):
                assert item["sha256"] not in files and item["rgb_sha256"] not in rgb
                real_total+=1
    summary=meta("overlap/summary.json")
    fine=reader(checked(base/"overlap/fine.csv",summary["files"]["fine.csv"]))
    links=defaultdict(Counter)
    for pair in fine:
        pa,pb=pair["path_a"],pair["path_b"]
        if pa not in source and pb not in source:
            continue
        for level in ("strict","isolate","loose"):
            assert pair[level] in ("True","False")
            if pair[level]=="True":
                assert pa in source and pb in source and source[pa]["group"]==source[pb]["group"]
                links[source[pa]["category"]][level]+=1
    return links,dict(industrial_images=len(full),real_p0_records=len(real),real_other_images=real_total,
                      inventory_matches=len(source),cross_group_exact=0,cross_group_screened_near=0)


def audit(cat,pool,old,prior,links):
    split=defaultdict(list)
    groups=defaultdict(list)
    for r in pool:
        part=r["official_partition"]
        assert r["dataset"]=="a2" and r["category"]==cat and part in ("train","validation","test_public")
        status="bad" if r["label"] else "good"
        group=f'a2/{cat}/{part}/{status}/{r["scene"]}'
        assert r["group"]==group and r["id"]==group+"_"+r["source_lighting"]+".png"
        assert bool(r["label"])==bool(r["mask_pixels"])==bool(r["mask_sha256"])
        if part!="test_public":
            assert not r["label"] and r["source_lighting"]=="regular"
        split[part].append(r)
        groups[group].append(r)
    def rank(r):
        return sha(("E001/42/a2/"+cat+"/train/normal/"+r["group"]).encode()),r["canonical_path"]
    train=sorted(split["train"],key=rank)
    cal=split["validation"]
    dev=split["test_public"]
    bank=train[:16]
    for role,batch in (("bank",bank),("cal",cal),("queries",dev)):
        record=prior[cat,role]
        assert len(batch)==int(record["images"]) and fingerprint(batch)==record["set_sha256"]
    expected={x["id"]:role for role,batch in (("dev",dev),("cal",cal),("ref",bank[:1]),
                 ("ref2",bank[1:2]),("ref3",bank[2:3])) for x in batch}
    assert set(expected)=={u for u,r in old.items() if r["category"]==cat}
    for r in pool:
        if r["id"] in expected:
            h=old[r["id"]]
            assert h["role"]==expected[r["id"]]
            assert all(h[k]==r[k] for k in r)
    counts=Counter()
    lights=None
    for g,rr in groups.items():
        first=rr[0]
        if first["official_partition"]!="test_public":
            assert len(rr)==1
            continue
        assert len({(x["label"],x["tiny"]) for x in rr})==1
        tags={x["source_lighting"] for x in rr}
        if lights is None:
            lights=tags
        assert tags==lights and len(tags)==len(rr) and "regular" in tags
        counts["positive" if first["label"] else "normal"]+=1
        counts["tiny"]+=int(first["tiny"])
    order=sorted(train[16:],key=lambda x:(sha(("IED/E001/V02/42/"+x["group"]).encode()),x["group"]))
    ref,fit=order[:8],order[8:24]
    assert len(ref)==8 and len(fit)==16
    assert all(r["id"] not in old for r in ref+fit)
    assert len({r["group"] for r in ref+fit+bank+cal+dev})==40+len(cal)+counts["normal"]+counts["positive"]
    assert len({(x["width"],x["height"],x["image_mode"]) for x in pool})==1
    record=dict(product=cat,width=dev[0]["width"],height=dev[0]["height"],mode=dev[0]["image_mode"],
                train=len(train),bank_excluded=len(bank),train_available=len(order),validation_excluded=len(cal),
                normal=counts["normal"],positive=counts["positive"],tiny=counts["tiny"],lights=len(lights),
                dev_images=len(dev),near_within_group=links["isolate"],loose_within_group=links["loose"])
    sets=dict(lights=sorted(lights),ref=fingerprint(ref,"group"),fit=fingerprint(fit,"group"),
              dev=fingerprint(dev,"id"),development_history=dict(Counter(old[x["id"]]["historical_exposure"] for x in dev)))
    return record,sets


def main():
    primary,old,prior,real=sources()
    links,scope=overlaps(primary,real)
    results=[]
    proof={}
    for cat in CATS:
        rec,proof[cat]=audit(cat,primary[cat],old,prior,links[cat])
        results.append(rec)
        print(rec,flush=True)
    table("a2.csv",results)
    save("summary.json",dict(products=results,scope=scope,digests=proof,hashes=TRACK,rasters=0,
               decision="Metadata only. Conditional reuse of public P2b scenes for development. No ID export."))


if __name__=="__main__":
    main()
