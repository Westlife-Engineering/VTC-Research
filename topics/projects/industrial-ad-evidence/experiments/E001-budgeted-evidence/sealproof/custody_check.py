"""Second pass by a trusted custodian. Source paths come only from pinned developer inputs."""
from collections import defaultdict
from io import BytesIO
from pathlib import Path
import hashlib,hmac,json,re,runpy
from PIL import Image
from blind.guard import COUNTS,PRODUCTS,PIN,digest,dump,fetch,parent,require,selected,stable
from common import ROOT,OUT,expired,save
from scorecard import parents
from sealproof.custody import FILES,N,SIZES,EXPORT,validate_rgb
from sealstage.rules import FIT,POOL,POOL_SHA,binary,trusted

DIR=Path(__file__).resolve().parents[1]

def inputs():
    bins=defaultdict(list)
    for name in reversed(PIN):
        data=(ROOT/"roles"/(name+".jsonl")).read_bytes()
        for r in selected(name,data):
            bins[r["product"],r["role"]].append(r)
    data=binary(parent(POOL,"DINO29a"),"pool.jsonl").read_bytes()
    require(digest(data)==POOL_SHA,"wrong reservoir")
    for line in data.splitlines():
        r=json.loads(line)
        p=r["product"]
        require(p in PRODUCTS and r["camera"]=="C1" and r["role"]=="reservoir","origin")
        require(r["official_pool"]=="train" and r["e003"]=="train","reservoir source")
        require(r["cohort"]==("initial" if p in PRODUCTS[:2] else "expand"),"reservoir cohort")
        require(not (r["label"] or r["mask_pixels"] or r["tiny"]),"reservoir normal")
        bins[p,"reservoir"].append(r)
    require(SIZES==(31,27,32,29,30,30) and N==829,"rehearsal design")
    for p,n,m in zip(PRODUCTS,SIZES,COUNTS,strict=True):
        require(len(bins[p,"dev"])==m and len(bins[p,"fit"])==16,"developer scope")
        for role,start,end in (("extra",1,9),("trainfit",9,25),("reservoir",25,81)):
            a=bins[p,role]
            a.sort(key=lambda r:r["p0_rank"])
            require([r["p0_rank"] for r in a]==list(range(start,end)),"normal ranks")
        bins[p,"reservoir"]=[r for r in bins[p,"reservoir"] if r["p0_rank"]<25+n]
    allrows=sum(bins.values(),[])
    require(len(allrows)==N+96,"unexpected source count")
    for key in ("group","path","file_sha256","id"):
        require(len({r[key] for r in allrows})==len(allrows),"duplicate source "+key)
    return bins

def canonical(r):
    expired()
    raw=Path(r["path"]).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==r["file_sha256"],"source file mismatch")
    with Image.open(BytesIO(raw)) as im:
        require(im.size==(1024,1024)==(r["width"],r["height"]),"source dimensions")
        data=im.convert("RGB").tobytes()
    fmt=r.get("rgb_schema","size_and_rgb")
    prefix={"size_and_rgb":b"1024x1024\n","rgb_bytes":b""}[fmt]
    require(len(data)==3*1024**2 and digest(prefix+data)==r["rgb_sha256"],"source decode mismatch")
    return hashlib.sha256(data).hexdigest()

def head_check(bins,index):
    refs=train=dev=0
    prior=set()
    for p in PRODUCTS:
        job=parent(index[p],"DINO26b1-"+p)
        meta=json.loads(binary(job,"summary.json").read_bytes())
        expected={r["id"]:r["rgb_sha256"] for r in bins[p,"fit"]}
        require(meta["product"]==p and len(meta["bases"])==16,"wrong head product")
        require(dict(zip(meta["bases"],meta["inputs"],strict=True))==expected,"wrong head inputs")
        prior.update(canonical(r) for r in bins[p,"fit"])
        ids=lambda role:[r["id"] for r in bins[p,role]]
        require(meta["refs"]==ids("extra") and meta["ids"][:16]==ids("trainfit"),"support history")
        refs+=len(meta["refs"])
        train+=16
        dev+=len(set(meta["ids"][16:]) & set(ids("dev")))
    require(len(prior)==96,"repeated head base")
    return prior,dict(ref=refs,train=train,dev_archive=dev,edit_bases=len(prior))

def reconstruct(key,bins):
    def code(prefix,identity):
        return hmac.new(key,(prefix+"|"+identity).encode(),hashlib.sha256).hexdigest()[:32]
    panel=[]
    labels,routes,rgb={},{},{}
    for p in PRODUCTS:
        name=code("batch",p)
        group={"batch":name}
        for slot,role in (("dev","dev"),("donors","reservoir"),("train","trainfit"),("ref","extra")):
            tickets=[]
            for r in bins[p,role]:
                q=code("request",r["id"])
                tickets.append(q)
                require(q not in rgb,"ticket collision")
                rgb[q]=canonical(r)
                routes[q]={k:r[k] for k in ("width","height","file_sha256","rgb_sha256","path")}
                routes[q].update(id=q,rgb_schema=r.get("rgb_schema","size_and_rgb"))
                labels[q]=dict(batch=name,slot=slot,product=r["product"],group=r["group"],original=r["id"],
                               label=int(r["label"]),area=int(r["mask_pixels"]),tiny=bool(r["tiny"]),
                               mask_path=r.get("mask_path"),mask_sha256=r.get("mask_sha256"))
            group[slot]=sorted(tickets,key=lambda x:code("query-order",x)) if slot=="dev" else tickets
        panel.append(group)
    panel.sort(key=lambda b:code("batch-order",b["batch"]))
    validate_rgb(panel,rgb)
    return dict(panel=panel,rgb=rgb,routes=routes,labels=labels,shuffle={"key":key.hex()})

def compare(expected,actual):
    require(set(expected)==set(actual)==set(FILES),"custody file set")
    for name in FILES:
        require(stable(expected[name])==stable(actual[name]),"source binding: "+name)

def main():
    source=parents()[0]
    require(parents()[1:3]==[POOL,FIT],"custody check parents")
    chain=trusted(source,EXPORT)
    meta=json.loads(binary(chain,"summary.json").read_bytes())
    cfg=json.loads(binary(chain,"config.json").read_bytes())
    require(cfg["parent_run_ids"][:2]==[POOL,FIT] and cfg["manifest_sha256"]==POOL_SHA,"export ancestry")
    index=json.loads(binary(chain,"source.json").read_bytes())
    for name in ("sealproof/custody.py","sealproof/custody_export.py","blind/guard.py",
                 "blind/export.py","sealstage/export.py","sealstage/rules.py","roles/data.py"):
        require(index[name]==digest((DIR/name).read_bytes())==digest((chain[0]/"source"/name).read_bytes()),"export version")
    require(meta["locks"]==PIN and meta["source"]==POOL_SHA and meta["pool"]==POOL and meta["head"]==FIT,"input lock")
    require(meta["count"]==N and tuple(meta["donors"])==SIZES,"wrong schedule")
    require(meta["audit"]["pairs"]==N*(N-1)//2 and meta["audit"]["distinct_rgb"]==N,"screen incomplete")
    require(meta["audit"]["full_1_5"]==0 and meta["shifted"]["strong"]==0,"duplicate screen")
    secret=fetch(chain,FILES["shuffle"])["key"]
    require(type(secret) is str and re.fullmatch("[a-f0-9]{64}",secret),"shuffle format")
    key=bytes.fromhex(secret)
    require(digest(key)==meta["key_commit"],"shuffle key mismatch")
    bins=inputs()
    jobs=json.loads(binary(parent(FIT,"DINO26b4-fit"),"summary.json").read_bytes())["index"]
    require(jobs==meta["extraction"] and set(jobs)==set(PRODUCTS),"head index")
    prior,history=head_check(bins,jobs)
    expected=reconstruct(key,bins)
    require(not prior.intersection(expected["rgb"].values()),"prior edited base RGB overlap")
    actual={name:fetch(chain,path) for name,path in FILES.items()}
    compare(expected,actual)
    hashes={name:chain[1][path]["sha256"] for name,path in FILES.items()}
    require(all(hashes[k]==meta[k] for k in ("panel","rgb")),"summary binding")
    tests=runpy.run_path(str(DIR/"tests/test_custody.py"))
    tests["test_synthetic_schedule"]()
    rejected=tests["exercise"](actual,expected,compare)
    receipt=dict(accepted=True,source=source,count=N,locks=PIN,interface=index["sealproof/custody.py"],
                 source_index=chain[1]["source.json"]["sha256"],history=history,negative=rejected,
                 key_commit=digest(key),pool=POOL,head=FIT,**hashes)
    h=dump(OUT/"check.json",receipt)
    save("summary.json",dict(source=source,receipt=h,accepted=True,count=N,history=history,
        negative=len(rejected),pool=POOL,head=FIT,donors=SIZES,
        limitations="Trusted same-account rehearsal only. Does not attest predictor execution."))

if __name__=="__main__":
    main()
