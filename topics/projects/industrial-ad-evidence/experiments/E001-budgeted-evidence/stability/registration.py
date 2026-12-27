"""W06. Independent RGB measurements on authorized development normals."""
import numpy as np
import cv2 as cv
from scipy.stats import spearmanr
from common import EXPAND,expired,save,product_rows
from frontend.probe import gray,blur
from roles.data import load_rgb
from scorecard import parents,read,table
from stability.repeat_score import trio,rank
from stability.repeat import original
from vision.analyze import reduce

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)


def image(r):
    assert r["role"] in ("trainfit","fit","dev","extra") and not r["label"]
    return gray(np.asarray(load_rgb(r)),192)


def inspect(q,refs):
    x=blur(q,1)
    assert x.shape==(192,192)
    center=(95.5,95.5)
    metrics=dict(brightness=float(q.mean()),contrast=float(q.std()),gradient=float((q-x).std()))
    raw=float("-inf")
    best_shift=best_pose=None
    for angle in range(-165,181,15):
        matrix=cv.getRotationMatrix2D(center,angle,1.)
        patch=cv.warpAffine(x,matrix,(192,192),flags=cv.INTER_LINEAR)[32:160,32:160]
        for i,ref in enumerate(refs):
            sim=cv.matchTemplate(ref,patch,cv.TM_CCOEFF_NORMED)
            assert sim.shape==(65,65)
            _,peak,_,(u,v)=cv.minMaxLoc(sim)
            val=(peak,-abs(angle),-np.hypot(u-32,v-32),-i,u-32,v-32,angle)
            if angle==0:
                raw=max(raw,float(sim[32,32]))
                best_shift=val if best_shift is None else max(best_shift,val)
            best_pose=val if best_pose is None else max(best_pose,val)
    assert best_pose[0]>=best_shift[0]>=raw
    return dict(**metrics,misfit_center=1-raw,misfit_shift=1-best_shift[0],misfit_pose=1-best_pose[0],
                gain_shift=best_shift[0]-raw,gain_rotation=best_pose[0]-best_shift[0],
                gain_all=best_pose[0]-raw,shift=-best_shift[2],pose_shift=-best_pose[2],
                rotation=-best_pose[1],x=best_pose[4],y=best_pose[5])


def one(p,a,b):
    specs=product_rows(p,"extension",roles=("dev",))["dev"]
    rows=product_rows(p,"trainfit",roles=("trainfit",))["trainfit"]+original(p)+[r for r in specs if not r["label"]]
    refs=[blur(image(r),1) for r in product_rows(p,"extra",roles=("extra",))["extra"]]
    assert len(refs)==8
    records=[]
    for i,row in enumerate(rows):
        expired()
        records.append(dict(id=row["id"],**inspect(image(row),refs)))
        if i%20==0:
            print(p,i,len(rows),flush=True)
    save(p+".json",records)
    scores=[]
    for run,model in ((a,"3B"),(b,"7B")):
        prev,now,g=trio(run,model,p,672)
        scores.append(reduce(np.r_[now[:16],prev,now[g["neg"]]],6))
    first,second=scores
    high=(first>max(first[:32]))&(second>max(second[:32]))
    result=[]
    for key in records[0]:
        if key=="id":
            continue
        v=np.array([r[key] for r in records])
        assert np.isfinite(v).all()
        def rho(score):
            return float(spearmanr(v[32:],score[32:]).statistic) if len(set(v[32:]))>1 else None
        out=dict(product=p,feature=key,n=len(v),shared=int(high.sum()),rho3=rho(first),rho7=rho(second),
                 dev_over_train=rank(v[32:],v[:32]),train_med=float(np.median(v[:32])),
                 normal_med=float(np.median(v[32:][~high[32:]])))
        out["shared_med"]=float(np.median(v[high])) if high.any() else None
        out["shared_over_rest"]=rank(v[high],v[32:][~high[32:]]) if high.any() else None
        result.append(out)
    return result


def main():
    audit,a,b=parents()
    prior=read(audit)["products"]
    lines=[]
    for p in EXPAND:
        stats=one(p,a,b)
        expected=next(r["both"] for r in prior if r["product"]==p and r["side"]==672)
        assert stats[0]["shared"]==expected
        lines.extend(stats)
    table("registration.csv",lines)
    save("summary.json",dict(products=EXPAND,side=192,window=128,source="W05 672 only",features=len(lines),
         model="grayscale normalized correlation with extra8; no changes to predictions or thresholds"))


if __name__=="__main__":
    main()
