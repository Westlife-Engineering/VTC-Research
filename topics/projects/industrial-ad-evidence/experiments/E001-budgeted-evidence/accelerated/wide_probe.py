"""T5a. Non-timing audit of current-image outputs with rectangular retrieval."""
import numpy as np
import torch
from common import parent_file,product_rows,save
from contrast.standalone import VisualOnly
from decision.sequence import ARMS as STEPS,reference,decisions
from earlywin.width import ARMS,DEPTHS
from roles.data import load_rgb
from scorecard import parents,read
from vision.analyze import reduce
from accelerated.retile import StripedLayout
from accelerated.stripes import Stripes
from accelerated.verify import dev
from accelerated.wide import policies,install,calibrate,Detector,FOCUS,WIDTHS


@torch.inference_mode()
def main():
    ctrl,k22,*prior=parents()
    p="bottle_cap"
    source=read(k22)["index"][p]
    cfg=read(source,"design.json")
    assert tuple(cfg["arms"])==ARMS and tuple(cfg["depths"])==DEPTHS
    refs=product_rows(p,"extra",roles=("extra",))["extra"]
    fit=product_rows(p,"trainfit",roles=("trainfit",))["trainfit"]
    assert cfg["refs"]==[r["id"] for r in refs]
    rows=fit+dev(p)[:10]
    ix=[cfg["ids"].index(r["id"]) for r in rows]
    assert ix[:16]==list(range(16))
    images=list(map(load_rgb,rows))
    expected=np.load(parent_file(source,"maps.npy"),allow_pickle=False)[ix]
    specs=policies()
    calls=0
    pool=Stripes(4)
    try:
        layout=StripedLayout(VisualOnly(read(ctrl)["source"],"7B"),pool)
        engine=install(layout,list(map(load_rgb,refs)))
        for j,a in enumerate(ARMS):
            actual=torch.stack([engine.maps(im,a) for im in images]).cpu().numpy()
            np.testing.assert_array_equal(expected[:,j],actual)
            if a not in WIDTHS:
                continue
            stats=calibrate(engine,a,images[:16],specs)
            raw=reduce(expected[:,j],2)
            np.testing.assert_array_equal(raw[:16],stats["raw"])
            z={d:(raw[:,i]-stats["mu"][d])/stats["sd"][d] for i,d in enumerate(DEPTHS)}
            online=Detector(engine,a,stats)
            for k in FOCUS:
                pair,steps=STEPS[k]
                score=reference(z,pair,steps)
                cut=float(max(score[:16]))
                alerts,depths,counts=decisions(z,cut,pair,steps)
                for suffix in ("need","all"):
                    arm=specs[k+"."+suffix]
                    assert stats["cut"][arm.label]==cut
                    for i,im in enumerate(images):
                        decision,d,observed,values=online.score(im,arm)
                        assert decision==alerts[i] and d==(depths[i] if suffix=="need" else arm.levels[-1])
                        assert observed==tuple(z[b][i] for b in arm.levels if b<=d)
                        assert values==tuple(raw[i,DEPTHS.index(b)] for b in arm.levels if b<=d)
                        calls+=1
    finally:
        pool.close()
    save("summary.json",dict(ctrl=ctrl,k22=k22,source=source,product=p,ids=[r["id"] for r in rows],calls=calls,
                             maps=int(np.prod(expected.shape[:-1])),cells=expected.size,arms=ARMS,depths=DEPTHS))


if __name__=="__main__":
    main()
