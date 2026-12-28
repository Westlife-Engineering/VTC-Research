"""Z11: deploy leave-one-product-out residuals on a tiled query, whole support."""
from pathlib import Path

import torch
from torch.nn import functional as F

from . import context_template as template, context_residual as fit
from .host import tensor_hash
from .locks import ROOT,digest
from .routes import Routes
from .score_io import check


VERSION="residual-deploy-v1"
SOURCE="f55bf7cd09af477080bcddb0c8b86f819aecac0753793c836486532925b5dfeb"
PACKAGE=ROOT/"scores/context-residual-37883e29-64cd-405d-a544-c8d403b020b7"
GROUPS=(("tile","legacy","spatial"),("template","scalar","ridge"),
        ("pure","pure_angle","pure_misplace"),("fixed","center","scalar_angle"))
NAMES=tuple(tuple("z11_"+m for m in g) for g in GROUPS)


def validate(c):
    check(c["action"]=="eval" and c["context_residual"]==VERSION and c["residual_summary"]==SOURCE
          and c["residual_dir"]==str(PACKAGE) and c["deterministic"] and c["seed"]==42
          and c["start"]==0 and c["stop"] is None and c["stride"]==1 and tuple(c["routes"]) in NAMES
          and c["adapter"]=="z11_"+("e1_map" if c.get("feature") else "m512")
          and not any(c.get(k) for k in ("context_template","grid_amplify","key_depth","core_context",
                "conditioning","receiver","exchange_labels","extra_content","hidden_reference")),
          "Z11 standalone deployment")
    template.validate(dict(c,context_template=template.VERSION,routes=["template_identity"],
                           adapter="z7_"+c["adapter"][4:]))


def states(device,products):
    path=PACKAGE/"summary.json"
    check(digest(path)==SOURCE,"Z11 fitted model receipt")
    meta=fit.read(path)
    check(meta["source"]["context_residual"]==digest(fit.__file__) and meta["version"]==fit.VERSION
          and meta["plan"]==fit.PLAN and meta["run"]==fit.RUN and meta["source_summary"]==fit.SOURCE
          and meta["tags"]==[[p,"C"+str(i)] for p in sorted(products) for i in range(1,6)],
          "Z11 training provenance")
    bank={}
    for i,(p,(train,test)) in enumerate(zip(sorted(products),fit.folds("product"),strict=True)):
        fold=meta["split"][i]
        check(fold["product"]==p and fold["kind"]=="product" and fold["index"]==i
              and fold["test"]==test and fold["train"]==train and len(train)==115 and len(test)==5
              and all(meta["tags"][j][0]!=p for j in train) and fold["file"]==f"product-{i:02}.pt",
              "Z11 leave-out mismatch")
        file=path.parent/fold["file"]
        check(digest(file)==fold["sha256"],"Z11 state integrity")
        state=torch.load(file,map_location=device,weights_only=True)
        check(state["version"]==fit.VERSION and state["base"].shape==(1,256,3584)
              and len(state["layers"])==3,"Z11 state contract")
        bank[p]=(state,fold["sha256"])
    return bank


def only_ridge(state):
    return dict(state,layers=[dict(w,alpha=torch.zeros_like(w["alpha"])) for w in state["layers"]])


def prescribed(tile,legacy,delta,center):
    """Freeze the per-token angle of Z7. Change its tangent direction only."""
    q=tile.double()
    n=q.norm(dim=-1,keepdim=True)
    x=q/n
    base=legacy.double()
    y=F.normalize(x+base,dim=-1)
    cos=(x*y).sum(-1,keepdim=True)
    sin=(y-cos*x).norm(dim=-1,keepdim=True)
    v=base+delta.double()
    if center:
        v=v-v.mean(dim=0,keepdim=True)
    t=v-(x*v).sum(dim=-1,keepdim=True)*x
    check(torch.all(t.norm(dim=-1)>1e-6),"Z11 degenerate tangent")
    return (n*(x*cos+sin*F.normalize(t,dim=-1))).float().to(tile.dtype)


@torch.no_grad()
def apply(tile,legacy,state,mode):
    if mode in ("legacy","spatial"):
        return template.edit(tile,legacy,"aligned" if mode=="legacy" else "spatial")
    if mode in ("fixed","center"):
        x=F.normalize(tile.float(),dim=-1)[None]
        _,parts=fit.components(x,only_ridge(state))
        return prescribed(tile,legacy,fit.merge(parts)[0],mode=="center")
    if mode.startswith("pure"):
        return fit.correct(tile,only_ridge(state),mode.replace("pure","ridge",1))
    return fit.correct(tile,state,mode)


class ResidualRoutes(Routes):
    def __init__(self,src,state,allowed):
        super().__init__(src.q,src.refs)
        self.template=src.template
        self.template_sha256=src.template_sha256
        self.state,self.sha=state
        self.allowed=allowed

    @torch.no_grad()
    def route(self,name,k):
        check(name in self.allowed and k==64,"Z11 unexpected route")
        mode=name.removeprefix("z11_")
        slot=super().route("wide",k)
        z=slot["z"]
        after=apply(self.z,self.template,self.state,mode)[slot["idx"]]
        cos=F.cosine_similarity(z.float(),after.float(),dim=1)
        ratio=after.float().norm(dim=1)/z.float().norm(dim=1)
        check(torch.isfinite(cos).all() and (ratio-1).abs().max()<.005,"Z11 changed norms")
        slot["meta"]["context_residual"]=dict(mode=mode,state_sha256=self.sha,cos=cos.tolist(),
             norm_ratio=ratio.tolist(),raw_sha256=tensor_hash(z),template_sha256=self.template_sha256)
        slot["z"]=after
        return slot


class ResidualHost(template.TemplateHost):
    def __init__(self,host,c):
        validate(c)
        super().__init__(host,c)
        self.states=states(host.device,self.templates)
        self.allowed=tuple(c["routes"])

    def trace(self,row):
        base=super().trace(row)
        return dict(**base,residual=VERSION,state=self.states[base["excluded"]][1])

    def images(self,row,slots=(0,),*,cache=True,must_hit=True):
        src=super().images(row,slots,cache=cache,must_hit=must_hit)
        return ResidualRoutes(src,self.states[row["category"]],self.allowed)
