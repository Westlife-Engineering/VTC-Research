"""One compact prefix; intervention on the residual only, with exact original heat checks."""
import sys
from dataclasses import replace
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT, save, expired, parent_file
from scorecard import read, parents
from contrast.score import P
from evidence.verify import groups
from reexpand.stage import Stage,Route,apply,early_values,Tap
from roles.data import load_rgb
from fastpixels import device_rgb, prepare
from smalltower.service import upload
from smalltower.encoder import Small
from smalltower.peaks import PeakBank,raster
from subpatch.online import grid
from peakspace.peaks import select

TYPES = "ORZM"
MODES = ("OO","RO","OR","RR","ZO","OZ","ZZ","MO","OM","MM")
STOPS = (11,12)


def pack(state,fine,outer,x):
    out = state.new_empty((1,3136,384))
    out.index_copy_(1,fine,state[:,1:1+len(fine)])
    out.index_copy_(1,outer.flatten(),x.reshape(1,-1,384))
    return torch.cat((state[:,:1],out),1)


class Branch(Stage):
    def alternatives(self,state,archive,fine,outer,phase):
        g,ref = archive
        original = self.layout.unfold(state,archive,fine,outer)
        roll = self.layout.unfold(state,(g.roll(1,2),ref),fine,outer)
        z = state[:,1+len(fine):].unsqueeze(2).expand(-1,-1,4,-1)
        empty = pack(state,fine,outer,z)
        def unpack(x):
            return x[:,1:].index_select(1,outer.flatten()).view(1,len(outer),4,384)
        y = unpack(original).float()
        avg = y.mean(2,keepdim=True)
        flat = pack(state,fine,outer,avg.to(state.dtype).expand_as(z))
        metrics = [((a.float()-b.float())**2).mean() for a,b in
                   ((y,avg),(avg,z),(unpack(flat),z),(unpack(roll),y.roll(1,2)))]
        return [original,roll,empty,flat],metrics

    def pick(self,priority):
        return self.layout.indices(priority)

    def encode(self,pixels):
        net = self.tower.network
        x = apply(net,net.embeddings(self.tower.normalize(pixels)),0,3)
        h = self.tower.tap(x,784)
        u = F.normalize(h.float(),dim=-1)
        vals = torch.bmm(u,self.early.transpose(1,2)).view(784,4,8,4)
        vals.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        fine,outer,phase = self.pick((1-vals.amax((2,3))).amax(1))
        compact,archive = self.layout.fold(x,fine,outer,phase)
        shared = apply(net,compact,3,11,self.bias)
        restored,metrics = self.alternatives(shared,archive,fine,outer,phase)
        # Fine rows and CLS must be exactly the same as the common compact fragment.
        ix = torch.cat((fine.new_zeros(1),1+fine))
        mismatch = [(s.index_select(1,ix)!=shared[:,:1+len(fine)]).sum() for s in restored]
        output = torch.stack([torch.stack([self.tower.tap(s,784),self.tower.tap(apply(net,s,11,12),784)]) for s in restored])
        return output,h,fine,outer,torch.stack(metrics),torch.stack(mismatch)


def compare(new,old):
    assert new.shape==old.shape
    assert all(len(np.intersect1d(a,b))==196*4 for a,b in zip(new,old,strict=True))


def validate(v,changed):
    assert not changed.any()
    assert np.isfinite(v).all() and v[-1]==0


def experiment(p,prog,tap,original,probe,types=TYPES,modes=MODES):
    rows,h,_,refs = groups(p)
    items = (rows+h)[:20] if probe else rows+h
    ids = [r["id"] for r in items]
    imgs = [device_rgb(load_rgb(r)) for r in refs]
    prog.early.copy_(early_values(tap,imgs))
    reference,selected,quality = [],[],[]
    for j,rgb in enumerate(imgs):
        prog.exclude[j] = True
        x,_,fine,_,v,bad = upload(prog,rgb)
        prog.exclude[j] = False
        validate(v.cpu().numpy(),bad.cpu().numpy())
        quality.append(v.cpu().numpy())
        reference.append(x.clone())
        selected.append(fine.cpu().numpy().astype(np.uint16))
    bank = {(c,l):PeakBank(torch.stack([z[i,d] for z in reference]),784,tile=0)
            for i,c in enumerate(types) for d,l in enumerate(STOPS)}
    lookup = grid(784)[1]
    refkeep = np.stack(selected)
    keep = []
    rev = []
    data = {str(l)+mode:[] for l in STOPS for mode in modes}
    if "R" in types:
        data.update({str(l)+mode:[] for l in STOPS for mode in ("uO","uR")})
    stress = hasattr(prog,"parity")
    if stress:
        assert len(prog.note)==8
    original_path = {}
    for l,job in zip(STOPS,original,strict=True):
        meta = read(job,p+".json")
        assert meta["ids"][:len(ids)]==ids and meta["refs"]==[r["id"] for r in refs]
        route = replace(prog.route,stop=l)
        with np.load(parent_file(job,p+".npz")) as f:
            def raw(k):
                return f[route.name+"."+k]
            if stress:
                compare(refkeep,raw("refs"))
            else:
                np.testing.assert_array_equal(raw("refs"),refkeep)
            original_path[l] = {k:raw(k)[:len(ids)] for k in ("kept","field","ix","third")}
    assert not prog.exclude.any()
    for j,r in enumerate(items):
        expired()
        out,third,fine,outer,v,bad = upload(prog,device_rgb(load_rgb(r)))
        validate(v.cpu().numpy(),bad.cpu().numpy())
        quality.append(v.cpu().numpy())
        keep.append(fine.cpu().numpy().astype(np.uint16))
        undo = torch.arange(3136,device="cuda")
        undo[outer.flatten()] = outer.roll(-1,1).flatten()
        rev.append(undo.cpu().numpy().astype(np.uint16))
        for d,l in enumerate(STOPS):
            q = [F.normalize(z[d].float().view(-1,384),dim=1) for z in out]
            def record(key,dist):
                b = bank["O",l]
                score,_,peak = b.choose(dist,"far32")
                pos = lookup.index_select(0,peak)
                t = F.normalize(third.view(-1,384).index_select(0,pos).float(),dim=1).half()
                data[str(l)+key].append((raster(dist,56).cpu().numpy(),peak.cpu().numpy(),t.cpu().numpy()))
            for mode in modes:
                u,w = mode
                dist = bank[w,l].whole(q[types.index(u)])
                record(mode,dist)
                if u=="R":
                    restored = raster(dist,56).index_select(0,undo).index_select(0,bank[w,l].reverse)
                    record("u"+w,restored)
    if hasattr(prog,"flush"):
        prog.flush(p,len(items))
    dump = dict(fine=np.stack(keep),ref=refkeep,undo=np.stack(rev),checks=np.stack(quality))
    for key,records in data.items():
        field,ix,third = map(np.stack,zip(*records,strict=True))
        np.testing.assert_array_equal(select(field,56,"far32").positions,ix)
        if key[2:]=="OO" and stress:
            compare(dump["fine"],original_path[int(key[:2])]["kept"])
        if key[2:]=="OO" and not stress:
            old = original_path[int(key[:2])]
            for check,expected in ((field,old["field"]),(ix,old["ix"]),(third,old["third"]),(dump["fine"],old["kept"])):
                np.testing.assert_array_equal(check,expected)
        assert np.isfinite(field).all()
        dump[key+".field"] = field
        dump[key+".ix"] = ix.astype(np.uint16)
        dump[key+".third"] = third
    np.savez(OUT/(p+".npz"),**dump)
    save(p+".json",dict(ids=ids,refs=meta["refs"]))
    print(p,len(ids),np.mean(dump["checks"],axis=0),flush=True)
    return len(ids)


@torch.inference_mode()
def main(kind=Branch,types=TYPES,modes=MODES):
    asset,one,two,prior = parents()[:4]
    for l,job in zip(STOPS,(one,two),strict=True):
        assert job in read(prior)["sources"] and read(job)["batch"]==f"v3_11_{l}"
        assert read(job)["asset"]==asset
    k = int(sys.argv[1])
    r = Route(784,12,3,11,k,"phase" if k==98 else "mean")
    assert k in (98,392)
    pilot = "probe" in sys.argv
    prepare((784,))
    tower = Small(asset)
    tap = Tap(tower,3)
    stage = kind(tower,r)
    n = sum(experiment(p,stage,tap,(one,two),pilot,types,modes) for p in (P[:1] if pilot else P))
    assert n==(20 if pilot else 774)
    save("summary.json",dict(k=k,rep=r.rep,types=types,modes=modes,checks=n,nfit=16,probe=pilot,
         original=[one,two],review=prior,fit=read(one)["fit"],parity=getattr(stage,"parity",None),peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
