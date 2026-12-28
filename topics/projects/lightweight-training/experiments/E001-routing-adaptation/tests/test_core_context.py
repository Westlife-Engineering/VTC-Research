"""K6. Synthetic CPU tests plus opt-in training-cache replay. No model inference."""
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from lt import core_context as k6
from lt.host import Adapter, Host, WIDTH, make_slots, slot_info, tensor_hash
from lt.learn import model_hash
from lt.routes import Routes


def config(mode="cross", action="eval", **options):
    base = dict(action=action, core_context=mode, core_version=k6.VERSION, arch="m512",
                side=448, taps=[16], slots=[0], ref_k=[16], k=16, routes=["wide"])
    return {**base, **options}


def network(mode="cross", active=True):
    torch.manual_seed(42)
    base = Adapter("m512")
    torch.nn.init.normal_(base.up.weight, std=.01)
    model = k6.CoreContext(base, mode)
    if active:
        torch.nn.init.normal_(model.up.weight, std=.01)
    return model


def pair():
    gen = torch.Generator().manual_seed(18)
    def image():
        return dict(hw=(16,16), z=torch.randn(256, WIDTH, generator=gen).bfloat16(),
                    h16=torch.randn(256,4,1280,generator=gen).bfloat16())
    return Routes(image(),[image()])


def slot(m, r, control="aligned"):
    return m.slots(r,"wide",16,config(m.mode,core_control=control))[-1]


def apply(m, q):
    return m(q["z"],q["extra"])


class Synthetic(unittest.TestCase):
    def test_identity_and_update(self):
        r = pair()
        initial = set()
        for mode in k6.MODES:
            m = network(mode,False)
            initial.add(model_hash(m))
            self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad),458752)
            self.assertIn(mode,m.name)
            q = m.slots(r,"wide",16,config(mode,"train"))[-1]
            y = apply(m,q)
            self.assertTrue(torch.equal(y,m.base(q["z"])))
            self.assertTrue(q["extra"].requires_grad)
            y.float().square().mean().backward()
            self.assertGreater(m.up.weight.grad.norm(),0)
            self.assertEqual(m.down.weight.grad.norm(),0)
            with torch.no_grad():
                m.up.weight.add_(m.up.weight.grad, alpha=-1.)
            m.zero_grad(set_to_none=True)
            apply(m,slot(m,r)).float().square().mean().backward()
            for p in (m.up.weight,m.down.weight):
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(p.grad.norm(),0)
            self.assertTrue(all(p.grad is None and not p.requires_grad for p in m.base.parameters()))
        self.assertEqual(len(initial),1)

    def test_no_predecessors(self):
        r = pair()
        r.wide = [1.]*256
        m = network()
        q = slot(m,r)
        self.assertEqual(q["idx"].tolist(),list(range(16)))
        self.assertEqual(q["meta"]["core_context"]["keys"],list(range(16,64)))
        self.assertTrue(torch.equal(apply(m,q),m.base(q["z"])))
        q["extra"].sum().backward()
        for p in (m.up.weight,m.down.weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertEqual(p.grad.norm(),0)
        self.assertGreater(slot(m,r,"reverse")["extra"].norm(),0)

    def test_causal_values(self):
        m = network()
        r = pair()
        ids,keys = list(range(16)),list(range(16,64))
        ids[1], keys[0] = keys[0],ids[1]
        ids.sort()
        z,v = r.z[ids],r.z[keys]
        u,w = m.residual(z,v,ids,keys)
        self.assertEqual(w[0].sum(),0)
        self.assertTrue(torch.equal(w[1:,0],torch.ones(15)))
        self.assertEqual(w[:,1:].abs().sum(),0)
        v[1:].zero_()
        self.assertTrue(torch.equal(m.residual(z,v,ids,keys)[0],u))
        v.zero_()
        self.assertEqual(m.residual(z,v,ids,keys)[0].abs().sum(),0)

    def test_donor_interventions(self):
        m,r = network(),pair()
        q = slot(m,r)
        y = apply(m,q)
        self.assertTrue(torch.equal(apply(m,slot(m,r,"off")),m.base(q["z"])))
        for control in ("shuffle","reverse","position"):
            x = slot(m,r,control)
            self.assertNotEqual(x["meta"]["core_context"]["attention_sha256"],
                                q["meta"]["core_context"]["attention_sha256"])
            self.assertEqual(x["meta"]["core_context"]["donor_sha256"],
                             q["meta"]["core_context"]["donor_sha256"])
            self.assertFalse(torch.equal(apply(m,x),y))
            self.assertTrue(torch.equal(x["extra"],slot(m,r,control)["extra"]))
        for n in range(2,49):
            order = k6._permutation(n)
            self.assertEqual(sorted(order[:n]),list(range(n)))
            self.assertTrue(all(i!=j for i,j in enumerate(order[:n])))

    def test_explicit_shuffle(self):
        # A literal reordering of K/V pairs independently in each causal prefix.
        m,r = network(),pair()
        q = slot(m,r,"shuffle")
        core = q["idx"].tolist()
        keys = q["meta"]["core_context"]["keys"]
        h = F.normalize(m.down(r.z[core+keys].float()),dim=-1)
        for i,anchor in enumerate(core):
            n = sum(j<anchor for j in keys)
            if n==0:
                self.assertEqual(q["extra"][i].norm(),0)
                continue
            positions = k6._permutation(n)[:n]
            v = h[16:16+n][sorted(range(n),key=positions.__getitem__)]
            cost = torch.tensor([(abs(j//16-anchor//16)+abs(j%16-anchor%16))/4 for j in keys[:n]])
            weight = (8*(h[i]@v.T)-cost).softmax(0)
            torch.testing.assert_close(m.up(8*(weight@v)),q["extra"][i],atol=1e-6,rtol=1e-5)

    def test_controls_without_donors(self):
        r = pair()
        core = r.route("wide",16)
        original = tensor_hash(r.z)
        keep = core["idx"].tolist()
        other = deepcopy(r)
        other.z[[i for i in range(256) if i not in keep]] = 0
        other.wide = [float(i in keep) for i in range(256)]
        for mode in k6.MODES:
            m = network(mode)
            q, t = slot(m,r), slot(m,other)
            self.assertEqual(torch.equal(q["extra"],t["extra"]),mode not in k6.EXTERNAL)
            if mode=="project":
                direct = m.up(8*F.normalize(m.down(q["z"].float()),dim=-1))
                torch.testing.assert_close(direct,q["extra"],atol=1e-6,rtol=1e-5)
            if mode=="self":
                self.assertFalse(torch.equal(q["extra"],slot(network("project"),r)["extra"]))
        self.assertEqual(original,tensor_hash(r.z))

    def test_pack_and_mass(self):
        r, m = pair(), network()
        baseline = make_slots(r,"wide",16,[16])
        cfg = config(mass_base="wide",routes=list(k6.MASS_ARMS))
        slots = m.slots(r,"wide",16,cfg)
        self.assertEqual(slot_info(baseline)[0],slot_info(slots)[0])
        self.assertEqual(slots[1]["sources"],baseline[1]["sources"])
        self.assertTrue(torch.equal(slots[1]["z"],baseline[1]["z"]))
        tokens = torch.zeros(525,dtype=torch.long)
        pos = torch.arange(len(tokens)).repeat(3,1)
        spans = [(0,2),(258,262),(518,525)]
        host = SimpleNamespace(device="cpu",n=256,model=SimpleNamespace(
            get_input_embeddings=lambda:torch.nn.Embedding(1,WIDTH,dtype=torch.bfloat16)),
            text=SimpleNamespace(encode=lambda *args:(tokens,pos,spans,[3,4],None)))
        question = dict(prompt="test",letters=["A","B"])
        x,p,_,vision = Host.pack(host,slots,question,m)
        _,native,_,regions = Host.pack(host,baseline,question,m.base)
        self.assertEqual(vision,regions)
        self.assertEqual(len(x),len(tokens)-512+32)
        self.assertTrue(torch.equal(p,native))
        self.assertEqual(slot_info(slots)[1]["adapted_sha256"],tensor_hash(apply(m,slots[1])))
        loss = sum(Host.pack(host,slots,question,m)[0].float().square().mean() for _ in range(3))
        loss.backward()
        self.assertGreater(m.up.weight.grad.norm(),0)
        self.assertGreater(m.down.weight.grad.norm(),0)

    def test_reload(self):
        r, trained = pair(),network()
        stream = io.BytesIO()
        torch.save(dict(arch=trained.name,weights=trained.state_dict()),stream)
        stream.seek(0)
        checkpoint = torch.load(stream,map_location="cpu",weights_only=True)
        reloaded = k6.model(Adapter("m512"),checkpoint,config(),"cpu")
        self.assertEqual(model_hash(trained),model_hash(reloaded))
        self.assertTrue(torch.equal(apply(trained,slot(trained,r)),apply(reloaded,slot(reloaded,r))))
        with self.assertRaises(AssertionError):
            k6.model(Adapter("m512"),checkpoint,config("self"),"cpu")
        start = k6.model(Adapter("m512"),dict(arch="m512",weights=trained.base.state_dict()),
                         config(action="train"),"cpu")
        self.assertEqual(model_hash(start.base),model_hash(trained.base))
        self.assertEqual(start.up.weight.norm(),0)

    def test_configuration(self):
        m,r = network(),pair()
        c = config(routes=["wide__"+a for a in k6.CONTROLS])
        for name in c["routes"]:
            self.assertTrue(torch.equal(m.slots(r,name,16,c)[1]["extra"],slot(m,r,name[6:])["extra"]))
        for change in (dict(core_version="v0"),dict(k=64),dict(slots=[0,1]),dict(taps=[8,16]),
                       dict(feature="map"),dict(mass_base="wide",routes=["wide__inner4"]),
                       dict(core_context="project",core_control="shuffle"),dict(core_control="swap"),
                       dict(action="train",core_control="off")):
            with self.assertRaises(ValueError):
                k6.validate(config(**change))
        with self.assertRaises(ValueError):
            m.slots(Routes(r.q,[]),"wide",16,config())


    def test_equal_weights_and_input_gradients(self):
        r = pair()
        r.z.requires_grad_()
        r.refs[0]["z"].requires_grad_()
        r.q["h16"].requires_grad_()
        _, native = make_slots(r,"wide",16,[16])
        weights,outputs,grads = set(),set(),set()
        for mode in k6.MODES:
            m = network(mode)
            weights.add(model_hash(m))
            q = m.slots(r,"wide",16,config(mode,"train"))[1]
            self.assertTrue(torch.equal(q["idx"],native["idx"]) and torch.equal(q["z"],native["z"]))
            self.assertFalse(q["z"].requires_grad)
            y = apply(m,q)
            outputs.add(tensor_hash(y))
            self.assertFalse(torch.equal(y,m.base(native["z"])))
            y.float().square().mean().backward()
            self.assertTrue(all(x.grad is None for x in [r.z,r.q["h16"],r.refs[0]["z"],*m.base.parameters()]))
            grads.add((tensor_hash(m.up.weight.grad),tensor_hash(m.down.weight.grad)))
        self.assertEqual((len(weights),len(outputs),len(grads)),(1,5,5))

    def test_reads_only_allowed_features(self):
        r = pair()
        core = list(range(48,64))
        keys = list(range(24))+list(range(128,152))
        for mode,ctl in [("cross",a) for a in k6.CONTROLS if a!="off"] + [
                ("both","aligned"),("future","aligned")]:
            m = network(mode)
            v = r.z[keys].clone().requires_grad_()
            u,w = m.residual(r.z[core],v,core,keys,ctl)
            u.square().sum().backward()
            expected = torch.tensor([mode=="both" or ((j>48) if mode=="future" or ctl=="reverse"
                                     else (j<48)) for j in keys])
            self.assertTrue(torch.equal(w[0]>0, expected))
            self.assertTrue(torch.equal(v.grad.norm(dim=1)>0,expected))
            torch.testing.assert_close(w.sum(1),torch.ones(16))


    def test_partition_and_empty_future(self):
        keys = list(range(16,64))
        for core in (list(range(16)),list(range(64,80)),list(range(8))+list(range(128,136))):
            prev,all_keys,later = [k6.geometry(core,keys,name,"aligned","cpu")[0]
                                   for name in ("cross","both","future")]
            self.assertTrue(all_keys.all() and torch.equal(prev^later,all_keys))
            invalid = keys[:-1]+[core[-1]]
            with self.assertRaises(ValueError):
                k6.geometry(core,sorted(invalid),"both","aligned","cpu")
        r = pair()
        r.wide = [float(i) for i in range(256)]
        m = network("future")
        q = slot(m,r)
        q["extra"].sum().backward()
        self.assertTrue(torch.equal(apply(m,q),m.base(q["z"])))
        self.assertTrue(all(p.grad.norm()==0 for p in (m.up.weight,m.down.weight)))
        self.assertGreater(slot(network("both"),r)["extra"].norm(),0)
        for mode in ("both","future"):
            other = network(mode)
            self.assertTrue(torch.equal(apply(other,slot(other,r,"off")),other.base(q["z"])))
            c = config(mode,routes=["wide__aligned","wide__off"])
            for name in c["routes"]:
                self.assertTrue(torch.equal(other.slots(r,name,16,c)[1]["extra"],slot(other,r,name[6:])["extra"]))
            for wrong in ("reverse","shuffle","position"):
                with self.assertRaises(ValueError):
                    k6.validate(config(mode,core_control=wrong))
                with self.assertRaises(ValueError):
                    k6.validate(config(mode,routes=["wide__"+wrong]))
            with self.assertRaises(ValueError):
                k6.validate(config(mode,core_version="core-context-v1"))

    def test_future_is_reversal_at_identical_weights_only(self):
        r = pair()
        cross,future = [network(name,False) for name in ("cross","future")]
        for m in (cross,future):
            q = m.slots(r,"wide",16,config(m.mode,"train"))[-1]
            apply(m,q).float().square().mean().backward()
            with torch.no_grad():
                m.up.weight.add_(m.up.weight.grad,alpha=-1.)
        self.assertNotEqual(model_hash(cross),model_hash(future))
        a,b = slot(cross,r,"reverse"),slot(future,r)
        self.assertFalse(torch.equal(apply(cross,a),apply(future,b)))
        state = dict(arch=cross.name,weights=cross.state_dict())
        with self.assertRaises(AssertionError):
            k6.model(Adapter("m512"),state,config("future"),"cpu")
        future.load_state_dict(cross.state_dict(),strict=True)  # Deliberate arithmetic test only.
        b = slot(future,r)
        self.assertTrue(torch.equal(apply(cross,a),apply(future,b)))
        self.assertTrue(torch.equal(a["extra"],b["extra"]))
        x,y = [v["meta"]["core_context"] for v in (a,b)]
        for key in ("donor_sha256","keys","attention_sha256"):
            self.assertEqual(x[key],y[key])
        self.assertEqual((x["mode"],x["control"]),("cross","reverse"))
        self.assertEqual((y["mode"],y["control"]),("future","aligned"))


@unittest.skipUnless(os.environ.get("K6_TUNE")=="1","optional training-only cache replay")
class Tune(unittest.TestCase):
    def test_learn_entry(self):
        from lt.learn import frozen_init,inputs
        from lt.data import load_rows
        from lt.locks import ROOT,digest
        from lt.routes_map_extract import load
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],"")
        self.assertLessEqual(len(os.sched_getaffinity(0)),4)
        path = ROOT/"manifests/tune.jsonl"
        self.assertEqual(digest(path),"05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d")
        row = load_rows(path)[0]
        self.assertEqual((row["role"],row["support_role"]),("train","train"))
        q = load(row["view_id"],row["image_sha256"])[0]
        r = load(row["support_view_ids"][0],row["support_sha256s"][0])[0]
        parent = Path(json.loads((Path(os.environ["LT_EXP"])/"configs/k2.json").read_text())["jobs"][0]["init"])
        self.assertEqual(parent.parent.name,"20261228T001635Z-gpu41-14e7e677382b426f89ace6e3cc7948c9")
        self.assertEqual(parent.name,"step-00384.pt")
        reg = json.loads((Path(os.environ["LT_EXP"])/"results/runs"/(parent.parent.name+".json")).read_text())
        self.assertEqual(reg["status"],"passed")
        ledger = parent.parent/"evidence.json"
        self.assertEqual(digest(ledger),reg["evidence"][0]["sha256"])
        expected = json.loads(ledger.read_text())[parent.name]["sha256"]
        pair,grads = Routes(q,[r]),{}
        for mode in k6.MODES:
            torch.manual_seed(42)
            c = config(mode,"train",init=str(parent),init_sha256=expected)
            model = frozen_init(c,SimpleNamespace(device="cpu"))
            result = inputs(pair,"wide",16,c,model)[1]
            self.assertEqual(model_hash(model),"c9053de98220daac49772ff4548d23508b8c73fb649abbc60defad291f3995e3")
            self.assertEqual(tensor_hash(result["z"]),"b6ce825f427956b0791635fcc45a8c8113279f07eadfbd47cc61f88ec51eec7d")
            y = apply(model,result)
            self.assertTrue(torch.equal(y,model.base(result["z"])))
            y.float().square().mean().backward()
            self.assertEqual(model.down.weight.grad.norm(),0)
            grads[mode] = float(model.up.weight.grad.norm())
            self.assertGreater(grads[mode],0)
            c = config(mode,"eval",routes=list(k6.MASS_ARMS),mass_base="wide")
            eval_slot = inputs(pair,"wide",16,c,model.eval())[1]
            self.assertTrue(torch.equal(result["extra"],eval_slot["extra"]))
        print("K6 learn first example",grads,flush=True)

    @torch.no_grad()
    def test_tune(self):
        from collections import Counter
        from lt.data import load_rows
        from lt.locks import ROOT, digest
        from lt.routes_map_extract import load
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],"")
        self.assertLessEqual(len(os.sched_getaffinity(0)),4)
        path = ROOT/"manifests/tune.jsonl"
        self.assertEqual(digest(path),"05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d")
        rows = load_rows(path)
        self.assertEqual(len(rows),384)
        exp = Path(os.environ["LT_EXP"])
        parent = Path(json.loads((exp/"configs/k2.json").read_text())["jobs"][0]["init"])
        self.assertEqual(parent.parent.name,"20261228T001635Z-gpu41-14e7e677382b426f89ace6e3cc7948c9")
        reg = json.loads((exp/"results/runs"/(parent.parent.name+".json")).read_text())
        self.assertEqual(reg["status"],"passed")
        ledger = parent.parent/"evidence.json"
        self.assertEqual(digest(ledger),reg["evidence"][0]["sha256"])
        self.assertEqual(digest(parent),json.loads(ledger.read_text())[parent.name]["sha256"])
        state = torch.load(parent,map_location="cpu",weights_only=False)
        self.assertEqual(state["step"],384)
        torch.manual_seed(42)
        m = k6.model(Adapter("m512"),state,config(action="train"),"cpu")
        self.assertEqual(model_hash(m.base),reg["acceptance"]["model_hash"])
        support = lru_cache(maxsize=120)(load)
        receipt,previous = sha256(),sha256()
        count = Counter()
        trial = deepcopy(m)
        torch.nn.init.normal_(trial.up.weight,std=.01)
        compare = {mode:network(mode).eval() for mode in ("both","future")}
        for other in compare.values():
            other.load_state_dict(trial.state_dict())
        per_batch,per_future = [],[]
        for ix,row in enumerate(rows):
            self.assertEqual((row["role"],row["support_role"]),("train","train"))
            query,qid,qsha = load(row["view_id"],row["image_sha256"])
            ref,rid,rsha = support(row["support_view_ids"][0],row["support_sha256s"][0])
            r = Routes(query,[ref])
            ordinary,core = make_slots(r,"wide",16,[16])
            ref_in,q = m.slots(r,"wide",16,config(action="train"))
            self.assertEqual(slot_info([ordinary]),slot_info([ref_in]))
            self.assertTrue(torch.equal(core["z"],q["z"]) and torch.equal(core["idx"],q["idx"]))
            self.assertTrue(torch.equal(apply(m,q),m.base(core["z"])))
            dense = r.route("wide",64)["idx"].tolist()
            ids = core["idx"].tolist()
            info = q["meta"]["core_context"]
            keys = info["keys"]
            self.assertEqual(sorted(ids+keys),dense)
            n = torch.tensor([sum(j<i for j in keys) for i in ids])
            count["no_key"] += int((n==0).sum())
            count["one_key"] += int((n==1).sum())
            count["all_empty"] += int(n.max()==0)
            count["edges"] += int(n.sum())
            if ix%8==0:
                per_batch.append(0)
                per_future.append(0)
            count["no_future"] += int((n==48).sum())
            count["one_future"] += int((n==47).sum())
            count["empty_future"] += int(n.min()==48)
            count["future_edges"] += int((48-n).sum())
            per_future[-1] += int((n<48).sum())
            per_batch[-1] += int((n>0).sum())
            y = apply(trial,slot(trial,r))
            signatures = []
            for ctl in ("shuffle","position","reverse","off"):
                u = apply(trial,slot(trial,r,ctl))
                changed = (u!=y).any(1)
                if ctl in ("position","shuffle"):
                    self.assertFalse((changed & (n<=1)).any())
                if ctl=="off":
                    self.assertTrue(torch.equal(u,m.base(core["z"])))
                count[ctl+"_changed"] += int(changed.sum())
                count[ctl+"_images"] += int(changed.any())
                signatures.append(tensor_hash(u))
            previous.update(json.dumps([qid,qsha,rid,rsha,ids,dict(info,version="core-context-v1"),
                                        tensor_hash(y),signatures],sort_keys=True).encode())
            for mode,other in compare.items():
                endpoint = slot(other,r)
                meta = endpoint["meta"]["core_context"]
                self.assertEqual(meta["keys"],keys)
                self.assertEqual(meta["additional"],48)
                self.assertEqual(meta["donor_sha256"],info["donor_sha256"])
                sig = tensor_hash(apply(other,endpoint))
                if mode=="future":
                    self.assertEqual(sig,signatures[2])
                signatures.append(sig)
            receipt.update(json.dumps([qid,qsha,rid,rsha,ids,info,tensor_hash(y),signatures],
                                      sort_keys=True).encode())
        self.assertEqual(previous.hexdigest(),"f31fb445ea99177b9bdb08cd8f85ca48cd56cd275dc6b339396db6f2ff0156b2")
        self.assertEqual(count["edges"]+count["future_edges"],384*16*48)
        self.assertGreater(min(per_future),0)
        self.assertGreater(min(per_batch),0)
        for ctl in ("position","shuffle","reverse","off"):
            self.assertGreater(count[ctl+"_changed"],0)
        print("K6 tune 384",dict(count),"min_active_per_batch",min(per_batch),min(per_future),
              "sha256",receipt.hexdigest(),flush=True)


if __name__=="__main__":
    unittest.main()

