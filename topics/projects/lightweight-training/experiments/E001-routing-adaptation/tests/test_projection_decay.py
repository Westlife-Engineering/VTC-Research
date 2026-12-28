"""CPU tests. Opt into reading exactly the two V3 mixed training parents."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import gzip
from io import StringIO
import json
import math
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
from torch import nn

from lt import projection_decay as pd
from lt.data import load_rows


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.name = "tiny"
        self.base = nn.Module()
        self.base.down = nn.Linear(3,2)
        self.base.up = nn.Linear(2,3)
        self.base.requires_grad_(False)
        self.down = nn.Linear(3,2)
        self.up = nn.Linear(2,3)
        self.content_down = nn.Linear(3,2)
        self.content_up = nn.Linear(2,3,bias=False)


def gradients(m, step):
    for i,p in enumerate(pd.params(m).values()):
        p.grad = torch.full_like(p,math.sin(i+step)+2)


def prefix():
    torch.manual_seed(42)
    m = Tiny()
    opt, sched = pd.optimizer(m,pd.LR)
    for step in range(1,pd.FORK+1):
        gradients(m,step)
        opt.step()
        sched.step()
    return m, opt, sched


class Schedules(unittest.TestCase):
    def test_rates(self):
        for cell in pd.CELLS:
            for key,mode in zip(pd.GROUPS,cell,strict=True):
                plan = [pd.rates(cell,i)[key] for i in range(145,193)]
                if mode == "K":
                    self.assertEqual(plan,[.001]*48)
                else:
                    self.assertEqual(sum(r > 0 for r in plan),47)
                    self.assertTrue(all(a>b for a,b in zip(plan,plan[1:])))
                    self.assertEqual(plan[-1],0.)
                    self.assertAlmostEqual(sum(plan),.0235)
        for cell, step in (("DK",144),("KD",193),("XX",145)):
            with self.assertRaises(ValueError):
                pd.rates(cell,step)

    def test_all_updates(self):
        parent, original, clock = prefix()
        forks = {}
        for cell in pd.CELLS:
            m = deepcopy(parent)
            opt,sched = pd.optimizer(m,pd.LR)
            opt.load_state_dict(deepcopy(original.state_dict()))
            sched.load_state_dict(clock.state_dict())
            pd.bind(m,opt,sched,cell)
            self.assertTrue(pd.st.identical(opt.state_dict()["state"],original.state_dict()["state"]))
            forks[cell] = m,opt,sched
        for step in range(145,193):
            gradients(parent,step)
            original.step()
            clock.step()
            for cell,(m,opt,sched) in forks.items():
                gradients(m,step)
                before = deepcopy(opt.state_dict()["state"])
                stats = pd.update(m,opt,sched,cell,step)
                for k,mode in zip(pd.GROUPS,cell,strict=True):
                    self.assertEqual(stats["groups"][k]["update_norm"] > 0,mode == "K" or step < 192)
                    for name in pd.GROUPS[k]:
                        p = pd.params(m)[name]
                        i = (pd.MAP+pd.CONTENT).index(name)
                        self.assertEqual(opt.state[p]["step"].item(),step)
                        self.assertFalse(pd.st.identical(opt.state[p],before[i]))
                        self.assertTrue(pd.st.identical(opt.state[p],original.state_dict()["state"][i]))
                        if mode == "K":
                            self.assertTrue(pd.st.identical(p,pd.params(parent)[name]))
                if cell == "KK":
                    self.assertTrue(pd.st.identical(m.state_dict(),parent.state_dict()))
                    self.assertTrue(pd.st.identical(opt.state_dict(),original.state_dict()))
                    self.assertTrue(pd.st.identical(sched.state_dict(),clock.state_dict()))
        self.assertEqual(len({pd.learn.model_hash(v[0]) for v in forks.values()}),4)

    def test_order_and_frozen(self):
        m,opt,sched = prefix()
        opt.param_groups[0]["params"].reverse()
        with self.assertRaises(ValueError):
            pd.bind(m,opt,sched,"KD")
        m.base.requires_grad_(True)
        with self.assertRaises(ValueError):
            pd.params(m)

    def test_failed_replay(self):
        for diff,exact in (({},False),({"object_ce":1},None),({"grad":1},True)):
            with self.assertRaises(ValueError):
                pd.validate(dict(differences=diff,replay_exact=exact))


class FakeHost:
    writes = hits = 0
    model = nn.Identity().eval()

    def images(self,row,slots,must_hit):
        assert must_hit and slots == [0]
        self.hits += 2
        return row["group_id"]

    def pack(self,slots,q,m):
        item = slots[-1]
        z = item["z"]
        base = m.base.up(m.base.down(z))
        projected = base + m.up(m.down(z)) + m.content_up(m.content_down(item["extra"]))
        item["adapted"] = projected.detach()
        return projected, None, [0,1]

    def logits(self,batch):
        return torch.stack([v[0][0] for v in batch])


def fake_inputs(i,route,k,c,m):
    def slot(name,n):
        return dict(idx=torch.arange(n),sources=[[j] for j in range(n)],meta=dict(name=name),
                    z=torch.tensor([[i/24.,.7,.2]]).repeat(n,1))
    return [slot("pool",16),dict(slot(route,k),extra=torch.ones(k,3))]


class TrainingLoop(unittest.TestCase):
    def test_replay_and_intervention_bounds(self):
        # The original trainer produces the independent, single-group CPU reference.
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            stack.enter_context(patch.multiple(pd,ROOT=root,FORK=2,END=5))
            stack.enter_context(patch.object(pd.learn,"frozen_init",lambda c,h:Tiny()))
            stack.enter_context(patch.object(pd.learn,"inputs",fake_inputs))
            stack.enter_context(patch.object(pd.learn,"disk",return_value=1<<40))
            for name,value in (("get_rng_state",torch.zeros(16,dtype=torch.uint8)),
                               ("set_rng_state",None),("synchronize",None),("max_memory_allocated",0)):
                stack.enter_context(patch.object(torch.cuda,name,return_value=value))
            stack.enter_context(redirect_stdout(StringIO()))
            parent = root/"runs"/"parent"
            parent.mkdir(parents=True)
            c = dict(action="train",arch="tiny",fields=list(pd.SINGLES),slots=[0],k=64,ref_k=[16],
                     routes=["quad"],lr=pd.LR,objects_per_step=8,soft_limit=1580,save_steps=[2,5],
                     parents=["parent"])
            rows = [dict(group_id=i,view_id=str(i),support_view_ids=["ref"],questions={
                f:dict(letters="AB",target=0,question_id=f"{i}-{f}") for f in pd.SINGLES})
                    for i in range(40)]
            torch.manual_seed(42)
            pd.learn.train(FakeHost(),rows,c,parent,time.monotonic())
            order = pd.read(parent/"stream.json")

            def load(d,step):
                return torch.load(d/f"step-{step:05d}.pt",map_location="cpu",weights_only=False)

            def prepare(cfg,selected):
                state = load(parent,2)
                m = Tiny()
                m.load_state_dict(state["weights"])
                origin = dict(stream=state["stream"],initial=pd.learn.model_hash(m),parent=parent.name)
                return state,load(parent,5),order,origin

            stack.enter_context(patch.object(pd,"prepare",prepare))
            for cell in pd.CELLS:
                out = root/"runs"/cell
                out.mkdir()
                cfg = dict(c,projection_decay=cell)
                pd.put(out,"config.json",cfg)
                result = pd.train(FakeHost(),rows,cfg,out,time.monotonic())
                self.assertIs(result["replay_exact"],True if cell == "KK" else None)
                self.assertEqual(result["suffix_events"],24)
                report = pd.read(out/"replay.json")
                self.assertTrue(all(report["state"][k] for k in pd.RNG))
                for block,mode in zip(pd.GROUPS,cell,strict=True):
                    self.assertEqual(report["groups"][block]["changes"],3 if mode == "K" else 2)
                path = out/"inputs.jsonl.gz"
                with gzip.open(path,"rt") as stream:
                    logs = list(map(json.loads,stream))
                initial,final,actual = load(parent,2),load(parent,5),load(out,5)
                for index,key in [(0,"adapted_sha256"),(8,"adapted_sha256"),(8,"extra_sha256"),
                                  (8,"feature_sha256"),(8,"sources"),(8,"idx")]:
                    with self.subTest(cell=cell,index=index,key=key):
                        altered = deepcopy(logs)
                        slot = altered[index]["slots"][-1]
                        slot[key] = "0"*64 if key.endswith("sha256") else slot[key][::-1]
                        with gzip.open(path,"wt") as stream:
                            for item in altered:
                                pd.dump(stream,item)
                        def replay():
                            return pd.compare(out,parent,cell,order,initial,final,actual)
                        if index == 8 and key == "adapted_sha256" and cell != "KK":
                            pd.validate(replay())
                        else:
                            with self.assertRaisesRegex(ValueError,"V3 input mismatch"):
                                replay()


@unittest.skipUnless(os.getenv("V6_CHECK_TRAIN") == "1","requires two V3 training Runs")
class TrainingFiles(unittest.TestCase):
    def test_config_and_restore(self):
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],"")
        spec = pd.read(Path("configs/v6.json"))
        rows = load_rows(pd.PANEL)
        arms = set()
        parents = {}
        for j in spec["jobs"]:
            feature,cell = j["feature"],j["projection_decay"]
            parent = pd.ROOT/"runs"/pd.PARENTS[feature][0]
            c = pd.read(parent/"config.json")
            c.update(spec["common"])
            c.update(j)
            c["parents"] = list(dict.fromkeys([*c["parents"],Path(c["init"]).parent.name]))
            pd.precheck(c)
            if feature not in parents:
                state,final,order,meta = pd.prepare(c,rows)
                self.assertEqual(len(order),1536)
                self.assertEqual(state["gpu"].numel(),16)
                self.assertEqual(state["step"],144)
                self.assertEqual(final["step"],192)
                print(feature,meta,flush=True)
                parents[feature] = state
            state = parents[feature]
            m = pd.learn.frozen_init(c,pd._CPU)
            opt,sched = pd.optimizer(m,pd.LR)
            m.load_state_dict(state["weights"])
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["scheduler"])
            self.assertTrue(pd.st.identical(state["weights"],m.state_dict()))
            self.assertTrue(pd.st.identical(state["opt"],opt.state_dict()))
            self.assertTrue(pd.st.identical(state["scheduler"],sched.state_dict()))
            pd.bind(m,opt,sched,cell)
            self.assertTrue(pd.st.identical(state["opt"]["state"],opt.state_dict()["state"]))
            arms.add((feature,cell))
        self.assertEqual(arms,{(f,k) for f in pd.PARENTS for k in pd.CELLS})
        self.assertEqual(len(spec["jobs"]),8)
        for change in [dict(lr=.002),dict(k=16),dict(slots=[1]),dict(require_cache=False),
                       dict(parents=[]),dict(projection_fork_sha256="0"*64),dict(manifests={}),
                       dict(feature="map"),dict(epochs=2),dict(resume="invalid")]:
            with self.assertRaises(ValueError):
                pd.precheck(dict(c,**change))


if __name__ == "__main__":
    unittest.main()
