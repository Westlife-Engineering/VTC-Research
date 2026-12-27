"""Reject complete-column swaps, changes to the selected dose and cross-donor mistakes."""
from copy import deepcopy
from dataclasses import dataclass
import unittest

import torch

import anchor_dose as dose
from anchor_dose_verify import KEYS, check_blocks
from anchor_dose_worker import view
from anchor_dose_study import add
from stage_anchor_dose import ARM
from runio import sha_tensor
from test_anchor_dose_stats import sample


@dataclass
class Prompt:
    hidden: torch.Tensor
    query: torch.Tensor
    qpos: torch.Tensor


class Fixture(unittest.TestCase):
    def grid(self,kind):
        q=torch.arange(576*5,dtype=torch.float32).view(576,5).div(128).bfloat16()
        p=Prompt(torch.cat((q[:15],q,q[-22:]))[None],q,torch.arange(15,591))
        ids=list(range(0,576,3))
        pairs={"few":[[0,6],[9,15],[1,2]],"empty":[[1,2]],"full":list(zip(ids[::2],ids[1::2]))}[kind]
        pair=dict(treated=[i for i,j in pairs],control=[j for i,j in pairs])
        anchors,_,_=dose.make(q,torch.flip(q,[0]),pairs,ids)
        anchors["Q"]=q
        validate,_,_=dose.rebuild(q,torch.flip(q,[0]),pairs,ids)
        validate["Q"]=q
        sources={"T":q+17.,"C":-q,"Q":q}
        inner=sorted(set(ids)&set(pair["treated"]+pair["control"]))
        outer=sorted(set(ids)-set(inner))
        blocks,scores={},{}
        expected=dict(k=len(outer))
        for key in KEYS:
            x,blocks[key]=view(p,ids,pair,anchors[key[0]],sources[key[1]])
            expected_input=q.clone()
            expected_input[inner]=validate[key[0]][inner]
            expected_input[outer]=sources[key[1]][outer]
            scores[key]=dict(active_sha=sha_tensor(expected_input[ids]))
            self.assertEqual(sha_tensor(x.hidden[0,x.qpos[ids]]),scores[key]["active_sha"])
            self.assertTrue(torch.equal(p.hidden[0,:15],x.hidden[0,:15]))
            self.assertTrue(torch.equal(p.hidden[0,-22:],x.hidden[0,-22:]))
        for b,source in (("T","treated"),("C","control"),("Q","base")):
            expected[source]=dict(active_sha=sha_tensor(sources[b][outer])) if outer else None
        new=dict(blocks=blocks,scores=scores)
        prior=dict(blocks=deepcopy(blocks))
        args=new,validate,inner,outer,dict(drop=dict(R=expected)),prior
        check_blocks(*args)
        return args

    def test_identity_and_no_periphery(self):
        self.grid("empty")
        self.grid("full")

    def test_direction_swap(self):
        args=self.grid("few")
        for k in ("blocks","scores"):
            v=args[0][k]
            for b in "QCT":
                v["T"+b],v["t"+b]=v["t"+b],v["T"+b]
        with self.assertRaises(AssertionError):
            check_blocks(*args)

    def test_columns_relabelled_with_prior(self):
        args=self.grid("few")
        for v in (args[0]["blocks"],args[0]["scores"],args[-1]["blocks"]):
            for a in "QTtCc":
                v[a+"T"],v[a+"C"]=v[a+"C"],v[a+"T"]
        with self.assertRaises(AssertionError):
            check_blocks(*args)

    def test_join(self):
        image=sample("a",0)
        row=dict(id=image["id"],role="A",arm=ARM,branch=image["branch"],
                 base=dict(position_hash="x",score=image["base"]["R"]),swaps=[])
        for j,s in enumerate(image["swaps"]):
            values=dict(s["dose"],QQ=image["base"]["R"],QT=s["treated_scores"]["R"]["common"],
                        QC=s["control_scores"]["R"]["common"])
            scores={k:dict(score=v,yes=min(v,0.),no=-max(v,0.),position_hash="x") for k,v in values.items()}
            row["swaps"].append(dict(status="ok",scores=scores,energy=s["dose_energy"],donor=j,normal=1-j))
        original=deepcopy(image)
        for s in image["swaps"]:
            del s["dose"],s["dose_energy"]
        self.assertEqual(add([image],[row]),dict(images=1,replayed=5,crossed=24,skipped=0))
        self.assertEqual(image,original)
        for change in ("normal","score","wrong_position","missing"):
            bad=deepcopy(row)
            swaps=bad["swaps"]
            if change=="normal":
                swaps[1]["normal"]=1
            elif change=="score":
                swaps[0]["scores"]["QT"].update(yes=0.,no=-100.,score=100.)
            elif change=="wrong_position":
                swaps[0]["scores"]["cT"]["position_hash"]="y"
            else:
                del swaps[0]["scores"]["cC"]
            with self.assertRaises(AssertionError):
                add([image],[bad])
