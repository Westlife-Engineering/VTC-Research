"""Locked image pairing, original stimuli, and replay decisions for E002."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from real_eval.stimuli import DESIGN, DESIGN_SHA, Stimulus, unique
from ivt.spec import sha, verified_image
from s0.capture import rgb_sha256

from .editplan import _design


class Panel:
    def __init__(self, root=DESIGN, expected=DESIGN_SHA):
        self.root = Path(root)
        self.sha = expected
        self.sealed = expected!=DESIGN_SHA
        self.images,self.pairs,self.n = _design(self.root,expected)
        self.lock = json.loads((self.root/"summary.json").read_bytes())
        self.by_name = unique(self.images.values(),lambda row:row["native_image"])
        requests = [Stimulus(**r) for r in self.rows("model_requests")]
        self.questions = unique(requests,lambda r:r.question_id)
        self.by_view = defaultdict(list)
        for stim in requests:
            name = self.by_name[stim.native_image]["view_id"]
            self.by_view[name].append(stim)
        assert set(self.by_view)==set(self.images)
        assert Counter(q.kind for q in requests)==self.lock["question_counts"]
        for records in self.by_view.values():
            kinds = [q.kind for q in records]
            assert "binary" in kinds and len(set(kinds))==len(kinds)
        self.roster = tuple(self.images)
        self.quick = {r["view_id"] for r in self.rows("quick_images")} if not self.sealed else set()
        assert self.quick<=self.images.keys() and (self.sealed or len(self.quick)==8)

    def rows(self,key):
        name = key+".jsonl"
        path = self.root/name
        assert sha(path)==self.lock["files"][name]
        return [json.loads(s) for s in path.read_bytes().splitlines()]

    def selected(self,scope,index,total):
        assert 0<=index<total and scope in ("all","quick","rest")
        assert not self.sealed or scope=="all"
        names = [name for name in self.roster if scope=="all" or ((name in self.quick)==(scope=="quick"))]
        assert len(names)==2*len({self.pairs[x]["pair_id"] for x in names})
        # Keep matched physical pairs together for scheduling only.
        pairs = list(dict.fromkeys(self.pairs[x]["pair_id"] for x in names))
        chosen = set(pairs[index::total])
        assert chosen
        return [name for name in names if self.pairs[name]["pair_id"] in chosen]

    def load(self,name):
        row = self.images[name]
        rgb = verified_image(self.root/row["native_image"],row["source_sha256"])
        assert rgb.size==(1024,1024) and rgb_sha256(rgb)==row["rgb_sha256"]
        return rgb

    def mate(self,name):
        visibility = self.images[name]["visibility"]
        other = "normal" if visibility=="visible" else "visible"
        return self.images[self.pairs[name][other+"_view_id"]]


def strict(row,labels):
    value = row["raw_response"].strip()
    if labels==("Yes","No"):
        return {"yes":"Yes","no":"No"}.get(value.casefold())
    return value if value in labels else None


def replay_flags(rows,labels,threshold,band):
    """Blind to correct answers. Each comparison replays all its involved paths."""
    assert rows and math.isfinite(threshold) and math.isfinite(band) and band>=0
    reasons = set()
    if len({strict(r,labels) for r in rows})>1:
        reasons.add("generated-answer-flip")
    if len({tuple(r["generated_ids"]) for r in rows})>1:
        reasons.add("output-change")
    if any(r["option_logits"].count(max(r["option_logits"]))>1 for r in rows):
        reasons.add("option-tie")
    if labels==("Yes","No"):
        for cut,key in ((threshold,"alarm"),(0.,"zero")):
            if len({r["s"]>cut for r in rows})>1:
                reasons.add(key+"-flip")
            if any(abs(r["s"]-cut)<=band for r in rows):
                reasons.add(key+"-boundary")
    return sorted(reasons)


def replay_plan(plan,answers,labels,threshold,band):
    """Return the union over same-image paired contrasts for one question."""
    assert set(answers)==set(plan["unique"])
    groups = [("base-"+s["selector"]+"-"+str(s["divisor"]),["full",s["path_id"]])
              for s in plan["starts"]]
    for i,row in enumerate(plan["trace"]):
        if row["reason"] is None:
            paths = ["full",row["original_path_id"],*(r["path_id"] for r in row["arms"])]
            groups.append((str(i),list(dict.fromkeys(paths))))
    reasons = {}
    replay = set()
    for group,paths in groups:
        flags = replay_flags([answers[p] for p in paths],labels,threshold,band)
        if flags:
            replay.update(paths)
            reasons[group]=flags
    return {"repeat":3,"paths":sorted(replay),"reasons":reasons}
