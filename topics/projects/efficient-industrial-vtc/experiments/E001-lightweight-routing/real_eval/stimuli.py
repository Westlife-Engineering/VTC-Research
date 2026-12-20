"""Read only pinned stimuli for the current Real-IAD measurement."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import string

from ivt.spec import PROMPT, RUNS, read, sha, verified_image
from s0.capture import rgb_sha256
from s0.manifest import DATASET_REVISION

DESIGN = RUNS/"E002"/"real-design"
DESIGN_SHA = "23aef23296a2e2b0ec73b70846a14428c8dfc94c66ac2acdbcd7ab59b6cce256"
LABELS = dict(binary=("Yes","No"),type=tuple(string.ascii_uppercase[:9]),location=tuple("ABCDE"))


@dataclass(frozen=True)
class Stimulus:
    question_id: str
    kind: str
    prompt: str
    native_image: str | None
    variant: str = "original"
    repeat: int = 0

    def __post_init__(self):
        assert self.kind in LABELS and self.question_id.startswith("c-" if self.repeat else "r-")
        assert self.variant in ("original","text-only","reordered-options","swapped-image")
        assert (self.native_image is None)==(self.variant=="text-only")
        if self.kind=="binary":
            assert self.prompt==PROMPT and self.variant!="reordered-options"
        else:
            lines = self.prompt.splitlines()
            assert lines[-1]=="Answer with one option letter only."
            assert tuple(row[:1] for row in lines[1:-1])==LABELS[self.kind]
            assert all(row[1:3]==". " for row in lines[1:-1])

    @property
    def labels(self):
        return LABELS[self.kind]

    @property
    def limit(self):
        return 32 if self.kind=="binary" else 8


@dataclass(frozen=True)
class ImageKey:
    name: str
    source_sha256: str
    pixels: str
    category: str
    camera: str
    group: str


def unique(items,key):
    d = {}
    for item in items:
        ident = key(item)
        if ident in d:
            raise ValueError("duplicate ID in the frozen cohort")
        d[ident]=item
    return d


class Cohort:
    def __init__(self, root=DESIGN, expected=DESIGN_SHA):
        self.root = Path(root)
        self.sha = expected
        assert sha(self.root/"summary.json")==expected
        self.lock = read(self.root/"summary.json")
        assert self.lock["dataset_revision"]==DATASET_REVISION
        self.files = self.lock["files"]
        self.images = {}
        self.keys = {}
        self.batches = {}
        self.base_q = {}
        for role in ("design","quick","calibration"):
            rows = self.rows(role+"_images")
            self.keys[role] = []
            for row in rows:
                key = ImageKey(row["native_image"],row["source_sha256"],row["rgb_sha256"],
                               row["category"],row["camera"],row["group_id"])
                assert self.images.setdefault(key.name,key)==key
                self.keys[role].append(key.name)
            assert len({self.images[key].group for key in self.keys[role]})==len(rows)
        assert set(self.keys["quick"]) <= set(self.keys["design"])
        assert not ({self.images[k].group for k in self.keys["calibration"]} &
                    {self.images[k].group for k in self.keys["design"]})
        source = [Stimulus(**r) for r in self.rows("model_requests")]
        self.base_q = unique(source,lambda t:t.question_id)
        assert Counter(s.kind for s in source)==self.lock["question_counts"]
        assert {s.native_image for s in source}==set(self.keys["design"])
        control = [Stimulus(**r) for r in self.rows("control_requests")]
        unique(control,lambda t:(t.question_id,t.variant))
        for item in control:
            original = self.base_q[item.question_id]
            assert item.variant!="original" and item.kind==original.kind
            if item.variant=="reordered-options":
                assert item.prompt!=original.prompt and item.native_image==original.native_image
            else:
                assert item.prompt==original.prompt
                if item.variant=="swapped-image":
                    x,y = self.images[item.native_image],self.images[original.native_image]
                    assert (x.camera,x.category)==(y.camera,y.category) and x.group!=y.group
        cal = [Stimulus(**r) for r in self.rows("calibration_requests")]
        assert self.base_q.keys().isdisjoint(unique(cal,lambda t:t.question_id))
        assert {s.native_image for s in cal}==set(self.keys["calibration"])
        assert all(r.kind=="binary" and r.repeat in (1,2,3) for r in cal)
        assert Counter((r.native_image,r.repeat) for r in cal)==Counter(
            (k,i) for k in self.keys["calibration"] for i in (1,2,3))
        for name,items in (("original",source),("control",control),("calibration",cal)):
            by_image = defaultdict(list)
            for item in items:
                base = self.base_q[item.question_id] if name=="control" else item
                by_image[base.native_image].append(item)
            self.batches[name]=by_image

    def rows(self,name):
        filename = name+".jsonl"
        if sha(self.root/filename)!=self.files[filename]:
            raise ValueError(f"wrong input digest: {name}")
        with (self.root/filename).open() as stream:
            return [json.loads(row) for row in stream]

    def load(self,name):
        info = self.images[name]
        image = verified_image(self.root/name,info.source_sha256)
        assert image.size==(1024,1024) and rgb_sha256(image)==info.pixels
        return image

    def select(self,scope,index,total,*,categories=None):
        assert 0<=index<total and total>0
        names = self.keys["design" if scope=="rest" else scope]
        if scope=="rest":
            names = [n for n in names if n not in set(self.keys["quick"])]
        if categories is not None:
            names = [n for n in names if self.images[n].category in categories]
        values = names[index::total]
        assert values
        return values
