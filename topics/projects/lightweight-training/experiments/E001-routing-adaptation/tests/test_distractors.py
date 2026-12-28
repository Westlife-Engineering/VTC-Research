"""Q2 offline checks on the two locked design panels, no model or weights."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import unittest

from lt.distractors import FIELDS, LOCKS, NONE, VERSIONS, variants
from lt.score_io import validate_question


EXPECTED = {
    "dev1": "fc847d45e8ea05a2ef6326ad3d92c1baf23c66a382665227439eee62b29b99c2",
    "dev2": "9c9ddaaac1ca63a19a982d4a0288d1bb972856d3d52c6042049aeec3e18d8055",
}


class Distractors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data={}
        for d,h in LOCKS.items():
            raw=(Path(os.environ["LT_ROOT"])/"manifests"/(d+".jsonl")).read_bytes()
            if sha256(raw).hexdigest()!=h:
                raise ValueError("input lock changed")
            cls.data[d]=list(map(json.loads,raw.splitlines()))

    def test_replay_and_provenance(self):
        ids=set()
        for d,rows in self.data.items():
            fingerprint=sha256()
            for row in rows:
                source=deepcopy(row)
                questions=variants(row)
                self.assertEqual(row,source)
                self.assertEqual(questions,variants(row))
                self.assertEqual([(v,f) for v,f,_ in questions],[(v,f) for v in VERSIONS for f in FIELDS])
                for v,f,q in questions:
                    validate_question(row,f,q)
                    original=source["questions"][f]
                    self.assertEqual(q["variant"],v)
                    self.assertEqual(q["parent_question_id"],original["question_id"])
                    self.assertEqual(q["semantic_answer"],original["semantic_answer"])
                    self.assertNotEqual(q["question_id"],original["question_id"])
                    self.assertEqual(set(q["options"].values()),set(original["options"].values()))
                    self.assertEqual(q["prompt"].splitlines()[0],original["prompt"].splitlines()[0])
                    if v=="original":
                        self.assertEqual(q["prompt"],original["prompt"])
                    ids.add(q["question_id"])
                    fingerprint.update((q["question_id"]+"\n").encode())
            self.assertEqual(fingerprint.hexdigest(),EXPECTED[d])
        self.assertEqual(len(ids),3072)

    def test_exact_changed_slots(self):
        def changed(x,y):
            return {l for l in x if x[l]!=y[l]}
        for rows in self.data.values():
            for row in rows:
                qs=variants(row)
                for f in FIELDS:
                    original,concrete,all_wrong,swap=[q for _,field,q in qs if field==f]
                    a,b,c,d=[q["option_ids"] for q in (original,concrete,all_wrong,swap)]
                    t=original["answer"]
                    n=next(l for l in a if a[l]==NONE)
                    self.assertEqual(changed(a,b),set(a)-{t,n})
                    self.assertEqual(changed(a,c),set(a)-{t})
                    self.assertEqual(changed(a,d),{t,swap["answer"]})
                    self.assertNotEqual(t,swap["answer"])
                    self.assertNotEqual(d[t],NONE)
                    self.assertEqual(concrete["answer"],t)
                    self.assertEqual(all_wrong["answer"],t)
                    if n==t:
                        self.assertEqual(concrete["prompt"],all_wrong["prompt"])
                        self.assertNotEqual(concrete["question_id"],all_wrong["question_id"])
                    else:
                        self.assertEqual(len(changed(b,c)),2)
                        self.assertIn(n,changed(b,c))
                        self.assertEqual(d[n],NONE)

    def test_reject_invalid_parent(self):
        src=self.data["dev1"][0]
        with self.assertRaises(ValueError):
            variants(dict(src,role="train"))
        for k in ("question_id","semantic_answer","prompt"):
            row=deepcopy(src)
            row["questions"]["type"][k]+="?"
            with self.assertRaises(ValueError):
                variants(row)


if __name__=="__main__":
    unittest.main()
