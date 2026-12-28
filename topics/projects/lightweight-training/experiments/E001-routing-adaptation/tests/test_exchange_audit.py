from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import unittest

import numpy as np
import torch

from lt import exchange_audit as audit
from lt.host import make_slots, slot_info
from lt.evidence import add_evidence
from lt.menu_train import second
from lt.score_io import NAMES, STEMS_V1


def questionnaire():
    row = dict(group_id="g", view_id="v", object_id="o", support_view_ids=["s"], questions={})
    for field in audit.FIELDS:
        names = NAMES[field]
        letters = list("ABCDEFGHI"[:len(names)])
        ids, words = dict(zip(letters, names)), dict(zip(letters, names.values()))
        text = "\n".join([STEMS_V1["train"][field], *(f"{l}. {words[l]}" for l in letters),
                          "Answer with one option letter only."])
        row["questions"][field] = dict(prompt=text, question_id="qid-"+field, options=words, option_ids=ids,
                                       letters=letters, answer="A", target=0, semantic_answer=ids["A"])
    return row


def fixture(k):
    g = torch.Generator().manual_seed(39)
    def image():
        return dict(hw=(16, 16), z=torch.randn(256, 32, generator=g).bfloat16(),
                    h16=torch.randn(256, 4, 24, generator=g).bfloat16())
    pair = audit.Routes(image(), [image()])
    batches = {}
    for ad in audit.MODELS:
        batches[ad] = []
        for j, name in enumerate(audit.ARMS):
            slots = make_slots(pair, name, k, [16])
            if ad == "e1_map":
                add_evidence(pair, slots[-1], "map")
                slots[-1]["adapted"] = slots[-1]["z"]
            batches[ad].append(dict(id=j, route=name, view_id="v", slots=slot_info(slots), positions=["s"]*6))
    return json.loads(json.dumps(batches)), pair


class Audit(unittest.TestCase):
    def test_menus(self):
        row = questionnaire()
        keys, menus = audit.menus(row)
        self.assertEqual(keys, ["vis", "type", "loc", "vis_shift", "type_shift", "loc_shift"])
        for i, f in enumerate(audit.FIELDS):
            self.assertEqual(second(menus[i], f), menus[3+i])
            self.assertEqual(menus[3+i]["target"], len(menus[i]["letters"])-1)

    def test_score_and_ties(self):
        q = questionnaire()["questions"]["loc"]
        p = dict(pred="E", logits=[1001., 1001., 1001., 1001., 1002.])
        ce, hit, specific_ce, specific_hit, alarm = audit.scores(q, "loc", p, True)
        self.assertAlmostEqual(ce, np.log(4+np.e))
        self.assertAlmostEqual(specific_ce, np.log(4))
        self.assertEqual((hit, specific_hit, alarm), (False, True, False))
        self.assertFalse(audit.scores(q, "loc", dict(p, pred="?"), True)[4])
        self.assertTrue(audit.scores(q, "loc", dict(pred="B", logits=[0, 1, 0, 0, 0]), True)[4])
        self.assertTrue(np.isnan(audit.scores(q, "loc", p, False)[2:4]).all())
        with self.assertRaisesRegex(ValueError, "greedy"):
            audit.scores(q, "loc", dict(p, pred="A"), True)
        with self.assertRaisesRegex(ValueError, "logits"):
            audit.scores(q, "loc", dict(p, logits=[np.nan]*5), True)
        q = questionnaire()["questions"]["vis"]
        v = audit.scores(q, "vis", dict(pred="A", logits=[1, 0]), True)
        self.assertTrue(v[1] and v[4] and np.isnan(v[2:4]).all())

    def test_full_layout(self):
        for k in audit.BUDGETS:
            batches, pair = fixture(k)
            data = audit.fields(pair)
            ref = audit.reference(pair.refs[0]["z"])
            f = audit.audit_layout(batches, 0, questionnaire(), k, pair.z, ref, data, Counter())
            np.testing.assert_array_equal(f, audit.exchange.plan(pair, k).features)
            self.assertEqual(f.shape, (8, 69))
            for error in ("source", "feature", "hash", "id", "positions", "candidate", "ref", "score"):
                b = deepcopy(batches)
                t = b["e1_map"][1]
                m = t["slots"][1]["meta"]
                if error == "source":
                    t["slots"][1]["sources"][0].append(5)
                elif error == "feature":
                    m["exchange_features"][0][4] += .1
                elif error == "hash":
                    m["feature_hash"] = "0"*64
                elif error == "id":
                    t["id"] = 13
                elif error == "positions":
                    t["positions"][-1] = "changed"
                elif error == "candidate":
                    m["take"].reverse()
                elif error == "ref":
                    t["slots"][0]["idx"][0] = 33
                else:
                    m["selected_wide"][0] += .01
                with self.assertRaises(ValueError, msg=error):
                    audit.audit_layout(b, 0, questionnaire(), k, pair.z, ref, data, Counter())

    def test_rank_and_priority(self):
        # CPU sees a nearly tied nonselected anchor just above the threshold runner-up.
        x = np.arange(256, 0, -1)/256
        x[18] = x[17]-1e-6
        data = (x, x.copy(), x.copy(), x.copy(), np.eye(256))
        data[-1][18, 0] = 1.
        top, drop, take, f = audit.reconstruct(data, 16)
        seen = {i: x[i] for i in top+take}
        alternative = next(i for i in range(18, 256) if i not in seen)
        noisy = x.copy()
        noisy[alternative] = x[17]+1e-6
        stats = Counter()
        p = audit.reconstruct((noisy, *data[1:]), 16, seen, (take, f, stats))
        self.assertEqual(stats["threshold_near"], 1)
        self.assertEqual(p[:3], (top, drop, take))
        noisy[alternative] += 1e-3
        with self.assertRaisesRegex(ValueError, "threshold"):
            audit.reconstruct((noisy, *data[1:]), 16, seen, (take, f, Counter()))
        wrong = f.copy()
        wrong[0, audit.exchange.FEATURES.index("in_rank")] = 0
        with self.assertRaisesRegex(ValueError, "rank"):
            audit.reconstruct(data, 16, seen, (take, wrong, Counter()))

    def test_ledger_shape_and_nan(self):
        values = audit.arrays()
        self.assertEqual(values["features"].shape, (2, 768, 8, 69))
        self.assertEqual(values["features"].dtype, np.float32)
        rows = [dict(visibility="visible" if i % 2 else "normal") for i in range(768)]
        values["features"].fill(0)
        for key in audit.METRICS:
            a = values[key]
            self.assertEqual(a.shape, (2, 2, 768, 9, 2, 3))
            if key.startswith("specific"):
                a[:, :, 1::2, :, :, 1:] = 1
            else:
                a.fill(0)
        audit.verify(values, rows)
        values["specific_hits"][0, 1, 0, 8, 1, 0] = 1
        with self.assertRaisesRegex(ValueError, "specific coverage"):
            audit.verify(values, rows)

    def test_shifted_question_identity(self):
        row = questionnaire()
        q = audit.menus(row)[1][-1]
        class Tok:
            def decode(self, token, skip_special_tokens):
                return "A"
        p = dict(question_id=q["question_id"], prompt_sha256=sha256(q["prompt"].encode()).hexdigest(),
                 group_id="g", object_id="o", view_id="v", support_view_ids=["s"], field="loc_shift",
                 option_order=list(q["option_ids"].values()), length=120, adapter="m512", route="wide",
                 run_id="run", kr=[16], kq=64, kextra=0, layout_id=0, target=4, pred="A", first_id=32)
        args = row, "loc_shift", q, "m512", "wide", "run", 64, 0, 120
        audit.question(Tok(), 128, p, *args)
        for key, val in (("field", "loc"), ("target", 0), ("layout_id", 3),
                         ("pred", "B"), ("prompt_sha256", "x"), ("support_view_ids", ["b"])):
            with self.assertRaises(ValueError, msg=key):
                audit.question(Tok(), 128, {**p, key: val}, *args)


if __name__ == "__main__":
    unittest.main()
