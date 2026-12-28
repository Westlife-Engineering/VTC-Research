"""Role validation for joint B1 calibration and development replay."""
import os
import unittest
from lt.worker import check_calibration
from lt.control_score import LOCK
from lt.locks import ROOT, digest
from lt.data import load_rows


def fixture():
    rows, qpanel = [], {}
    panels = [p for p in LOCK if not p.startswith("dev3")]
    manifest = {p+".jsonl":LOCK[p] for p in panels}
    for panel in panels:
        for i in range(480 if panel.startswith("cal") else 86 if "pair" in panel else 192):
            question_id = (panel, i)
            cal = panel.startswith("cal")
            qpanel[question_id] = panel
            rows.append(dict(questions=dict(vis=dict(question_id=question_id)), visibility="normal",
                             role="calibration" if cal else "design", group_id=(panel[:4], i)
                             if not cal else ("cal",i)))
    return dict(manifests=manifest, panels=panels, action="eval", fields=["vis"], require_cache=True,
                micro_eval=1, start=0, stop=None, stride=1), rows, qpanel


class CalibrationRoles(unittest.TestCase):
    def test_eval_only(self):
        cfg, rows, qpanel = fixture()
        check_calibration(cfg,rows,qpanel)
        for change in (dict(action="train"),dict(fields=["vis","type"]),dict(require_cache=False),
                       dict(stride=2),dict(micro_eval=4),dict(panels=cfg["panels"][:-1]),
                       dict(manifests=dict(cfg["manifests"], **{"cal.jsonl":"unverified"}))):
            with self.assertRaises(AssertionError):
                check_calibration(dict(cfg, **change),rows,qpanel)
        for change in (dict(group_id=rows[0]["group_id"]),dict(role="train"),dict(visibility="visible")):
            with self.assertRaises(AssertionError):
                check_calibration(cfg, [*rows[:-1], dict(rows[-1],**change)], qpanel)

    def test_pure(self):
        cfg, rows, _ = fixture()
        calibration = [r for r in rows if r["role"]=="calibration"]
        check_calibration(dict(cfg, action="prepare"),calibration,{})
        with self.assertRaises(AssertionError):
            check_calibration(dict(cfg, action="train"),calibration,{})

    @unittest.skipUnless(os.getenv("LT_Q_REPLAY"), "requires registered Q manifests")
    def test_real_panels(self):
        cfg = fixture()[0]
        rows, seen = [], {}
        for p,h in cfg["manifests"].items():
            path = ROOT/"manifests"/p
            self.assertEqual(h, digest(path))
            for r in load_rows(path):
                rows.append(r)
                for q in r["questions"].values():
                    self.assertNotIn(q["question_id"],seen)
                    seen[q["question_id"]] = path.stem
        check_calibration(cfg,rows,seen)
