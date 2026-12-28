"""V7. One source per projection and input invariance before adaptation."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lt import decay_exchange as dx


class DecayExchange(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.root = root
        p = patch.object(dx, "ROOT", root)
        p.start()
        self.addCleanup(p.stop)
        self.rows = [dict(step=i//8+144, qids=[i], ce=[.3]*3,
                          slots=[{},dict(adapted_sha256="a"*64)]) for i in range(384)]

    def arm(self, key, rows):
        d = self.root/"runs"/key
        d.mkdir(parents=True,exist_ok=True)
        log = d/"inputs.jsonl.gz"
        with gzip.open(log, "wt") as f:
            for x in rows:
                print(json.dumps(x),file=f)
        return dict(run=key, actual=dict(inputs_sha256=dx.digest(log)),
                    receipt=dict(files={"step-00192.pt":key*64}))

    def test_replay(self):
        rows = deepcopy(self.rows)
        rows[8]["ce"] = [.2]*3
        rows[9]["slots"][-1]["adapted_sha256"] = "c"*64
        arms = dict(E=self.arm("E",self.rows),L=self.arm("L",rows))
        dx.paired_stream(arms)
        rows[0]["ce"] = [.4]*3
        arms["L"]=self.arm("L",rows)
        with self.assertRaises(ValueError):
            dx.paired_stream(arms)

    def test_source_changed(self):
        rows = deepcopy(self.rows)
        rows[-1]["qids"]=[3]
        with self.assertRaises(ValueError):
            dx.paired_stream(dict(E=self.arm("E",self.rows),L=self.arm("L",rows)))
        with self.assertRaises(ValueError):
            dx.paired_stream(dict(E=self.arm("E",self.rows),L=self.arm("L",rows[:-1])))

    def test_frozen(self):
        arms = dict(E=self.arm("E",self.rows),L=self.arm("L",self.rows))
        with patch.object(dx, "endpoints", return_value=arms):
            for cell in dx.CROSS:
                j=dx.job("v_peak","KD",cell)
                c={**dx.COMMON,**dx.tx.DEFAULTS,**j}
                self.assertEqual(dx.validate(c),arms)
                self.assertEqual(j["parents"],list(cell))
                self.assertEqual(Path(j["init"]).parent.name,cell[0])
                self.assertEqual(Path(j["content_init"]).parent.name,cell[1])
                for override in [dict(k=16), dict(parents=list(cell[::-1])),
                                 dict(init=j["content_init"]), dict(extra_option=True)]:
                    with self.assertRaises((ValueError,AssertionError)):
                        dx.validate({**c,**override})

    def test_block(self):
        for pair in ("DD","KK"):
            with self.assertRaises(ValueError):
                dx.endpoints("v_peak",pair)
        with self.assertRaises(ValueError):
            dx.job("v_peak","DK","EE")

