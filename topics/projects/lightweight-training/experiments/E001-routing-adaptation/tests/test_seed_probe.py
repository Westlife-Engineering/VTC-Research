"""A9 gate checks with synthetic rows and no model load."""
import inspect
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lt import fit_probe as fp, rate_probe as rp, seed_probe as sp
from lt.records import new
if __package__:
    from .test_seed_training import config
    from .test_scale_probe import rows, Host
else:
    from test_seed_training import config
    from test_scale_probe import rows, Host


class SeedProbe(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = self.root = Path(tmp.name)
        stub = patch.object(sp,"ROOT",d)
        stub.start()
        self.addCleanup(stub.stop)
        parent = d/"runs/synthetic"
        parent.mkdir(parents=True)
        init = parent/"step-00096.pt"
        init.write_bytes(b"snapshot")
        self.c = dict(sp.plan("select","t320","original",96,17), manifests=rp.expected("select"),
              start=0,stop=None,stride=1,side=448,taps=[16],ref_k=[16],slots=[0],model_revision=sp.REVISION,
              dataset_revision=sp.REAL,precision="BF16 host / FP32 adapter",attention="sdpa",
              timeout_seconds=1740,init=str(init),init_sha256=sp.digest(init),parents=[parent.name],
              env_hash=sp.st.ft.ENV,commit="commit",source_dir="src",source_hash="code",soft_limit=1580)
        new(parent/"config.json",config(sp.st.roster()[1][self.c["fit_owner"]]))
        new(parent/"result.json",dict(initial_step=0,step=384,total_steps=384,complete=True))
        new(parent/"exit.json",dict(status="passed"))
        new(parent/"evidence.json",{f.name:dict(sha256=sp.digest(f)) for f in parent.iterdir()})

    def test_gates(self):
        self.assertEqual(inspect.getsource(sp.evaluate), inspect.getsource(fp.evaluate))
        self.assertEqual(inspect.getsource(sp.check_lock), inspect.getsource(rp.check_lock))
        sp.precheck(self.c)
        for bad in (("m128","original",96,17),("m512","repeat",96,17),
                    ("t320","original",96,42),("m1536","repeat",288.,17)):
            with self.assertRaises(ValueError):
                sp.plan("select",*bad)
        for change in (dict(fit_choice="bad"),dict(fit_step=384),dict(k=16),dict(start=1),
                       dict(seed=2026),dict(soft_limit=1600),dict(slots=[1]),dict(rate_probe="bad"),
                       dict(manifests=rp.expected("recheck")),dict(parents=[]),dict(require_cache=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                sp.precheck(dict(self.c,**change))
        Path(self.c["init"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            sp.precheck(self.c)

    def test_anchor(self):
        batch = rows(768)
        self.assertEqual(sp.check_lock(self.c,batch),
                         [("a6_select",j) for j in range(576)]+[(rp.ANCHOR,j) for j in range(192)])
        with self.assertRaises(ValueError):
            sp.check_lock(self.c,batch[:-1]+batch[:1])

    def test_replay(self):
        from lt import seed_choice as sc
        c = dict(self.c,**sp.plan("recheck","t320","original",96,17),manifests=rp.expected("recheck"))
        choice = self.root/sc.RECEIPT
        new(choice,{})
        c.update(fit_choice=str(choice),fit_choice_sha256=sp.digest(choice))
        todo = {}
        host = Host()
        slots = [dict(z=sp.torch.arange(n),idx=sp.torch.arange(n),meta={},sources=[]) for n in (16,64)]
        with patch.object(sc,"audit_receipt",return_value=dict(evaluations=todo)), \
             patch.object(sp,"inputs",return_value=slots), patch.object(sp,"frozen_init",return_value=host.model), \
             patch.object(sp,"note"), patch.object(sp.torch.cuda,"max_memory_allocated",return_value=0), \
             patch.object(sp,"SIZE",12):
            with self.assertRaisesRegex(ValueError,"unselected"):
                sp.precheck(c)
            todo[c["label"]] = c["init_sha256"]
            result = sp.evaluate(host,rows(12),c,self.root,sp.time.monotonic())
            self.assertTrue(result["complete"])
            self.assertEqual(result["predictions"],36)
            self.assertEqual(result["fit_probe"],sp.VERSION)
