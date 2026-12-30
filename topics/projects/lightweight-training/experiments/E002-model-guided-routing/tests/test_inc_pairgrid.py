import copy
import unittest
from unittest.mock import patch

import torch

from e002 import inc_pairgrid as w, inc_pairgrid_check as check
from e002.runlog import tensor_digest


class Selection(unittest.TestCase):
    def make(self):
        def tracks(seed):
            data,info = {},{"modes":{}}
            for j,m in enumerate(w.MODES):
                x = {k:torch.tensor([seed+j+i]) for i,k in enumerate(w.TAPS)}
                data[m] = x
                info["modes"][m] = {"hashes":{k:tensor_digest(t) for k,t in x.items()}}
            return data,info

        q,qi = tracks(0)
        r,ri = tracks(100)
        calls = []

        def route(a,b,mode):
            m = w.MODES[len(calls)]
            self.assertIs(a,q[m])
            self.assertIs(b,r[m])
            self.assertEqual(mode,"a")
            calls.append(m)
            rows = (b["z"],torch.tensor([1]),a["z"],torch.tensor([len(calls)]))
            return (*rows,None),dict(rows=list(map(tensor_digest,rows)),anchors=[1],cells=[len(calls)])

        with patch.object(w.vision,"encode",return_value=(q,qi)),patch.object(w.inc_regrid,"route",route):
            inputs,d,info = w.tower(type("Host",(),{"vi":None}),None,r)
        self.assertEqual(tuple(calls),w.MODES)
        for j,m in enumerate(w.MODES):
            self.assertEqual(inputs[m][-1],dict(ref_anchors=[1],query_cells=[j+1]))
        return dict(view_id="view",support_view="ref",modes=d,query=info,ref=ri)

    def test_sources(self):
        z = self.make()
        check.check_sources(z,{},{})
        z["modes"]["q"]["sources"]["ref"] = z["modes"]["a"]["sources"]["ref"]
        with self.assertRaisesRegex(ValueError,"wrong tower"):
            check.check_sources(z,{},{})

    def test_repeat(self):
        z = self.make()
        pools,chosen = {},{}
        check.check_sources(z,pools,chosen)
        check.check_sources(z,pools,chosen)
        for i in (0,2):
            bad = copy.deepcopy(z)
            bad["modes"]["w"]["rows"][i] = "b"*64
            with self.assertRaisesRegex(ValueError,"inconsistent"):
                check.check_sources(bad,pools,chosen)

    def test_scope(self):
        self.assertEqual(w.SIZES,{w.X_MANIFEST:360})
        self.assertTrue(all((w.EXP/f).is_file() for f in w.FILES))
