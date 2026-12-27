"""CPU synthetic R122 tests. Preserve real grid counts, shrink only channel widths."""
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import normalize

import bank.router
import resolution_path as rp


def fixture(side,ref_side,n=1):
    g = torch.Generator().manual_seed(310+n+side+ref_side)
    def tensor(rows,width):
        return torch.randn((rows,width),generator=g,dtype=torch.float32).bfloat16()

    m = side**2
    # Independent window index, including a partial last row and column of windows.
    window = sorted(range(m),key=lambda i:(i//side//4,i%side//4,i))
    p = NS(shape=(side,side),query=tensor(m,16),inverse=torch.argsort(torch.tensor(window)),
           blocks={t:tensor(4*m,8) for t in rp.TAP})
    raw = {k:tensor(n*ref_side**2,16 if k=="merger" else 8) for k in rp.FIELDS}
    return p,raw


def direct(p,raw):
    def nearest(x,ref):
        x = normalize(x.float(),dim=1,eps=1.e-8)
        y = normalize(ref.float(),dim=1,eps=1.e-8)
        return 1.-(x @ y.T).amax(1).clamp(-1.,1.)

    levels = [nearest(p.query,raw["merger"])]
    for t in rp.TAP:
        patches = p.blocks[t].reshape(-1,4,8)[p.inverse].reshape(-1,8)
        levels.append(nearest(patches,raw[f"layer{t}"]).reshape(-1,4).amax(1))
    return torch.stack(levels).numpy()


class Resolution(unittest.TestCase):
    def setUp(self):
        for obj,changes in ((bank.router,dict(PATCH_DIM=8)),(rp,dict(DIM=16,PATCH_DIM=8))):
            scope = patch.multiple(obj,**changes)
            scope.start()
            self.addCleanup(scope.stop)

    def test_identity_672(self):
        import simple_medoid as old
        p,raw = fixture(24,24)
        size = sum(t.nbytes for t in raw.values())
        meta = dict.fromkeys(old.TRACE)
        meta.update(tensor_bytes=size,cold={})
        for cut in (np.float64(20.),-1.):
            baseline = NS(raw=raw,cut=cut,fields=old.base.bg._online_fields(),metadata=meta)
            expected,legacy = old._Host.pick(baseline,p,192,inspect=True)
            result,info = rp.route(p,raw,cut,{"main":("auto",192)},inspect=True)
            order,trace = result["main"]
            np.testing.assert_array_equal(order,expected)
            for key in ("signals","steps","x","tracks","branch","action","bank_bytes",
                        "local_used","residual_used","dual"):
                self.assertEqual(trace[key],legacy[key],key)
            for key in ("gram_sha","maps_sha","merger_sha"):
                self.assertEqual(info[key],legacy[key],key)
            self.assertEqual(info["pool"]*8.,legacy["signals"]["pool"])
            self.assertEqual(info["cut"],cut)

    def test_cross_bank_and_high_only(self):
        p,raw = fixture(22,24)
        maps = direct(p,raw)
        sums = maps.astype(np.float64).sum(axis=0)
        peaks = np.argsort(-sums,kind="stable")[:2]
        cut = float(sums[peaks].sum())
        no = AssertionError("unused neighbors or residual")
        with patch("frontend._nearest",side_effect=no), patch("frontend._residual_gram",side_effect=no):
            results,info = rp.route(p,raw,cut,{"cross":("auto",192)},inspect=True)
        self.assertEqual(info["gate"],"H")
        self.assertEqual(info["pool"],cut)
        self.assertEqual(info["peak_cells"],peaks.tolist())
        self.assertEqual(info["peak_values"],sums[peaks].tolist())
        self.assertEqual(info["query_cells"],484)
        self.assertEqual(info["reference_rows"],576)
        self.assertEqual(info["bank_bytes"],576*2*(16+3*8))
        self.assertEqual(info["maps_sha"],rp.row_signature(maps))
        self.assertEqual(info["layer_sha"],{k:rp.row_signature(v) for k,v in zip(rp.FIELDS,maps,strict=True)})
        self.assertIsNone(info["nn_sha"])
        self.assertIsNone(info["residual_sha"])
        order,trace = results["cross"]
        self.assertEqual(trace["action"],"X_OO_8_FO")
        self.assertFalse(trace["residual_used"])
        np.testing.assert_array_equal(order,rp.route(p,raw,cut,{"forced":("H",192)})[0]["forced"][0])
        # A co-requested LF needs its own residual. It may not pass that Gram
        # to the high auto branch or implicitly change the auto path's ledger.
        specs = dict(lf=("L",192),cross=("auto",192),fraction=("auto",161))
        with patch.object(rp.native,"select",wraps=rp.native.select) as select:
            both,combined = rp.route(p,raw,cut,specs)
        self.assertEqual([c.args[5] is None for c in select.call_args_list],[False,True,True])
        self.assertTrue(combined["residual_used"])
        self.assertEqual(both["cross"][1],trace)
        np.testing.assert_array_equal(both["cross"][0],order)
        np.testing.assert_array_equal(both["fraction"][0],order[:161])

    def test_shared_and_independent(self):
        # Cross the 2048-row merger boundary on the smaller grid.
        p,raw = fixture(22,22,n=5)
        before = {t:v.clone() for t,v in p.blocks.items()}
        specs = dict(main=("auto",192),fraction=("auto",161),lf=("L",192),ub=("H",192),a=("A",192))
        cut = 20.
        with patch.object(rp,"patch_scores",wraps=rp.patch_scores) as patch_search, \
                patch("frontend._upload",wraps=bank.router._upload) as upload:
            result,info = rp.route(p,raw,cut,specs,inspect=True)
            self.assertEqual(patch_search.call_count,3)
            self.assertEqual([id(c.args[0]) for c in upload.call_args_list],[id(raw[k]) for k in rp.FIELDS])
        self.assertEqual(info["bank_bytes"],sum(t.nbytes for t in raw.values()))
        self.assertEqual(info["gate"],"L")
        self.assertTrue(info["residual_used"])
        self.assertEqual(len(info["nn_sha"]),64)
        self.assertEqual(len(info["residual_sha"]),64)
        self.assertTrue(all(torch.equal(p.blocks[k],before[k]) for k in before))
        np.testing.assert_array_equal(result["lf"][0],result["main"][0])
        np.testing.assert_array_equal(result["main"][0][:161],result["fraction"][0])
        json.dumps(info,allow_nan=False)
        for key,(policy,k) in specs.items():
            order,trace = result[key]
            json.dumps(trace,allow_nan=False)
            self.assertEqual(len(np.unique(order)),k)
            self.assertEqual(order.dtype,np.int64)
            self.assertTrue(0<=order.min() and order.max()<484)
            stand = raw if policy=="auto" else {"merger":raw["merger"]}
            with patch.object(rp,"_witness",side_effect=AssertionError("online audit")), \
                    patch.object(rp,"row_signature",side_effect=AssertionError("online digest")):
                rerun,meter = rp.route(p,stand,cut,{key:(policy,k)})
            np.testing.assert_array_equal(rerun[key][0],order)
            self.assertEqual(rerun[key][1],trace)
            self.assertEqual(trace["bank_bytes"],sum(x.nbytes for x in stand.values()))
            self.assertEqual(meter["bank_bytes"],trace["bank_bytes"])
            self.assertEqual(meter["residual_used"],policy in ("auto","L"))
            self.assertTrue(all(meter[h] is None for h in ("maps_sha","merger_sha","gram_sha")))
            self.assertNotIn("peak_cells",meter)
            if policy!="auto":
                self.assertIsNone(meter["gate"])
                self.assertIsNone(meter["pool"])

    def test_static_ties(self):
        p,raw = fixture(22,22)
        p.query.zero_()
        p.blocks = {}
        p.inverse = None
        with patch.object(rp.native,"select",side_effect=AssertionError("static path")), \
                patch.object(rp,"patch_scores",side_effect=AssertionError("static gate")):
            results,info = rp.route(p,raw,0.,{"fixed":("A",161)},inspect=True)
        order,trace = results["fixed"]
        self.assertEqual((trace["branch"],trace["action"],trace["steps"]),("single","A192",0))
        np.testing.assert_array_equal(order,np.arange(161))
        self.assertEqual(info["bank_bytes"],raw["merger"].nbytes)
        self.assertEqual(info["loaded"],["merger"])
        self.assertIsNone(info["gram_sha"])
        self.assertIsNone(info["maps_sha"])

    def test_gate_precision(self):
        for m in (484,576):
            maps = np.zeros((4,m),np.float32)
            maps[0,[0,17,40]] = 1.
            maps[1,[0,17,40]] = 2.**-26
            t = 2.+2.**-25
            branch,pool,witness = rp._classify(maps,t,True)
            self.assertEqual((branch,pool,witness["peak_cells"]),("H",t,[0,17]))
            self.assertEqual(rp._classify(maps,np.nextafter(t,np.inf),False),("L",t,{}))
            maps[3,1] = np.nan
            with self.assertRaises(ValueError):
                rp._classify(maps,0.,False)

    def test_bad_request(self):
        p,raw = fixture(22,24)
        spec = dict(main=("auto",192))
        for bad in ({},dict(main=("auto",72)),dict(main=("unknown",192)),dict(main=("L",192.))):
            with self.assertRaises(ValueError):
                rp.route(p,raw,1.,bad)
        for bad in ({"merger":raw["merger"]},dict(raw,layer8=raw["layer8"][:-1]),
                    dict(raw,layer16=raw["layer16"].float()),dict(raw,merger=raw["merger"][:-1])):
            with self.assertRaises(ValueError):
                rp.route(p,bad,1.,spec)
        for cut in (np.nan,np.inf,np.float32(2.)):
            with self.assertRaises(ValueError):
                rp.route(p,raw,cut,spec)
        p.inverse = torch.arange(len(p.query))
        with self.assertRaisesRegex(ValueError,"tower-to-raster"):
            rp.route(p,raw,1.,spec,inspect=True)
        p.shape = (22,24)
        with self.assertRaises(ValueError):
            rp.route(p,raw,1.,spec)


if __name__=="__main__":
    unittest.main()
