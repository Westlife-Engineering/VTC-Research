import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from e002 import inc_isolate_input as iso


class TestIsolation(unittest.TestCase):
    def test_guard_and_mask_proof(self):
        # Pixel 170 straddles the 4th/5th cell boundary on both axes.
        with TemporaryDirectory() as folder:
            data = Path(folder)
            a = np.zeros((1024,1024), dtype=np.uint8)
            a[170,170] = a[-1,-1] = 255
            path = data/"mask.png"
            Image.fromarray(a).save(path)
            cov = np.zeros((24,24))
            cov[3:5,3:5] = np.array([[4,2],[2,1]])/128**2
            cov[-1,-1] = 9/128**2
            v = dict(mask=path.name, mask_sha256=iso.digest(path), mask_pixels=2, coverage=cov)
            self.assertEqual(iso.targets(data,v,{}), ([0,1,6,7,35],[0,1,6,7,35]))
            with self.assertRaisesRegex(ValueError, "mask area"):
                iso.targets(data, dict(v,coverage=cov*2), {})
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                iso.targets(data, dict(v,mask_sha256="f"*64), {})
            a[170,170], a[169,169] = 0, 255
            Image.fromarray(a).save(path)
            cov[3:5,3:5] = 0
            cov[3,3] = 9/128**2
            self.assertEqual(iso.targets(data,dict(v,mask_sha256=iso.digest(path)),{}),
                             ([0,1,6,7,35],[0,35]))

    def test_gradients_and_raster(self):
        a = np.zeros((672,672), dtype=np.uint8)
        a[112:224,224:336] = 255
        a[112:224,224:336:2] = 0
        a[560:,:] = 255
        f = iso.features(a)
        np.testing.assert_equal(f[8], [127.5,255,0,127.5,1])
        np.testing.assert_equal(f[35], [255,0,0,0,0])
        np.testing.assert_equal(f[14], [0,0,0,0,2])
        np.testing.assert_equal(iso.features(a.T)[13], [127.5,0,255,127.5,1])

    def test_ties_and_unequal_features(self):
        f = np.zeros((36,5))
        self.assertTrue((iso.ranks2(f)==37).all())
        a = iso.match([7],f)
        self.assertEqual((a["dx"],a["dy"],a["placebo"],a["rank_mae"]), (-1,0,[6],0))
        f[[7,35],0] = 1
        self.assertEqual(iso.ranks2(f)[7,0], 71)
        self.assertEqual(iso.match([7],f)["placebo"],[35])
        f[35,0] = 0
        z = iso.match([7],f)
        self.assertAlmostEqual(z["rank_mae"],.1)
        self.assertEqual(z["residuals"]["delta_brightness"],-1)

    def test_translations_no_wrap_or_overlap(self):
        t = [0,5,11,17]
        self.assertEqual(list(iso.translations(t)), [(0,3,[18,23,29,35])])
        z = iso.match(t,np.zeros((36,5)))
        self.assertEqual(z["readable"],[i for i in range(576) if
                         (i%24<20 and (i%24>=4 or i//24%12>=4))])
        self.assertAlmostEqual(z["excluded_fraction"],8/36)
        excluded = iso.match([0,35],np.zeros((36,5)))
        self.assertFalse(excluded["eligible"])
        self.assertEqual(excluded["readable"],[])

    def test_independent_matching(self):
        f = np.random.default_rng(42).integers(0,7,(36,5))
        rank = np.array([[(sum(c < v) + (sum(c == v)+1)/2)/36
                           for v,c in zip(row, f.T)] for row in f])
        t = [7,8,13]
        options = []
        for y in range(5):
            for x in range(5):
                p = [y*6+x+i for i in (0,1,6)]
                if set(t).isdisjoint(p):
                    options.append((abs(rank[t]-rank[p]).mean(),p))
        z = iso.match(t,f)
        self.assertEqual(z["placebo"],min(options)[1])
        self.assertAlmostEqual(z["rank_mae"],min(options)[0])

    def test_build_support_only(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            # Deliberately undecodable queries. Only their identities are checked.
            items = {}
            for role in ("normal","visible"):
                (data/role).write_bytes(role.encode())
                items[role] = dict(image=role, image_sha256=iso.digest(data/role))
            mask = np.zeros((1024,1024), dtype=np.uint8)
            mask[0,0] = 255
            Image.fromarray(mask).save(data/"mask.png")
            cov = np.zeros((24,24))
            cov[0,0] = 9/128**2
            items["visible"].update(mask="mask.png",mask_sha256=iso.digest(data/"mask.png"),
                                    coverage=cov,mask_pixels=1,area_bin="tiny",defect_code="x")
            pair = dict(product="p",camera="c",batch="x",support=dict(R1="R1",R2="R2"),
                        normal=dict(view_id="normal"),visible=dict(view_id="visible"))
            refs = {}
            for s,other in zip(iso.SUPPORTS,(5,35)):
                gray = np.zeros((36,112,112),dtype=np.uint8)
                gray[[0,other]] = 123
                arr = gray.reshape(6,6,112,112).transpose(0,2,1,3).reshape(672,672)
                image = Image.fromarray(arr).convert("RGB")
                path = data/(s+".png")
                image.save(path)
                refs[s] = dict(product="p", camera="c", label=s, pairs=["i"], image=path.name,
                               image_sha256=iso.digest(path), resized_sha256=iso.images.resized_digest(image))
            proof = {}
            a,b = iso.build(data,{"i":pair},items,refs,proof)
            self.assertEqual((a["truth"],b["truth"],a["placebo"],b["placebo"]),([0],[0],[5],[35]))
            self.assertEqual(len(proof),5)
            for name in ("R2.png","normal"):
                path = data/name
                raw = path.read_bytes()
                path.write_text("changed")
                with self.assertRaisesRegex(ValueError,"hash mismatch"):
                    list(iso.build(data,{"i":pair},items,refs,{}))
                path.write_bytes(raw)

    def test_index_and_cross_support(self):
        a = iso.match([7], np.zeros((36,5)))
        b = iso.match([7], np.arange(180).reshape(36,5))
        bad = iso.match([0,35], np.zeros((36,5)))
        rows = [dict(pair_id=str(i),support=s,support_id="id"+s,product="p",camera="c",batch="x",
                     mask_sha256="m",pair_bin="tiny",pair_code="q",unguarded_eligible=i<357,
                     **(bad if i>=351 else a if s=="R1" else b)) for i in range(360) for s in iso.SUPPORTS]
        report = iso.reports(iso.validate(rows))
        self.assertEqual([len(v) for v in report.values()], [2,9,702,351])
        for z in [dict(rows[0], readable=rows[0]["readable"][1:]), dict(rows[0],eligible=False),
                  dict(rows[0],dx=1), rows[1]]:
            with self.assertRaises(ValueError):
                iso.validate([z]+rows[1:])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data = root/"dataset/data"
            data.mkdir(parents=True)
            out = root/"summary/isolate-input"
            out.mkdir(parents=True)
            manifest = data/"MANIFEST.sha256"
            manifest.write_text("synthetic")
            inp = out/"inputs.jsonl"
            inp.write_text("".join(json.dumps(z)+"\n" for z in rows))
            iso.write_json(out/"audit.json",dict(manifest=iso.digest(manifest),gate=True,
                           module=iso.digest(iso.__file__),helpers=iso.helpers(),sha={inp.name:iso.digest(inp)}))
            with patch.object(iso,"X_MANIFEST",iso.digest(manifest)):
                self.assertEqual(iso.eligible_ids(root),sorted(map(str,range(351))))
                inp.write_text("tampered")
                with self.assertRaisesRegex(ValueError,"hash mismatch"):
                    iso.index(root)
