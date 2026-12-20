from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from s0.capture import TRAIN_GRID, load_rasters
from s0.geometry import WIDTH
from s0.manifest import View
from s0.materialized import read_part, split_ids, validate, write_part
from s0.records import canonical, sha_file


class FrozenParts(unittest.TestCase):
    def test_strict_default_and_interpolated_release_png(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            source, target = folder/"image.png",folder/"mask.png"
            Image.new("RGB",(1024,1024)).save(source)
            mask = np.zeros((1024,1024),dtype=np.uint8)
            mask[0,0],mask[-1,-1] = 1,7
            Image.fromarray(mask).save(target)
            view = View("v","o","a","train",sha_file(source),"visible","official",sha_file(target))
            with self.assertRaises(ValueError):
                load_rasters(view,source,target,TRAIN_GRID)
            _,coverage = load_rasters(view,source,target,TRAIN_GRID,release_png=True)
            self.assertEqual(coverage.nonzero().flatten().tolist(),[0,575])
            self.assertAlmostEqual(float(coverage.sum())*1024**2/576,2.,places=5)

    def test_identity_and_corruption(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            x = torch.zeros((2,576,WIDTH),dtype=torch.bfloat16)
            y = torch.zeros(2,576)
            y[0,0]=.25
            meta = dict(visibility=["visible","normal"],ids=["a","b"])
            rec = write_part(folder,0,meta,x,y)
            a,b = read_part(folder,0,meta,rec)
            self.assertTrue(torch.equal(x,a) and torch.equal(y,b))
            with self.assertRaises(ValueError):
                read_part(folder,0,dict(meta,ids=["b","a"]),rec)
            with self.assertRaises(ValueError):
                validate(x,y.flip(0),meta["visibility"])
            with (folder/rec["file"]).open("ab") as handle:
                handle.write(b"x")
            with self.assertRaises(ValueError):
                read_part(folder,0,meta,rec)

    def test_exact_sizes_and_subsets(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"splits.json"
            train = [str(i) for i in range(8192)]
            data = dict(smoke=train[:128],design=[f"d{i}" for i in range(512)])
            for n in (4096,8192):
                manifest = dict(data,train=train[:n])
                path.write_bytes(canonical(manifest))
                self.assertEqual(split_ids(path,sha_file(path)),manifest)
            manifest["design"][0]=train[0]
            path.write_bytes(canonical(manifest))
            with self.assertRaises(ValueError):
                split_ids(path,sha_file(path))
