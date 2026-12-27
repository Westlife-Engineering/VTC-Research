import unittest
from copy import deepcopy
from pathlib import Path
import geometry_tower as gt
import mosaic_tower as mt
import geometry_verify as z
import stage_geometry


def mock():
    o=dict(id="s",role="A",sha256="0"*64)
    batch,audit={},{}
    for arm,(w,r,l) in z.DESIGN.items():
        code=2*w+r
        active=str(code)*64
        ph=str(l+4)*64
        side=12*(1+l)
        tower=dict(**z.PHYS[w,r],pixels_sha="5"*64,active_sha=active)
        batch[arm]=dict(**o,arm=arm,action=arm,readout_arm=arm,branch="single",order=[],selected=[],
            hit=None,defect=None,coverage=None,x=None,refs=0,steps=0,calls=1,yes=-1.,no=-1.,score=0.,
            ids_hash="0"*64,mask_hash="1"*64,position_hash=ph,position_hash_full="8"*64 if l else ph,
            active_sha=active,visual_hash=active,l=l,grid=[side]*2,n=side**2,text_rows=37,k=144,lm_rows=181,
            tower=tower)
        hashes=dict.fromkeys(z.HASHES,"5"*64)
        hashes.update(active_sha=active,rotary_sha=str(code+6)*64)
        audit[f"{w}{r}"]=dict(physical=[576]*34+[144],hashes=hashes)
    return o,batch,audit


class GeometryReceipt(unittest.TestCase):
    def test_required_controls(self):
        _,batch,audit=mock()
        self.assertEqual(z.cross(batch,audit,required=True),4)
        for bad in (None,[],{},dict(audit,extra={}),{k:v for k,v in audit.items() if k!="11"}):
            self.assertRaises(AssertionError,z.cross,batch,bad,required=True)
        self.assertEqual(z.cross(batch),4)

    def test_exact_shard_files(self):
        p=Path("shard-00/predictions.jsonl")
        c=p.with_name("controls.jsonl")
        for audit in (False,True):
            files={str(p):{}}
            if audit:
                files[str(c)]={}
            done=dict(audit=audit,files=files)
            z.shard_files(done,p,audit)
            for missing in files:
                bad={k:v for k,v in files.items() if k!=missing}
                self.assertRaises(AssertionError,z.shard_files,dict(done,files=bad),p,audit)
            self.assertRaises(AssertionError,z.shard_files,dict(done,audit=not audit),p,audit)
            self.assertRaises(AssertionError,z.shard_files,dict(done,files=dict(files,extra={})),p,audit)
        self.assertRaises(AssertionError,z.shard_files,dict(done,audit=False),p,False)

    def test_layout(self):
        for (w,r),t in z.PHYS.items():
            q=gt.layout(w,r)
            self.assertEqual(mt._sha(q.window),t["window_sha"])
            self.assertEqual(mt._sha(q.keep),t["rotary_ids_sha"])
            self.assertEqual((q.cu[1:]-q.cu[:-1]).tolist(),t["window_lengths"])

    def test_changes(self):
        s,b,a=mock()
        for k,row in b.items():
            z.row(row,s,k)
        self.assertEqual(z.cross(b,a),4)
        for key,val in (("l",1),("score",1),("k",576),("active_sha","7"*64),("grid",[24]*2)):
            with self.assertRaises(AssertionError):
                z.row(dict(b[z.ARMS[0]],**{key:val}),s,z.ARMS[0])
        for key in ("w","rotary_ids_sha","window_lengths"):
            r=deepcopy(b[z.ARMS[3]])
            r["tower"][key]=0 if key!="w" else 1
            self.assertRaises(AssertionError,z.row,r,s,z.ARMS[3])

    def test_invariants(self):
        _,b,a=mock()
        for key in ("embed_sha","window_embed_sha","active_sha","pixels_sha"):
            u=deepcopy(a)
            u["00"]["hashes"][key]="8"*64
            self.assertRaises(AssertionError,z.cross,b,u)
        b[z.ARMS[-1]]["position_hash"]="9"*64
        self.assertRaises(AssertionError,z.cross,b)

    def test_design(self):
        x=stage_geometry.comparisons()
        pairs=[(a,b) for a,b in x["pairs"] if b in z.ARMS]
        self.assertEqual(len(pairs),28)
        self.assertTrue(all(a>b for a,b in pairs))
        self.assertEqual(len(x["factorials"]),3)
        self.assertEqual({x["budgets"][k] for k in z.ARMS},{0})
