"""Counterexamples for cross-grid mean, gate units, policy and reference size."""
import unittest
import resolution_verify as v


def info(cross):
    n=32*(576 if cross else 484)
    used=not cross
    return dict(loaded=v.FIELDS,query_cells=484,reference_rows=n,merger_bytes=n*3584*2,middle_bytes=n*1280*6,
                bank_bytes=n*7424*2,layer_sha=dict.fromkeys(v.FIELDS,"6"*64),maps_sha="f"*64,
                gram_sha="d"*64,merger_sha="6"*64,peak_cells=[8,9],peak_values=[2.,2.],
                gate="H",pool=4.,cut=4.,residual_used=used,nn_sha="e"*64 if used else None,
                residual_sha="7"*64 if used else None)


class Verify(unittest.TestCase):
    def test_library(self):
        for cross in (False,True):
            t=info(cross)
            v.verify_maps(t,32,cross)
            with self.assertRaises(AssertionError):
                v.verify_maps(t,32,not cross)
            for pack in (dict(gate="L"),dict(peak_cells=[9,8]),dict(pool=32.),dict(peak_cells=[484,2]),
                         dict(reference_rows=484),dict(bank_bytes=t["bank_bytes"]+1)):
                with self.assertRaises(AssertionError):
                    v.verify_maps(dict(t,**pack),32,cross)

    def test_policy(self):
        t=info(True)
        ids=list(range(192))
        a=v.ACTIONS["H"]
        s=dict(arm=v.CROSS,policy="auto",k=192,n=484,grid=[22,22],text_rows=37,hit=None,defect=None,coverage=None,
               gate="H",gate_pool=4.,gate_cut=4.,branch="H",action=a,signals=dict(pool=32.,cut=32.),
               bank_bytes=t["bank_bytes"],residual_used=False,dual=False,local_used=False,steps=192,tracks={a:192},
               order=ids[::-1],selected=ids,yes=-2.,no=-3.,score=1.,position_hash="1"*64,active_sha="2"*64)
        v.verify_row(s,v.CROSS,t)
        for pack in (dict(n=576),dict(gate_cut=32.),dict(branch="L"),dict(steps=161),dict(hit=0),
                     dict(order=ids[:-1]+[0]),dict(selected=ids[::-1]),dict(order=ids[:-1]+[484]),
                     dict(signals=dict(pool=4.,cut=4.)),dict(bank_bytes=info(False)["bank_bytes"])):
            with self.assertRaises(AssertionError):
                v.verify_row(dict(s,**pack),v.CROSS,t)


if __name__=="__main__":
    unittest.main()
