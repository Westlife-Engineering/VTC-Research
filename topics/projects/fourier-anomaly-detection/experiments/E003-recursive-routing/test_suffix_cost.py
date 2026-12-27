"""D49 accounting at both real support sizes, with recovery paths."""
import unittest
from arm_checks import VISUAL,EVIDENCE
import suffix_cost as cost


def fixture(n,kind,gpu_back=False):
    data={}
    for a in cost.ARMS:
        go=kind!="early"
        two=go and a!=cost.PREFIX
        full=go and (a==cost.PREFIX or (kind=="back" if a==cost.HOST else gpu_back))
        transfer=full or (go and a==cost.GPU)
        scan=go and a==cost.HOST
        suffix=(n-8)*cost.MIDDLE
        b=n*(cost.MIDDLE+cost.MERGER)-suffix*int(not transfer)
        x={k:0 for k in (*VISUAL,*EVIDENCE,"action","prefix_maps_sha","merger_sha")}
        x.update(arm=a,prefix_n=8,suffix_n=n-8,signal_scope="prefix" if not go else "full" if full else "pair",
                 early_exit=not full,fallback=full and two,checked_cells=[1,2] if two else [],
                 bank_bytes=b,suffix_uploaded=transfer,host_query_bytes=61440*scan,host_scan_min=suffix*scan,
                 saved_bytes=suffix*(not transfer),branch="L",signals={"upper":1.25})
        data[a]=x
    return data


class Audit(unittest.TestCase):
    def test_actual_sizes(self):
        for n in (12,32):
            for k in ("early","pair","back"):
                for fallback in (False,True):
                    data=cost.linked(fixture(n,k,fallback))
                    h,d=data[cost.HOST],data[cost.GPU]
                    self.assertEqual(h["extra_vs_device"],(k=="back")*(n-8)*17694720)
                    self.assertEqual(h["extra_pair_d2h"],(k!="early")*(61440+96))
                    self.assertEqual(d["extra_pair_d2h"],(k!="early")*192)
                    self.assertEqual(h["rows"],3*2304*(8 if k=="early" else n+(n-8)*(k=="back")))
                    self.assertEqual(h["pairs"],3*2304*((8 if k!="back" else n)*2304+(n-8)*8*(k!="early")))

    def test_corruption(self):
        for key in ("host_scan_min","bank_bytes","host_query_bytes","prefix_maps_sha","suffix_n","score"):
            data=fixture(32,"pair")
            data[cost.HOST][key]+=1
            with self.assertRaises(AssertionError):
                cost.linked(data)

    def test_tail(self):
        vals=[cost.linked(fixture(32,k))[cost.HOST] for k in ["early"]*10+["pair"]*9+["back"]]
        a=cost.aggregate("MVTec","A",cost.HOST,vals)
        self.assertEqual(a["extra_vs_device_p95"],0)
        self.assertEqual(a["extra_vs_device_p100"],24*cost.MIDDLE)
        self.assertEqual(a["h2d_p50"],a["h2d_p95"])


if __name__=="__main__":unittest.main()
