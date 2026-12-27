"""D65. Deterministic fixtures, unrelated to the contents of any ticket table."""
import copy
import unittest
from common import cutoff
from sealproof.attest_event import independent,rank,rules
from sealproof.attestation import canonical_runtime
from sealproof.events import ARMS,MODES,command,plan,setting


def example(i,n,dev):
    return dict(batch=f"b{i}",ref=[f"{i}r{q}" for q in range(8)],dev=[f"{i}q{q}" for q in range(dev)],
                train=[f"{i}t{q}" for q in range(16)],donors=[f"{i}d{q}" for q in range(n)])


def runtime(tmp):
    generated="_remote_module_non_scriptable"
    name=tmp+"/"+generated+".py"
    local={"__main__":"receiver.py","__mp_main__":"receiver.py","layers":"layers.py","device":"device.py",
           "fastpixels":"fastpixels/__init__.py","fastpixels.coeff":"fastpixels/coeff.py",
           "fastpixels.runtime":"fastpixels/runtime.py"}
    origins={k:"@/"+v for k,v in local.items()}
    origins[generated]=name
    files={v:"a"*64 for v in origins.values()}
    pack={k:"a"*64 for k in local.values()}
    pack["head.npz"]="c"*64
    m=dict(algorithms=True,binary="fixture",capability=[7,5],cpu_threads=1,cuda="11.8",cudnn=False,
           device="NVIDIA GeForce RTX 2080 Ti",flags=["-I"],interpreter="fixture",origins=origins,
           python="3",tf32=False,torch="2.5.1+cu118",unresolved=[],roots=["@/.",tmp],files=files)
    return m,pack


class Contracts(unittest.TestCase):
    def test_events(self):
        groups=[example(i,n,m) for i,(n,m) in enumerate(zip((31,27,32,29,30,30),(43,43,106,102,107,105),strict=True))]
        for mode,count in zip(MODES,(146,3552,1854),strict=True):
            sent=plan(groups,mode)
            private=groups[:1] if mode=="probe" else groups
            checked=sum((independent(b,i,mode) for i,b in enumerate(private)),[])
            self.assertEqual(sent,checked)
            self.assertEqual(len(sent),count)
            nonces={command(mode,"fake-run","fake-policy",j,item,{})["nonce"] for j,item in enumerate(sent)}
            self.assertEqual(len(nonces),count)
            self.assertNotIn(command(mode,"other-run","fake-policy",0,sent[0],{})["nonce"],nonces)
        with self.assertRaises(ValueError):
            plan([example(2,33,12)],"dense")

    def test_ranks_and_padding(self):
        for n in range(1,122):
            for plus in (False,True):
                for values in (list(range(n)),[.1*(i%4) for i in range(n)]):
                    self.assertEqual(rank(values,plus),cutoff(values,plus))
        self.assertIsNone(rank(list(range(18)),True))
        self.assertEqual(rank(list(range(19)),True),18)
        for n in range(27,33):
            b=example(3,n,10)
            x={q:{k:(i+j)%8*.1 for j,k in enumerate(ARMS)} for i,q in enumerate(b["train"]+b["donors"])}
            self.assertEqual(setting(b,x),rules(b,x))
            x.pop(b["train"][0])
            for fn in (setting,rules):
                with self.assertRaises(ValueError):
                    fn(b,x)

    def test_runtime_binding(self):
        m,pack=runtime("/tmp/tmpM54321")
        exact=canonical_runtime(m,pack)
        self.assertEqual(exact,canonical_runtime(*runtime("/tmp/tmpW_c90")))
        self.assertEqual(m["roots"][-1],"/tmp/tmpM54321")
        x=copy.deepcopy(m)
        x["files"][x["origins"]["_remote_module_non_scriptable"]]="b"*64
        self.assertNotEqual(exact,canonical_runtime(x,pack))
        for change in (lambda r:r["roots"].append("/tmp/extra"),
                       lambda r:r["origins"].update(extra="@/layers.py"),
                       lambda r:r["files"].update({"@/extra.py":"a"*64}),
                       lambda r:r["files"].update({"@/receiver.py":"b"*64}),
                       lambda r:r.update(cpu_threads=2)):
            x=copy.deepcopy(m)
            change(x)
            with self.assertRaises(ValueError):
                canonical_runtime(x,pack)


if __name__=="__main__":
    unittest.main()
