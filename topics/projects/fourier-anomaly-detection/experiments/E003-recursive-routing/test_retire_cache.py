"""Exercise the R01 archive contract with isolated test files only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import retire_cache as c


class CacheSafety(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory(dir=c.R/"tmp")
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        for key in ("HEADERS","INTENT","CACHE"):
            p=patch.object(c,key,self.root/key)
            p.start()
            self.addCleanup(p.stop)
        self.index=self.root/"index"
        self.index.write_bytes(b"test index")
        c.HEADERS.write_bytes(b"headers")

    def test_no_retirement_with_missing_evidence(self):
        with self.assertRaises(AssertionError):
            c.durable_intent(self.index,4,3)
        self.assertFalse(c.INTENT.exists())

    def test_archive_restart_and_damage(self):
        h=c.durable_intent(self.index,4,4)
        self.assertEqual(h,c.durable_intent(self.index,4,2))
        self.assertEqual(h,c.sha(c.INTENT))
        c.HEADERS.write_bytes(b"headers!")
        with self.assertRaises(AssertionError):
            c.durable_intent(self.index,4,1)
        c.HEADERS.write_bytes(b"headers")
        self.index.write_bytes(b"wrong index")
        with self.assertRaises(AssertionError):
            c.durable_intent(self.index,4,1)

    def test_path_and_file_identity(self):
        p=c.location("/arbitrary/client/path")
        self.assertTrue(p.is_relative_to(c.CACHE))
        p.parent.mkdir(parents=True)
        p.write_bytes(b"x")
        self.assertEqual(c.fingerprint(p)[2],1)
        p.unlink()
        p.symlink_to(c.HEADERS)
        with self.assertRaises(AssertionError):
            c.fingerprint(p)
        p.unlink()
        p.hardlink_to(c.HEADERS)
        with self.assertRaises(AssertionError):
            c.fingerprint(p)

    def test_publish_does_not_clobber(self):
        old=self.root/"headers.part"
        old.write_bytes(b"foreign")
        partial=self.root/"headers.current.part"
        partial.write_bytes(b"new")
        with self.assertRaises(FileExistsError):
            c.publish_headers(partial)
        self.assertEqual(c.HEADERS.read_bytes(),b"headers")
        self.assertEqual(partial.read_bytes(),b"new")
        c.HEADERS.unlink()
        c.publish_headers(partial)
        self.assertEqual(c.HEADERS.read_bytes(),b"new")
        self.assertEqual(old.read_bytes(),b"foreign")
        self.assertFalse(partial.exists())
        c.fingerprint(c.HEADERS)

    def test_identify_expected_bytes_only(self):
        sid="test-item"
        p=c.location(sid)
        p.parent.mkdir(parents=True)
        meta={k:dict(data_offsets=[0,1]) for k in c.STAMPS}
        meta["__metadata__"]=dict(id=sid,model=c.BASE)
        header=c.json.dumps(meta).encode()
        prefix=len(header).to_bytes(8,"little")+header
        p.write_bytes(prefix+b"x")
        item={"file":c.sha(p)}
        path,mark,rec=c.identify(sid,item)
        self.assertEqual((path,mark),(p,c.fingerprint(p)))
        self.assertEqual(c.base64.b64decode(rec["header"]),prefix)
        p.write_bytes(prefix+b"y")
        with self.assertRaises(AssertionError):
            c.identify(sid,item)
