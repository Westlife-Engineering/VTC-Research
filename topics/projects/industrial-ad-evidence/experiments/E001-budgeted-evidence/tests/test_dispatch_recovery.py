"""Supervisor lifecycle and interruption handling with isolated tiny child processes."""
import signal
import subprocess as sp
import sys
import time
import unittest
from unittest.mock import patch

from dispatch import reserve,wait_for_worker


class TestLease(unittest.TestCase):
    def test_cpu_no_descriptor(self):
        h,c,descriptors = reserve(True,0,None)
        self.assertIsNone(h)
        self.assertEqual((c["uuid"],descriptors),("",()))

    def test_worker_retains_both_after_parent_close(self):
        import fcntl
        from pathlib import Path
        from tempfile import TemporaryDirectory

        fake = [dict(name="local",index=i,uuid=f"dummy-{i}") for i in (0,1)]
        with TemporaryDirectory() as root, patch("dispatch.LOCKS",Path(root)), patch("dispatch.cards",return_value=fake):
            lease,card,fds = reserve(False,0,None,2)
            with lease:
                self.assertEqual(card["uuid"],"dummy-0,dummy-1")
                self.assertEqual(len(set(fds)),2)
                worker = sp.Popen([sys.executable,"-B","-c","input()"],stdin=sp.PIPE,
                                   start_new_session=True,pass_fds=fds)
            with worker:
                for i in (0,1):
                    with (Path(root)/f"dummy-{i}.lock").open("a+") as handle:
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                worker.communicate(b"done\n",timeout=5)
                self.assertEqual(worker.returncode,0)
            second,_,_ = reserve(False,0,None,2)
            second.close()


class TestLifecycle(unittest.TestCase):
    def child(self,code):
        p = sp.Popen([sys.executable,"-B","-c",code],start_new_session=True)
        def close():
            if p.poll() is None:
                p.kill()
            p.wait(timeout=3)
        self.addCleanup(close)
        return p

    def test_exit(self):
        child = self.child("raise SystemExit(75)")
        self.assertEqual((75,""),wait_for_worker(child,time.monotonic()+5,[]))

    def test_stop(self):
        for events,reason in (([signal.SIGTERM],"dispatcher SIGTERM"),([],"TimeoutExpired")):
            child = self.child("import time;time.sleep(60)")
            rc,message = wait_for_worker(child,time.monotonic(),events)
            self.assertEqual(message,reason)
            self.assertEqual(rc,-signal.SIGTERM)
            self.assertEqual(rc,child.poll())

    def test_worker_already_gone(self):
        child = self.child("pass")
        child.wait(timeout=4)
        with patch("dispatch.os.killpg") as kill:
            rc,message = wait_for_worker(child,time.monotonic(),[signal.SIGHUP])
            self.assertEqual((rc,message),(0,"dispatcher SIGHUP"))
            kill.assert_not_called()

class TestSourceVersions(unittest.TestCase):
    def test_independent_of_checkout(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import dispatch
        with TemporaryDirectory() as d:
            root = Path(d)
            source = root/"code"
            cache = root/"blobs"
            source.write_bytes(b"source")
            old = root/"copy1"
            new = root/"copy2"
            key,mode,size = dispatch.store_source(source,old,cache)
            self.assertEqual((mode,size),("created",6))
            self.assertEqual(dispatch.store_source(source,new,cache),(key,"shared",6))
            self.assertEqual(old.stat().st_ino,new.stat().st_ino)
            self.assertNotEqual(old.stat().st_ino,source.stat().st_ino)
            self.assertEqual(old.stat().st_mode&0o777,0o400)
            source.write_bytes(b"new")
            self.assertNotEqual(dispatch.store_source(source,root/"copy3",cache)[0],key)
            (cache/key[:2]/key).unlink()
            self.assertEqual(new.read_bytes(),b"source")
            self.assertEqual(old.read_bytes(),b"source")

    def test_concurrent_publish(self):
        from concurrent.futures import ThreadPoolExecutor
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import dispatch
        with TemporaryDirectory() as d:
            root = Path(d)
            source = root/"input"
            cache = root/"blobs"
            source.write_bytes(b"sample"*10000)
            def writer(i):
                return dispatch.store_source(source,root/str(i),cache)
            with ThreadPoolExecutor(max_workers=8) as pool:
                outputs = list(pool.map(writer,range(16)))
            self.assertEqual(len({o[0] for o in outputs}),1)
            self.assertEqual(sum(o[1]=="created" for o in outputs),1)
            self.assertTrue(all((root/str(i)).read_bytes()==source.read_bytes() for i in range(16)))

    def test_bad_copy_bypassed(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import dispatch
        with TemporaryDirectory() as d:
            root = Path(d)
            source = root/"input"
            source.write_text("new")
            cache = root/"store"
            name = dispatch.digest(source)
            blob = cache/name[:2]/name
            blob.parent.mkdir(parents=True)
            blob.write_text("old")
            blob.chmod(0o400)
            self.assertEqual(dispatch.store_source(source,root/"clone",cache)[1],"bypass")
            self.assertEqual(blob.read_text(),"old")
            self.assertEqual((root/"clone").read_text(),"new")
