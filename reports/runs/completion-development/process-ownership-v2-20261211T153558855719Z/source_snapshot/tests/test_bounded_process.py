"""Real short subprocess contracts; these tests never target an existing user PID."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from bounded_process import run_owned,active_process


@unittest.skipUnless(os.name=='nt','Windows Job Object baseline')
class BoundedProcessTests(unittest.TestCase):
    def test_normal_exit_preserves_original_stdout(self):
        with tempfile.TemporaryDirectory()as temporary:
            base=Path(temporary)
            with (base/'out').open('wb')as out,(base/'err').open('wb')as err:
                result=run_owned([sys.executable,'-c','print("actual child output")'],cwd=base,stdout=out,stderr=err,timeout=10)
            self.assertEqual(result['exit_code'],0);self.assertTrue(result['cleanup_success']);self.assertFalse(result['timed_out'])
            self.assertIn(b'actual child output',(base/'out').read_bytes())
    def test_timeout_owns_descendants_but_not_unrelated_test_process(self):
        with tempfile.TemporaryDirectory()as temporary:
            base=Path(temporary)
            grandchild="import os,time;from pathlib import Path;Path("+repr(str(base/'grandchild.pid'))+").write_text(str(os.getpid()));time.sleep(60)"
            child="import os,subprocess,sys,time;from pathlib import Path;Path("+repr(str(base/'child.pid'))+").write_text(str(os.getpid()));subprocess.Popen([sys.executable,'-c',"+repr(grandchild)+"]);time.sleep(60)"
            parent="import subprocess,sys,time;subprocess.Popen([sys.executable,'-c',"+repr(child)+"]);time.sleep(60)"
            unrelated=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try:
                with (base/'out').open('wb')as out,(base/'err').open('wb')as err:
                    result=run_owned([sys.executable,'-c',parent],cwd=ROOT,stdout=out,stderr=err,timeout=2)
                self.assertEqual(result['exit_code'],124);self.assertTrue(result['timed_out']);self.assertTrue(result['cleanup_success'])
                for name in ('child.pid','grandchild.pid'):
                    pid=int((base/name).read_text());self.assertIn(pid,result['pids_before_cleanup']);self.assertFalse(active_process(pid))
                self.assertIsNone(unrelated.poll());self.assertTrue(active_process(unrelated.pid))
            finally:
                unrelated.terminate();unrelated.wait(timeout=10)


if __name__=='__main__':unittest.main()
