import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

SPEC=importlib.util.spec_from_file_location('parallel_fetch',Path(__file__).resolve().parents[1]/'scripts/fetch_completion_parallel.py')
fetch=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(fetch)

class ParallelDownloadTests(unittest.TestCase):
    def test_absent_chunk_needs_network_not_fake_reuse(self):
        with tempfile.TemporaryDirectory()as folder:self.assertIsNone(fetch.reuse_chunk(Path(folder),0,0,2,3))
    def test_verified_previous_attempt_reuse(self):
        with tempfile.TemporaryDirectory()as folder:
            root=Path(folder);(root/'000000.chunk').write_bytes(b'abc')
            fetch.base.write(root/'000000.json',{'range':[0,2,3],'sha256':hashlib.sha256(b'abc').hexdigest(),'run_id':'previous-real-run'})
            record=fetch.reuse_chunk(root,0,0,2,3)
            self.assertEqual(record['status'],'reused_verified');self.assertEqual(record['reused_from_run_id'],'previous-real-run')
            with self.assertRaises(ValueError):fetch.reuse_chunk(root,0,0,2,4)
            (root/'000000.chunk').write_bytes(b'xyz')
            with self.assertRaises(ValueError):fetch.reuse_chunk(root,0,0,2,3)
    def test_orphan_chunk_not_trusted(self):
        with tempfile.TemporaryDirectory()as folder:
            root=Path(folder);(root/'000000.chunk').write_bytes(b'abc')
            with self.assertRaises(ValueError):fetch.reuse_chunk(root,0,0,2,3)
if __name__=='__main__':unittest.main()
