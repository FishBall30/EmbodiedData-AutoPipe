"""Small provenance-boundary checks; no fixture is represented as model inference."""
from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import record_completion as recorder
import verify_completion_clone as clone


class CompletionRecordingTests(unittest.TestCase):
    def test_cache_copy_retains_exact_bytes_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory()as temporary:
            base=Path(temporary);source=base/'source';target=base/'nested/target'
            source.write_bytes(b'original\r\nbytes\x00')
            record=clone.copy_checked_file(source,target)
            self.assertEqual(source.read_bytes(),target.read_bytes());self.assertEqual(record['size_bytes'],17)
            self.assertIn('existing',record['origin'])
            with self.assertRaises(FileExistsError):clone.copy_checked_file(source,target)
    def test_vlm_input_rejects_incomplete_scope_before_consuming_outputs(self):
        with tempfile.TemporaryDirectory()as temporary:
            path=Path(temporary)/'run.json'
            for value in ({'status':'running'},{'status':'completed','exit_code':0,'phase':'vlm','source_unchanged_during_run':True},
                          {'status':'completed','exit_code':0,'phase':'cpu','source_unchanged_during_run':True,'outputs':{}}):
                path.write_text(json.dumps(value))
                with self.assertRaises(ValueError):recorder.checked_input_run(path)
    def test_cpu_input_manifest_does_not_allow_arbitrary_path(self):
        with tempfile.TemporaryDirectory()as temporary:
            base=Path(temporary);path=base/'run.json'
            outputs={key:{'path':'../escaped','artifacts_sha256':{}}for key in ('samples','perception','tracking','geometry')}
            path.write_text(json.dumps({'status':'completed','exit_code':0,'phase':'cpu','source_unchanged_during_run':True,'outputs':outputs}))
            with patch.object(recorder,'ROOT',base):
                with self.assertRaises(ValueError):recorder.checked_input_run(path)


if __name__=='__main__':unittest.main()
