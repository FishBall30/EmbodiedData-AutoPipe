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
            self.assertEqual(source.read_bytes(),target.read_bytes());self.assertEqual(record['size_bytes'],16)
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
    def test_prepare_only_receipt_can_reference_running_parent_without_claiming_complete(self):
        with tempfile.TemporaryDirectory()as temporary:
            base=Path(temporary);samples=base/'data/processed/samples';samples.mkdir(parents=True)
            (base/'configs').mkdir();(base/'configs/completion.json').write_text('{"frozen":true}')
            (samples/'samples.json').write_text(json.dumps({'decoded_frames':55000,'sampled_frames':250,'frame_ids':[0,274,549,824,1099]}))
            receipt={'scope':'completed_prepare_only','prepare_exit_code':0,'parent_working_tree_clean':True,'parent_status_at_snapshot':'running',
                'samples_path':'data/processed/samples','artifacts_sha256':recorder.artifacts(samples),'protocol':{'frozen':True}}
            path=base/'receipt.json';path.write_text(json.dumps(receipt))
            with patch.object(recorder,'ROOT',base):
                self.assertEqual(recorder.checked_sample_receipt(path)['parent_status_at_snapshot'],'running')
                (samples/'samples.json').write_text('{}')
                with self.assertRaises(ValueError):recorder.checked_sample_receipt(path)
    def test_analysis_rejects_incomplete_vlm_run(self):
        with tempfile.TemporaryDirectory()as temporary:
            path=Path(temporary)/'run.json';path.write_text(json.dumps({'status':'running','phase':'vlm_raw'}))
            with self.assertRaises(ValueError):recorder.checked_vlm_run(path)
    def test_geometry_only_resume_keeps_failed_parent_and_checks_output_bytes(self):
        with tempfile.TemporaryDirectory()as temporary:
            base=Path(temporary);(base/'configs').mkdir();(base/'configs/completion.json').write_text('{"frozen":true}')
            outputs={}
            for name in ('samples','perception','tracking'):
                folder=base/'data/processed'/name;folder.mkdir(parents=True);(folder/'value.json').write_text('{"fixture":true}')
                outputs[name]={'path':folder.relative_to(base).as_posix(),'artifacts_sha256':recorder.artifacts(folder)}
            receipt={'scope':'completed_cpu_stages_from_failed_parent','parent_status':'failed','failed_stage':'geometry','parent_working_tree_clean':True,'parent_source_unchanged':True,
                     'protocol':{'frozen':True},'outputs':outputs,'inherited_steps':{name:{'exit_code':0,'passed':True}for name in ('prepare','perception','tracking')}}
            path=base/'receipt.json';path.write_text(json.dumps(receipt))
            with patch.object(recorder,'ROOT',base):
                self.assertEqual(recorder.checked_cpu_resume_receipt(path)['parent_status'],'failed')
                for key,value in (('parent_status','running'),('parent_source_unchanged',False),('failed_stage','tracking')):
                    path.write_text(json.dumps({**receipt,key:value}))
                    with self.assertRaises(ValueError):recorder.checked_cpu_resume_receipt(path)
                path.write_text(json.dumps(receipt));(base/'data/processed/tracking/value.json').write_text('{}')
                with self.assertRaises(ValueError):recorder.checked_cpu_resume_receipt(path)


if __name__=='__main__':unittest.main()
