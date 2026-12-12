"""Document already archived formal VLM evidence; no inference or thresholds changed."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
FIXED_B = 'b353ba960dc4fe4f99e023a7dbaf87f6c9fe1ae8'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path, value): Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
def git(*args): return subprocess.check_output(['git', *args], cwd=ROOT)


def main():
    base = git('rev-parse', 'HEAD').decode().strip()
    if git('status', '--porcelain=v1', '--untracked-files=all').strip(): raise ValueError('clean base required')
    mapping = ROOT / 'reports/completion_requirement_evidence.json'; old_bytes = mapping.read_bytes(); old = json.loads(old_bytes)
    git_map_bytes = git('show', base + ':reports/completion_requirement_evidence.json')
    normalization = None
    if git_map_bytes != old_bytes:
        # This generated JSON document is declared LF text, unlike raw runs.
        attrs = git('check-attr', '--source=' + base, 'text', 'eol', 'filter', 'working-tree-encoding', '--', 'reports/completion_requirement_evidence.json').decode()
        if (old_bytes.replace(b'\r\n', b'\n') != git_map_bytes or b'\0' in old_bytes
                or ': text: auto' not in attrs or ': eol: lf' not in attrs
                or ': filter: unspecified' not in attrs or ': working-tree-encoding: unspecified' not in attrs):
            raise ValueError('map differs beyond declared LF document checkout representation')
        normalization = 'Generated requirement JSON checkout CRLF; exact LF Git identity separately retained. No raw run normalization.'
    run_path = ROOT / 'reports/runs/segment-vlm-formal-v1/run.json'; run = read(run_path)
    summary_path = run_path.parent / 'vlm.summary.json'; summary = read(summary_path)
    for path in (run_path, summary_path):
        if git('show', FIXED_B + ':' + path.relative_to(ROOT).as_posix()) != path.read_bytes(): raise ValueError('fixed B source drift')
    if (run['status'], run['exit_code'], summary['actual_calls'], summary['valid_strict_json']) != ('completed', 0, 100, 4): raise ValueError('unexpected formal result')
    raw = [read(p) for p in sorted((run_path.parent / 'raw_model_calls').glob('*/raw.json'))]
    frames = [(r['episode_id'], f['frame_id']) for r in raw for f in r['source_signal_segment']['frames']]
    if (len(raw), sum(r['parsed'] is not None for r in raw), len(frames), len(set(frames))) != (100, 4, 300, 299): raise ValueError('raw call/frame denominator differs')
    finishes = dict(Counter(r['finish_reason'] for r in raw))
    if finishes != {'eos': 100}: raise ValueError('finish reason differs')
    independent = ROOT.parent / 'portfolio_delivery/segment_vlm_audit/formal-v1'
    audit = read(independent / 'result.json')
    if audit['commit'] != FIXED_B or audit['status'] != 'formal_100_vlm_evidence_verified' or audit['gpu_used'] is not False or audit['model_inference_performed'] is not False: raise ValueError('independent scope/commit differs')
    if audit['auditor_sha256'] != sha(independent / 'audit_segment_vlm.py'): raise ValueError('auditor source hash differs')
    if audit['vlm']['counts'] != summary['signal_consistency_denominators'] or audit['vlm']['valid_strict_json'] != 4: raise ValueError('independent counts differ')
    identity = read(ROOT / run['outputs']['vlm']['path'] / 'execution_identity.json')
    frozen = {name: sha(ROOT / name) for name in identity['source_files_sha256']}
    if frozen != identity['source_files_sha256']: raise ValueError('algorithm identity changed')
    frozen['configs/dense_completion.json'] = sha(ROOT / 'configs/dense_completion.json')
    if frozen['configs/dense_completion.json'] != identity['config_sha256']: raise ValueError('config changed')
    copied = ROOT / 'reports/runs/segment-vlm-independent-audit-v1'; copied.mkdir(parents=True, exist_ok=False)
    files = {}
    for name in ('result.json', 'audit_segment_vlm.py'):
        expected = sha(independent / name); shutil.copyfile(independent / name, copied / name)
        if sha(copied / name) != expected or sha(independent / name) != expected: raise ValueError('audit copy drift')
        files[name] = {'sha256': expected, 'size_bytes': (copied / name).stat().st_size}
    copied_at = datetime.now(timezone.utc).isoformat()
    write(copied / 'copy_receipt.json', {'scope': 'Byte-identical archival copy of an already completed independent CPU audit; no new audit execution',
        'copied_at': copied_at, 'original_directory': 'projects/portfolio_delivery/segment_vlm_audit/formal-v1',
        'original_observed_at': audit['observed_at'], 'original_seconds': audit['seconds'], 'original_evidence_commit': FIXED_B,
        'files': files, 'original_status': audit['status'], 'new_model_calls': 0, 'new_audit_execution': False,
        'dependency_boundary': 'The captured auditor imports shared delivery_evidence; this archival source is not a new standalone invocation.',
        'human_semantic_accuracy_established': False})
    value = json.loads(old_bytes); item = next(r for r in value['requirements'] if r['id'] == 'EMB-05')
    retained_old_denominators = json.loads(json.dumps(item['denominators']))
    item['denominator_scope'] = 'denominators retains the original 50 episode/five-view VLM run; signal_bridge_denominators is the separate fixed 100 signal-segment run. Never pool 3/50 and 4/100.'
    bridge = {'candidate_signal_segments': summary['candidate_segments'], 'preselected_signal_segments': summary['planned_selected_segments'],
        'actual_model_calls': len(raw), 'new_calls': summary['new_model_calls'], 'recovered_calls': summary['recovered_calls'],
        'strict_contract_valid_calls': 4, 'strict_contract_failed_calls': 96, 'finish_reason_counts': finishes,
        'image_references': len(frames), 'unique_episode_frame_images': len(set(frames)),
        'unselected_segments_not_annotated_by_this_run': summary['candidate_segments'] - len(raw),
        'signal_consistency': summary['signal_consistency_denominators'], 'semantic_accuracy': None, 'human_review': 'pending'}
    item['signal_bridge_denominators'] = bridge
    item['signal_bridge_identity'] = {'run': run_path.relative_to(ROOT).as_posix(), 'run_sha256': sha(run_path),
        'producer_code_commit': run['code_commit'], 'evidence_commit': FIXED_B, 'plan_sha256': summary['plan_sha256'],
        'fresh_code_checkout': run['fresh_code_checkout'], 'independent_audit': (copied / 'result.json').relative_to(ROOT).as_posix(),
        'independent_audit_sha256': files['result.json']['sha256'], 'independent_seconds': audit['seconds']}
    item['limitations'][-1] = 'The original five-view 50-call VLM and this signal-derived 100-call run are separate. Only 100/1925 preselected signal segments were submitted; 1825 remain unannotated by this run.'
    item['limitations'] += ['All 100 outputs ended with EOS; the 96 failures are strict schema/reference/contract failures, not evidence of token truncation.',
        'All eight valid output segments are not_evaluable under native signal consistency; no physical open/closed/contact truth or semantic accuracy is established.']
    evidence = [{'path': run_path.relative_to(ROOT).as_posix(), 'description': 'Actual frozen 100 signal-derived local VLM calls, all original failures retained.'},
        {'path': summary_path.relative_to(ROOT).as_posix(), 'description': 'Separate 4/100 strict-contract and eight not-evaluable model-segment denominators.'},
        {'path': (copied / 'result.json').relative_to(ROOT).as_posix(), 'description': 'Original independent 42.813-second CPU artifact/token/frame/schema/signal recomputation; copied without rerunning.'}]
    item['evidence'] += evidence
    subtask = next(r for r in item['subtasks'] if r['name'] == 'signal candidate start/middle/end source images actually consumed by local VLM')
    subtask['status'] = 'local_alternative_verified'; subtask['evidence'] += evidence
    subtask['scope'] = 'Actual execution on the frozen 100-of-1925 local-model subset; 4 valid contracts, not semantic acceptance or full-segment annotation.'
    value['supplemental_updates'] = value.get('supplemental_updates', []) + [{'updated_at': copied_at, 'requirement': 'EMB-05',
        'scope': 'Archive completed signal-derived VLM and independent evidence; all other requirement items and original 50-call denominators unchanged.',
        'base_map_commit': base, 'base_map_sha256': hashlib.sha256(git_map_bytes).hexdigest(),
        'original_builder_identity_scope': 'created_at/builder_sha256/run_ids/environment_identity above describe the original completion map; this supplemental update does not claim a fresh checkout or model rerun.',
        'producer_evidence_commit': FIXED_B}]
    if item['denominators'] != retained_old_denominators: raise ValueError('old denominators overwritten')
    for before, after in zip(old['requirements'], value['requirements'], strict=True):
        if before['id'] != 'EMB-05' and before != after: raise ValueError('unrelated requirement changed')
    write(mapping, value)
    report = ROOT / 'reports/runs/segment-vlm-mapping-update-v1'; report.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, report / 'update_vlm_map.py')
    if any(sha(ROOT / n) != h for n, h in frozen.items()): raise ValueError('frozen source/config changed')
    write(report / 'run.json', {'scope': 'Document and mechanically validate already completed VLM evidence; no inference or independent audit rerun',
        'updated_at': copied_at, 'status': 'completed', 'exit_code': 0, 'prior_commit': base,
        'executed_command': ['.venv/Scripts/python.exe', '-B', 'artifacts/dense-reporting-work/update_vlm_map.py'],
        'updater_sha256': sha(__file__), 'map_before_worktree_sha256': hashlib.sha256(old_bytes).hexdigest(),
        'map_before_git_sha256': hashlib.sha256(git_map_bytes).hexdigest(), 'map_checkout_representation': normalization, 'map_after_sha256': sha(mapping),
        'original_50_call_denominators_unchanged': True, 'other_requirement_items_unchanged': True,
        'frozen_runtime_source_and_config_unchanged': frozen, 'observed_bridge_denominators': bridge,
        'independent_copy_receipt_sha256': sha(copied / 'copy_receipt.json'), 'full_dense_55000_started': False,
        'new_model_calls': 0, 'new_independent_audit_execution': False})
    print(json.dumps({'status': 'completed', 'strict_valid': 4, 'calls': 100, 'old_50_preserved': True, 'new_model_calls': 0}))


if __name__ == '__main__': main()
