"""Build delivery tables only after completed real runs and independent audit.

No model inference, label repair, human review, or experiment status is invented.
The selected public panel is the predeclared development episode 1/sample 0.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
GITHUB = 'https://github.com/FishBall30/EmbodiedData-AutoPipe/blob/main/'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def write(path, value):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def evidence(path, description):
    return {'path': path, 'description': description}


def metric_text(value, suffix=''):
    return 'null（不可评）' if value is None else f'{value:.4f}{suffix}'


def requirement(identifier, status, paths, limitations, denominators, subtasks=None):
    result = {'id': identifier, 'status': status, 'evidence': paths,
              'limitations': limitations, 'denominators': denominators}
    if subtasks:
        result['subtasks'] = subtasks
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cpu-run', 'vlm-run', 'analysis-run', 'signal-run', 'audit'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    runs = {name: read(getattr(args, name + '_run')) for name in ('cpu', 'vlm', 'analysis', 'signal')}
    for name, run in runs.items():
        if run.get('status') != 'completed' or run.get('exit_code') != 0 or run.get('working_tree_clean') is not True or run.get('source_unchanged_during_run') is not True:
            raise ValueError(name + ' is not a completed clean-source formal run')
    audit = read(args.audit)
    if audit.get('status') != 'completed' or audit.get('exit_code') != 0 or not audit.get('checks') or not all(c['passed'] for c in audit['checks']):
        raise ValueError('independent audit has not passed')
    for name, run in runs.items():
        identity = next(c['details'] for c in audit['checks'] if c['name'] == name + '_run_identity')
        if identity['run_id'] != run['run_id'] or identity['code_commit'] != run['code_commit'] or identity['run_sha256'] != sha(getattr(args, name + '_run')):
            raise ValueError('audit is not bound to these exact final run records')
    paths = {name: relative(getattr(args, name + '_run')) for name in runs}
    folders = {name: ROOT / run['outputs'][name]['path'] for name, run in (('samples', runs['cpu']), ('tracking', runs['cpu']), ('geometry', runs['cpu']), ('vlm', runs['vlm']), ('analysis', runs['analysis']))}
    summaries = {name: read(path / 'summary.json') for name, path in folders.items() if name != 'samples'}
    analysis, geometry, vlm = (summaries[name] for name in ('analysis', 'geometry', 'vlm'))
    signal = read(ROOT / runs['signal']['outputs']['signal']['path'] / 'summary.json')
    if analysis['episodes'] != 50 or analysis['sampled_frames'] != 250 or vlm['episodes'] != 50 or geometry['heldout_frames'] != 12:
        raise ValueError('frozen full-run denominator differs')
    samples = read(folders['samples'] / 'samples.json')['samples']
    selected = next(s for s in samples if s['episode_id'] == 1 and s['sample_index'] == 0) if any('sample_index' in s for s in samples) else next(s for s in samples if s['episode_id'] == 1 and s['frame_id'] == 0)
    if selected['split'] != 'development':
        raise ValueError('predeclared display sample is not development')
    source_panel = folders['analysis'] / 'panels/episode-001-sample-0.png'
    target_panel = ROOT / 'reports/figures/completion-coffee-development-episode1-sample0.png'
    target_panel.parent.mkdir(parents=True, exist_ok=True)
    if target_panel.exists():
        raise FileExistsError(target_panel)
    shutil.copyfile(source_panel, target_panel)
    if sha(target_panel) != sha(source_panel):
        raise ValueError('public panel copy differs')
    attribution = {
        'public_panel': relative(target_panel), 'sha256': sha(target_panel),
        'selection': 'Predeclared development episode 1, original frame 0; not selected for model quality.',
        'source_dataset': 'lerobot/aloha_static_coffee',
        'source_revision': 'b144896feb1f37398a862927b22cd3abdf005a6b',
        'source_url': 'https://huggingface.co/datasets/lerobot/aloha_static_coffee/tree/b144896feb1f37398a862927b22cd3abdf005a6b',
        'source_license': 'MIT; see fixed original dataset card in the source manifest and local verified cache.',
        'source_rgb_sha256': selected['rgb_sha256'],
        'derivative': 'One attributed research review panel containing real RGB and actual model candidates. No independent human annotation.',
        'models': 'GroundingDINO tiny, SAM2.1 tiny, Depth Anything V2 Small, DINOv2 Small, Qwen2.5-VL-3B; exact identities in the formal runs.',
        'Qwen_license_scope': 'Qwen Research License, noncommercial research/evaluation; not Apache.',
        'human_review': 'pending', 'metric_depth_or_6D_on_coffee': None,
        'formal_analysis_run': paths['analysis'],
    }
    write('reports/figures/completion-coffee-development-episode1-sample0.attribution.json', attribution)
    common_limit = 'Fresh GitHub code checkout; explicit existing hash-locked environments and verified caches reused. No fresh-environment or fresh-download claim.'
    cpu_e = evidence(paths['cpu'], 'A5 clean-source geometry recovery inherits hash-verified A1 prepare/perception/tracking outputs; original failed A1 receipt and all stage streams remain unchanged.')
    vlm_e = evidence(paths['vlm'], 'A3 clean-source local CUDA BF16 VLM; one attempt per episode, failed output retained.')
    analysis_e = evidence(paths['analysis'], 'Clean-source analysis binds identical CPU/VLM RGB bytes and preserved artifacts.')
    audit_e = evidence(relative(args.audit), 'Independent Git/blob/asset/pixel/metric/label arithmetic; no repeated model inference.')
    requirements = [
        requirement('EMB-01', 'verified', [evidence('src/embodied_data/coffee_source.py', 'Actual v3 source adapter with episode/table/PTS alignment.'), cpu_e, audit_e],
                    ['Publicly collected real ALOHA data, not personally recorded robot trials.', '50 episodes are one task/source; only 250/55,000 frames receive visual model analysis.'],
                    {'episodes': 50, 'decoded_frames': 55000, 'visual_keyframes': 250, 'frames_per_episode': 5, 'groups': analysis['split_counts']}),
        requirement('EMB-02', 'human_pending', [evidence('scripts/run_coffee_vision.py', 'Actual automatic GroundingDINO prompts and SAM forward/reverse segmented tracking.'), cpu_e, audit_e],
                    ['At most one candidate per class; one gripper candidate does not cover both arms or prove persistent instance identity.', 'Anchor and propagation-only comparisons are separate; consistency is not independent mask accuracy.', 'Coffee pixel GT and human acceptance remain pending.', 'Final masks support independent bidirectional IoU; pre-reprompt masks were not separately archived, so redetection audit verifies saved-IoU threshold flags only.'],
                    {k: analysis['totals'][k] for k in ('masks', 'bidirectional_comparable', 'bidirectional_low', 'propagation_only_comparable', 'propagation_only_low', 'redetection_low_iou', 'redetection_missing')},
                    [{'name': 'actual automatic model inference', 'status': 'verified'}, {'name': 'independent coffee mask/human acceptance', 'status': 'human_pending'}]),
        requirement('EMB-03', 'local_alternative_verified', [evidence('scripts/run_geometry_completion.py', 'Separate BOP RGBD calibration and independent heldout metric targets.'), cpu_e, audit_e],
                    ['Coffee remains relative-depth only; no K or metric anchor.', 'BOP calibration is scene-specific affine inverse depth fitted only on two calibration frames per scene; it is not universal metric recovery.', 'Separate BOP geometry cannot be reported as coffee metric accuracy.'],
                    {'coffee_relative_maps': 250, 'BOP_calibration_frames': 6, 'BOP_heldout_frames': 12, 'BOP_depth': geometry['depth']},
                    [{'name': 'coffee relative depth', 'status': 'verified'}, {'name': 'independent BOP metric evaluation', 'status': 'verified'}, {'name': 'coffee calibrated metric depth/cloud', 'status': 'blocked_input'}]),
        requirement('EMB-04', 'local_alternative_verified', [evidence('src/embodied_data/pose.py', 'Strict PCA/OBB, Kabsch, local ICP and rotation/translation metrics.'), evidence('tests/test_pose.py', 'Independent transforms and degeneracy cases.'), cpu_e, audit_e],
                    ['BOP uses sensor depth and oracle visible masks; this is conditional geometry.', 'PCA axes have sign/symmetry ambiguity; ICP is local, identity-rotation/centroid initialized, not FoundationPose.', 'The first heldout pair per scene uses the preceding calibration frame; coffee 6D remains unavailable.', 'The original 1e-3 pose-annotation gate remains unchanged. Every adjacent pair is retained; either invalid endpoint excludes scoring without bridging to another frame.'],
                    geometry['relative_pose'], [{'name': 'conditional BOP relative SE(3)', 'status': 'verified'}, {'name': 'coffee metric 6D pose', 'status': 'blocked_input'}]),
        requirement('EMB-05', 'local_alternative_verified', [evidence('src/embodied_data/vlm_backend.py', 'Real locally loaded Qwen2.5-VL, raw token/text evidence and strict schema.'), vlm_e, analysis_e, evidence(paths['signal'], 'Independent full-state gripper-change/joint-speed boundary candidate run.'), evidence('docs/signal_segmentation_walkthrough.md', 'Native units, development-only fitting and boundary hand calculation.'), audit_e],
                    ['Local inference replaces the original external API; no API service claim.', 'Valid JSON is format compliance, not semantic accuracy.', 'Five sparse samples cannot establish unobserved transition times; task/relations/materials remain model candidates.', 'No code-fence stripping, model-output repair or test-prompt tuning.'],
                    {'attempts': 50, 'valid_schema': vlm['valid_json'], 'invalid_or_length': vlm['invalid_json_or_length'], 'semantic_ground_truth_accuracy': None, 'native_signal_segmentation': signal['by_split']},
                    [{'name': 'local QwenVL hierarchical candidate generation', 'status': 'local_alternative_verified'}, {'name': 'gripper change and velocity-extrema automatic boundary candidates', 'status': 'verified'}, {'name': 'independent semantic atomic-action boundary accuracy', 'status': 'blocked_input'}]),
        requirement('EMB-06', 'local_alternative_verified', [evidence('scripts/analyze_coffee.py', 'Actual 250 local RGB/mask/relative-depth/semantic panels and gallery.'), evidence('scripts/run_geometry_completion.py', 'Separate BOP calibrated-depth and oracle-mask PCA axes/box panels.'), evidence(relative(target_panel), 'Predesignated attributed real development result panel.'), analysis_e],
                    ['Coffee 3D layer explicitly unavailable; BOP geometry is displayed separately.', 'Panels visualize candidates; viewing by AI is not independent human annotation.'],
                    {'coffee_panels': 250, 'BOP_panels': 18, 'public_attributed_coffee_panel': 1}),
        requirement('EMB-07', 'blocked_input', [evidence('src/embodied_data/trajectory_quality.py', 'Actual-dt native-state derivatives, retained idle/recovery cues and conditional plane logic.'), evidence('src/embodied_data/semantic_quality.py', 'Signal contradiction and review priority definitions.'), analysis_e, audit_e],
                    ['Source state units and FK are unknown: these derivatives are not XYZ m/s or physical acceleration.', 'Coffee lacks metric calibration and independent contact/floating-grasp truth; those real physical judgments are not completed.', 'Warnings do not delete data, long duration is not a failure label, and unknown is not normal.'],
                    {'episodes_with_native_state_analysis': 50, 'human_review_completed': 0, 'source_physical_fault_accuracy': None, 'original_data_deleted': analysis['original_data_deleted']},
                    [{'name': 'native-unit derivatives/idle/cross-modal/value implementation and run', 'status': 'verified'}, {'name': 'calibrated real contact/floating-grasp evaluation', 'status': 'blocked_input'}]),
        requirement('EMB-08', 'verified', [evidence('src/embodied_data/trajectory_quality.py', 'DINO kNN density, strict development reference and trajectory direction entropy.'), analysis_e, audit_e],
                    ['Density and entropy are review signals, not quality or task-success labels.', 'Development queries exclude their entire original group; heldout queries use only development reference features.', 'Direction entropy uses the first two native state channels, not Cartesian trajectory.', 'When strict VLM output is unavailable, the recovery contribution is zero and recovery_candidate_available is false; this is missing evidence, not proof of no recovery, and the heuristic is not calibrated across availability patterns.'],
                    {'actual_DINO_vectors': 250, 'feature_dimension': 384, 'reference_groups': 30, 'reference_frames': 150, 'low_density_frames': analysis['totals']['low_density_frames']}),
        requirement('EMB-09', 'verified', [evidence('src/embodied_data/completion_benchmark.py', 'Independent actual edit operations and frozen detection rules.'), analysis_e, audit_e],
                    ['Truth means controlled edit presence, not physical fault truth.', 'A rule alert on an unedited control is edit-detection FP, not proof that the source has no natural fault.', 'Native-state jumps have unknown physical units; missing masks exclude that edit instead of inventing baseline masks.'],
                    {'edited_test_groups': len(analysis['selected_injection_episode_ids']), 'test_groups': 10, 'fraction': .2, 'benchmark': analysis['edit_benchmark'], 'excluded_injections': analysis['excluded_injections']}),
        requirement('EMB-10', 'verified', [evidence('src/embodied_data/semantic_quality.py', 'Five-axis coverage, explicit unknowns, rare cells and collection suggestions.'), analysis_e, audit_e],
                    ['Phase/material/occlusion are model candidates or unknown; pixel intensity is a brightness proxy.', 'One source/task cannot support claims of broad environmental diversity or verified material truth.'],
                    {'rows': 250, 'axes': 5, 'observed_cells': analysis['diversity']['observed_cells'], 'unknown_counts': analysis['diversity']['unknown_counts']}),
        requirement('EMB-11', 'verified', [evidence('src/embodied_data/interview_algorithms.py', 'Five base problems, IoU/NMS, median filter, BFS and NumPy Conv2D.'), evidence('tests/test_interview_algorithms.py', 'Independent hand/paired/exhaustive oracles.'), evidence('tests/test_pose.py', 'Known rigid transform and degeneracy oracles.'), evidence('docs/day8_day9_algorithms.md', 'Principles, complexity, failure cases and practice protocol.'), cpu_e],
                    ['Implemented/reference-tested code does not certify personal interview proficiency.', 'Matrix rotation returns a copy; median filter is centered/noncausal; BFS assumes unweighted edges.'],
                    {'base_problems': 5, 'personal_live_coding_verified': False}),
    ]
    result = {'created_at': datetime.now(timezone.utc).isoformat(), 'builder_sha256': sha(__file__),
              'scope': 'Actual source-specific implementation/experiments with explicit remaining input and human gaps.',
              'run_ids': {name: run['run_id'] for name, run in runs.items()},
              'code_commits': {name: run['code_commit'] for name, run in runs.items()},
              'environment_identity': common_limit, 'independent_audit': audit_e,
              'requirements': requirements}
    write('reports/completion_requirement_evidence.json', result)
    metrics = analysis['edit_benchmark']['by_type']
    chart_labels = [key for key, value in metrics.items() if value['precision'] is not None]
    panel = {
        'title': 'EmbodiedData-AutoPipe：真实多模态候选与独立证据',
        'pipeline': ['50 集合法真机来源', 'GroundingDINO→SAM2', '相对深度／独立 BOP 几何', '本机 QwenVL 候选', '异常编辑＋密度覆盖', '固定提交与独立审计'],
        'metrics': [
            {'name': '真机来源', 'value': '50 集 / 55,000 帧', 'scope': '完整解码；视觉仅 250 个固定关键帧'},
            {'name': '严格 JSON', 'value': f"{vlm['valid_json']}/50", 'scope': 'QwenVL 格式通过率，不是语义准确率'},
            {'name': 'BOP 姿态配对', 'value': f"可评 {geometry['relative_pose']['evaluated_pairs']}/{geometry['relative_pose']['pairs']}；收敛 {geometry['relative_pose']['converged']}/{geometry['relative_pose']['evaluated_pairs']}", 'scope': '固定相邻双端；7对GT不可用；sensor/oracle-mask条件ICP，非成功定位率'},
            {'name': 'BOP 深度 MAE', 'value': metric_text(geometry['depth']['mae_m'], ' m'), 'scope': '独立 12 帧留出；6 帧用于校准；不是 coffee 米制度量'},
            {'name': 'BOP 条件 mask IoU', 'value': metric_text(geometry['sam_conditional_segmentation']['micro_iou']), 'scope': '真实 GT 框提示，12 帧；不是自动检测准确率'},
            {'name': '独立审计', 'value': f"{len(audit['checks'])}/{len(audit['checks'])}", 'scope': 'Git、来源、真实产物与指标重算；不重复模型'},
        ],
        'charts': [
            {'kind': 'image', 'title': '固定 development episode 1：真实候选复核面板', 'image_path': relative(target_panel), 'sha256': sha(target_panel), 'source': attribution['source_url']},
            {'kind': 'bar', 'title': '受控编辑 Precision（12 cases；真实故障GT未知）', 'labels': chart_labels, 'values': [metrics[key]['precision'] for key in chart_labels], 'x_label': '实际编辑类型', 'y_label': 'Precision', 'source': GITHUB + paths['analysis']},
        ],
        'plot_note': '图为预先指定的 development episode 1/frame 0，MIT 来源衍生面板；没有选择最佳测试图。Coffee 无 K/米制尺度，3D 层明确不可用。Qwen 输出、mask 和材质均为候选，人工审核 pending。BOP 的独立几何统计来自另一来源，不能拼成 coffee 全链路 6D 成绩。',
        'limitations': ['每集五帧约 5.5 秒间隔，非 50 FPS 全帧追踪。', 'Coffee 独立 mask/接触/任务成功真值与人工审核仍缺失。', 'BOP 使用 GT 框/可见 mask 的条件实验；12固定姿态对仅5可评，且5对均未达到ICP收敛条件；不是成功定位率。', common_limit],
        'evidence': [{'title': 'CPU 正式运行', 'url': GITHUB + paths['cpu']}, {'title': 'VLM 正式运行', 'url': GITHUB + paths['vlm']}, {'title': '独立审计', 'url': GITHUB + relative(args.audit)}, {'title': '逐项验收', 'url': GITHUB + 'reports/completion_requirement_evidence.json'}, {'title': '预指定 development 复核图（human pending）', 'url': GITHUB + relative(target_panel)}],
    }
    write('reports/completion_pdf_panel.json', panel)
    print(json.dumps({'status': 'completed', 'requirements': len(requirements), 'public_panels': 1, 'result_paths': ['reports/completion_requirement_evidence.json', 'reports/completion_pdf_panel.json']}, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
