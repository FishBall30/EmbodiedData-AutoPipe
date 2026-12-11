"""Original binary-mask perturbations; truth is fixed before running the QC rules."""
from copy import deepcopy

from .mask_quality import audit_tracks, encode_mask

CASES = {
    'stationary': [], 'gentle_motion': [], 'valid_recovery': [],
    'empty_middle': ['empty_mask'],
    'single_pixel': ['small_mask', 'area_change'],
    'large_area_burst': ['area_change'],
    'displaced_mask': ['low_adjacent_iou', 'high_centroid_speed'],
    'subthreshold_area_burst': ['area_change'],
    'identity_overlap': ['low_adjacent_iou', 'high_centroid_speed', 'object_overlap'],
    'unknown_time': None,
}
CODES = ('empty_mask', 'small_mask', 'area_change', 'low_adjacent_iou', 'high_centroid_speed', 'object_overlap')


def rectangle(x, y, width, height):
    return [[x <= col < x + width and y <= row < y + height for col in range(32)] for row in range(24)]


def make_cases(parents):
    output = []
    for parent in parents:
        if parent['source_type'] != 'synthetic':
            raise ValueError('mask benchmark accepts original synthetic parents only')
        for name, expected in CASES.items():
            frames = []
            for index in range(3):
                shift = index if name == 'gentle_motion' else (1 if index == 1 and name == 'valid_recovery' else 0)
                first = rectangle(4 + shift, 5, 4, 4)
                second = rectangle(22, 5, 4, 4)
                if index == 1:
                    if name == 'empty_middle': first = rectangle(0, 0, 0, 0)
                    if name == 'single_pixel': first = rectangle(6, 7, 1, 1)
                    if name == 'large_area_burst': first = rectangle(0, 1, 12, 12)
                    if name == 'displaced_mask': first = rectangle(14, 5, 4, 4)
                    if name == 'subthreshold_area_burst': first = rectangle(2, 3, 8, 8)
                    if name == 'identity_overlap': first = deepcopy(second)
                frames.append({'frame_index': index, 'timestamp': None if name == 'unknown_time' and index == 1 else index / 10,
                    'width': 32, 'height': 24,
                    'objects': [{'object_id': 1, 'mask': encode_mask(first)}, {'object_id': 2, 'mask': encode_mask(second)}]})
            output.append({'case_id': parent['episode_id'] + '/' + name, 'parent_id': parent['episode_id'],
                           'group_id': parent['group_id'], 'split': parent['split'], 'kind': name,
                           'expected_flags': deepcopy(expected), 'frames': frames,
                           'truth_source': 'fixed_original_binary_mask_edits_not_detector_output'})
    return output


def score_cases(cases, predictions):
    if len(cases) != len(predictions):
        raise ValueError('case/prediction counts differ')
    ids = [case.get('case_id') for case in cases]
    prediction_ids = [prediction.get('case_id') for prediction in predictions]
    if (any(type(value) is not str or not value for value in ids + prediction_ids)
            or len(set(ids)) != len(ids) or len(set(prediction_ids)) != len(prediction_ids)
            or set(ids) != set(prediction_ids)):
        raise ValueError('case/prediction identities must be unique and aligned')
    by_id = {prediction['case_id']: prediction for prediction in predictions}
    for case in cases:
        if case['split'] not in ('development', 'validation', 'test'):
            raise ValueError('unknown benchmark split')
        expected = case['expected_flags']
        if expected is not None and (type(expected) is not list or any(flag not in CODES for flag in expected)
                                     or len(set(expected)) != len(expected)):
            raise ValueError('invalid expected flags')
    result = {}
    for split in ('development', 'validation', 'test'):
        selected = [(case, by_id[case['case_id']]) for case in cases if case['split'] == split]
        counts = {code: dict(tp=0, fp=0, fn=0, tn=0) for code in ('any_flag', *CODES)}
        excluded = 0
        for case, prediction in selected:
            actual = {flag for row in prediction['records'] for flag in row['flags']}
            if actual - set(CODES):
                raise ValueError('unregistered mask alert code')
            if case['expected_flags'] is None:
                excluded += 1
                continue
            expected = set(case['expected_flags'])
            for code, entry in counts.items():
                truth = bool(expected) if code == 'any_flag' else code in expected
                positive = bool(actual) if code == 'any_flag' else code in actual
                entry['tp' if truth and positive else 'fn' if truth else 'fp' if positive else 'tn'] += 1
        for entry in counts.values():
            entry['precision'] = entry['tp'] / (entry['tp'] + entry['fp']) if entry['tp'] + entry['fp'] else None
            entry['recall'] = entry['tp'] / (entry['tp'] + entry['fn']) if entry['tp'] + entry['fn'] else None
        result[split] = {'cases': len(selected), 'excluded_unknown_truth': excluded,
                         'unit': 'case and alert type; repeated frames counted once', 'metrics': counts}
    return result


def run_mask_benchmark(parents, config):
    cases = make_cases(parents)
    predictions = [{'case_id': case['case_id'], **audit_tracks(case['frames'], config)} for case in cases]
    return cases, predictions, score_cases(cases, predictions)
