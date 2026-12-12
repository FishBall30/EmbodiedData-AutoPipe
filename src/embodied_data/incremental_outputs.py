"""Atomic completion markers and exact-prefix recovery for long local runs."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil


def digest_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, value, *, replace=False):
    path = Path(path)
    if path.exists() and not replace:
        raise FileExistsError(path)
    temporary = path.with_name(path.name + '.writing')
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    with temporary.open('xb') as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def unit_files(folder):
    folder = Path(folder).resolve()
    result = {}
    for p in sorted(folder.rglob('*')):
        if p.is_symlink():
            raise ValueError('recovery cannot follow symlinks')
        if p.is_file() and p.name != 'complete.json':
            result[p.relative_to(folder).as_posix()] = digest_file(p)
    return result


def commit_unit(folder):
    folder = Path(folder)
    files = unit_files(folder)
    if not files or any(name.endswith('.writing') for name in files):
        raise ValueError('cannot commit empty/incomplete output unit')
    atomic_json(folder / 'complete.json', {'files_sha256': files})
    return files


def verify_unit(folder):
    folder = Path(folder)
    expected = json.loads((folder / 'complete.json').read_text(encoding='utf-8'))['files_sha256']
    if not expected or expected != unit_files(folder):
        raise ValueError('completed output unit changed')
    return expected


def observe_prefix(source, expected_units, identity, *, owner_alive):
    """Capture a stopped prefix for later Git anchoring, not a model rerun."""
    source = Path(source).resolve()
    identity_bytes = (source / 'execution_identity.json').read_bytes()
    owner_bytes = (source / 'owner.json').read_bytes()
    if json.loads(identity_bytes) != identity:
        raise ValueError('observed execution identity differs')
    owner = json.loads(owner_bytes)
    if type(owner.get('pid')) is not int or owner['pid'] <= 0 or owner_alive(owner['pid']):
        raise ValueError('original output owner may still be active')
    units, partial, missing = [], [], False
    discovered = {p.parent.relative_to(source).as_posix() for p in source.rglob('complete.json')}
    if discovered - set(expected_units): raise ValueError('unexpected completed unit')
    for relative in expected_units:
        unit = (source / relative).resolve()
        if not unit.is_relative_to(source) or unit == source: raise ValueError('unit escapes source')
        if not (unit / 'complete.json').is_file():
            missing = True
            if unit.exists(): partial.append({'path': relative, 'files_sha256': unit_files(unit)})
            continue
        if missing: raise ValueError('non-prefix completed units')
        units.append({'path': relative, 'files_sha256': verify_unit(unit), 'complete_marker_sha256': digest_file(unit / 'complete.json')})
    if (source / 'execution_identity.json').read_bytes() != identity_bytes or (source / 'owner.json').read_bytes() != owner_bytes:
        raise ValueError('identity changed during observation')
    return {'source_directory': str(source), 'expected_units': list(expected_units),
            'execution_identity_sha256': hashlib.sha256(identity_bytes).hexdigest(),
            'owner_file_sha256': hashlib.sha256(owner_bytes).hexdigest(), 'owner_pid_observed_dead': owner['pid'],
            'completed_units': units, 'partial_units': partial,
            'scope': 'Read-only observed stopped bytes. Git publication anchors later recovery against post-observation changes; it does not independently authenticate history before observation.'}


def trusted_recovery_observation(path, repo):
    """Read the exact committed recovery observation; no self-authored cache trust."""
    import subprocess
    path, repo = Path(path).resolve(), Path(repo).resolve()
    if not path.is_relative_to(repo / 'reports/runs'):
        raise ValueError('recovery observation must be under repository reports/runs')
    blob = subprocess.check_output(['git', 'show', 'HEAD:' + path.relative_to(repo).as_posix()], cwd=repo)
    if blob != path.read_bytes(): raise ValueError('recovery observation must match committed Git blob')
    record = json.loads(blob)
    if record.get('schema_version') != 'stopped-model-prefix-v1' or record.get('output_owner_observed_dead') is not True or record.get('recorder_owner_observed_dead') is not True:
        raise ValueError('invalid stopped-prefix observation')
    return record['prefix']


def recover_prefix(source, output, expected_units, identity, *, owner_alive, anchored_observation):
    """Copy only the predetermined complete prefix; never rank by output quality."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError('recovery requires separate non-nested output directories')
    observed = observe_prefix(source, expected_units, identity, owner_alive=owner_alive)
    if observed != anchored_observation:
        raise ValueError('stopped output changed from externally committed recovery observation')
    identity_bytes = (source / 'execution_identity.json').read_bytes()
    owner_bytes = (source / 'owner.json').read_bytes()
    if json.loads(identity_bytes) != identity:
        raise ValueError('recovery source/config/model identity differs')
    owner = json.loads(owner_bytes)
    if type(owner.get('pid')) is not int or owner['pid'] <= 0 or owner_alive(owner['pid']):
        raise ValueError('cannot recover while original owner PID may still be active')
    completed, missing_seen, partial = [], False, []
    discovered = {p.parent.relative_to(source).as_posix() for p in source.rglob('complete.json')}
    if discovered - set(expected_units):
        raise ValueError('unexpected completed unit outside frozen order')
    for relative in expected_units:
        unit = (source / relative).resolve()
        if not unit.is_relative_to(source) or unit == source:
            raise ValueError('output unit escapes recovery source')
        if not (unit / 'complete.json').is_file():
            missing_seen = True
            if unit.exists(): partial.append({'path': relative, 'files_sha256': unit_files(unit)})
            continue
        if missing_seen:
            raise ValueError('completed units are not the predetermined prefix')
        before = verify_unit(unit)
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(unit, destination)
        if verify_unit(destination) != before or verify_unit(unit) != before:
            raise ValueError('recovery unit changed while copying')
        completed.append(relative)
    if (source / 'execution_identity.json').read_bytes() != identity_bytes or (source / 'owner.json').read_bytes() != owner_bytes:
        raise ValueError('recovery identity/owner changed while copying')
    return {'source_directory': str(source), 'completed_units': completed, 'partial_units_preserved_at_source': partial,
            'policy': 'preserve completed chronological prefix exactly; retry incomplete next unit for infrastructure only, irrespective of model quality'}
