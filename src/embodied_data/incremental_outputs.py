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


def recover_prefix(source, output, expected_units, identity, *, owner_alive):
    """Copy only the predetermined complete prefix; never rank by output quality."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError('recovery requires separate non-nested output directories')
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
