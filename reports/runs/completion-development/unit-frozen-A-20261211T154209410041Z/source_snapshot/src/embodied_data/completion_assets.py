"""Offline verification of pinned completion assets; no implicit network calls."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/manifests/completion_assets.json"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024*1024): digest.update(block)
    return digest.hexdigest()


def resource_info(name):
    value = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if name not in value["resources"]: raise ValueError("unknown fixed asset")
    return value["resources"][name]


def verify_resource(name, directory=None):
    resource = resource_info(name)
    directory = Path(directory) if directory is not None else ROOT / resource["directory"]
    directory = directory.resolve()
    result = []
    for item in resource["files"]:
        path = (directory / item["path"]).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or path.stat().st_size != item["size_bytes"]:
            raise ValueError("asset missing, outside directory or wrong size")
        content, blob = hashlib.sha256(), hashlib.sha1(f"blob {item['size_bytes']}\0".encode())
        with path.open("rb") as stream:
            while block := stream.read(1024*1024): content.update(block); blob.update(block)
        if item.get("sha256",content.hexdigest()) != content.hexdigest() or item.get("git_blob_sha1",blob.hexdigest()) != blob.hexdigest():
            raise ValueError("fixed asset digest mismatch")
        result.append({"path": item["path"], "size_bytes": item["size_bytes"], "sha256": content.hexdigest()})
    return {"repo_id":resource["repo_id"], "revision":resource["revision"], "license":resource["license"], "files":result}
