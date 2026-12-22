"""Small, dependency-free helpers for resumable single-process runs."""
import hashlib
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     default=str).encode("utf-8")).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def artifact_identity(value):
    """Hash local artifacts; remote model IDs are identifiers, not pinned revisions."""
    if not value:
        return None
    path = Path(value)
    if path.is_file():
        return {"name": path.name, "sha256": file_digest(path)}
    if path.is_dir():
        files = [(p.relative_to(path).as_posix(), file_digest(p))
                 for p in sorted(path.rglob("*")) if p.is_file()]
        return {"directory": path.name, "files": files}
    return {"repo_id": str(value)}


def versions(*names):
    result = {}
    for name in names:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def valid_trainer_checkpoint(path, require_marker=True):
    """Check the files required for a full single-GPU PEFT Trainer resume."""
    path = Path(path)
    required = ["trainer_state.json", "optimizer.pt", "scheduler.pt",
                "rng_state.pth", "adapter_config.json"]
    if require_marker:
        required.append("checkpoint_complete.json")
    if not all((path / name).is_file() and (path / name).stat().st_size > 0
               for name in required):
        return False
    if not any((path / name).is_file() and (path / name).stat().st_size > 0
               for name in ("adapter_model.safetensors", "adapter_model.bin")):
        return False
    try:
        step = int(path.name.split("-")[-1])
        if read_json(path / "trainer_state.json")["global_step"] != step:
            return False
        return not require_marker or read_json(path / "checkpoint_complete.json")["step"] == step
    except (OSError, ValueError, KeyError, TypeError):
        return False


def latest_trainer_checkpoint(directory):
    found = [p for p in Path(directory).glob("checkpoint-*")
             if p.is_dir() and valid_trainer_checkpoint(p)]
    return max(found, key=lambda p: int(p.name.split("-")[-1]), default=None)
