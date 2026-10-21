"""Canonical trajectory loading, selected-ID validation, and atomic ID output."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_candidates(path, domains):
    candidates = {domain: [] for domain in domains}
    seen = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            metadata = json.loads(line)["metadata"]
            domain = metadata["domain"]
            if domain not in candidates:
                continue
            identifier = metadata["source_dialog_id"]
            if (
                not isinstance(identifier, str)
                or not identifier.strip()
                or "\n" in identifier
                or "\r" in identifier
            ):
                raise ValueError(f"line {line_number}: invalid source_dialog_id")
            if not identifier.startswith(f"{domain.lower()}_dialog_"):
                raise ValueError(f"line {line_number}: trajectory ID/domain mismatch")
            if identifier in seen:
                raise ValueError(f"line {line_number}: duplicate ID {identifier!r}")
            seen.add(identifier)
            candidates[domain].append(identifier)
    for domain, identifiers in candidates.items():
        if not identifiers:
            raise ValueError(f"no candidate trajectories for {domain}")
        identifiers.sort()
    return candidates


def _atomic_write(path, chunks):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            for chunk in chunks:
                handle.write(chunk)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()



def validate_selected_ids(selected, candidates):
    selected = list(selected)
    if any(not isinstance(sid, str) or not sid.strip() or "\n" in sid or "\r" in sid for sid in selected):
        raise ValueError("Selected IDs must be nonempty single-line strings")
    available = {sid for ids in candidates.values() for sid in ids} if isinstance(candidates, dict) else set(candidates)
    if len(selected) != len(set(selected)) or not set(selected) <= available:
        raise ValueError("Selection contains duplicate or missing trajectory IDs")
    return selected


def write_selected_ids(selected, candidates, output):
    selected = validate_selected_ids(selected, candidates)
    _atomic_write(Path(output), (f"{sid}\n".encode() for sid in selected))
