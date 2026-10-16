"""Shared candidate loading and trajectory-ID to original SFT-row mapping.

Selectors choose IDs. Load the processed SFT index once with load_sft_rows(),
then call write_selection() for each selection. Bytes and source row order are
preserved; this module does not tokenize or choose trajectories.
"""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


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
            if identifier in seen:
                raise ValueError(f"line {line_number}: duplicate ID {identifier!r}")
            seen.add(identifier)
            candidates[domain].append(identifier)
    for domain, identifiers in candidates.items():
        if not identifiers:
            raise ValueError(f"no candidate trajectories for {domain}")
        identifiers.sort()
    return candidates



@dataclass(frozen=True)
class SftRow:
    position: int
    data: bytes


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sft_lines(path, sft_url=None):
    """Read local SFT bytes or stream and verify the exact LFS object."""
    with path.open("rb") as handle:
        first = handle.readline()
        pointer = first == b"version https://git-lfs.github.com/spec/v1\n"
        if pointer:
            fields = dict(line.decode().strip().split(" ", 1) for line in handle)
            expected_hash = fields["oid"].removeprefix("sha256:")
            expected_size = int(fields["size"])
        else:
            expected_hash, expected_size = digest(path), path.stat().st_size
    if pointer and not sft_url:
        raise ValueError("SFT input is an LFS pointer; hydrate it or provide a source URL")
    source = urlopen(sft_url, timeout=60) if pointer else path.open("rb")
    actual_hash, size = hashlib.sha256(), 0
    with source:
        for line in source:
            actual_hash.update(line)
            size += len(line)
            yield line
    if (actual_hash.hexdigest(), size) != (expected_hash, expected_size):
        raise ValueError("SFT SHA-256/size mismatch; no selections written")


def _candidate_rows(lines, candidates):
    """Recover every original row for the supplied candidate trajectory IDs."""
    identifiers = {sid for ids in candidates.values() for sid in ids}
    rows, seen = defaultdict(list), set()
    for position, line in enumerate(lines):
        metadata = json.loads(line)["metadata"]
        sid, turn = metadata["source_dialog_id"], metadata["turn_index"]
        if sid not in identifiers:
            continue
        if type(turn) is not int or (sid, turn) in seen:
            raise ValueError(f"Invalid/duplicate SFT turn: {sid} turn={turn}")
        seen.add((sid, turn))
        rows[sid].append(SftRow(position, line))
    missing = identifiers - rows.keys()
    if missing:
        raise ValueError(f"Candidate IDs absent from SFT source: {sorted(missing)[:5]}")
    return dict(rows)


def selection_rows(rows_by_id, selected):
    if len(set(selected)) != len(selected) or not set(selected) <= rows_by_id.keys():
        raise ValueError("Selection contains duplicate or missing trajectories")
    return sorted((row for sid in selected for row in rows_by_id[sid]), key=lambda row: row.position)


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



def load_sft_rows(source, candidates, sft_url=None):
    """Index every original SFT row for the supplied candidate pool by ID."""
    return _candidate_rows(sft_lines(Path(source), sft_url), candidates)


def write_selection(rows_by_id, selected_ids, ids_output, sft_output):
    """Validate IDs, map to all source rows, and write both selection files.

    The caller must keep output paths separate from source files. Validation
    completes before writing, including duplicate IDs and missing trajectories.
    Returns the number of SFT rows written.
    """
    selected_ids = list(selected_ids)
    rows = selection_rows(rows_by_id, selected_ids)
    ids_output, sft_output = Path(ids_output), Path(sft_output)
    if ids_output.resolve() == sft_output.resolve() or (
        ids_output.exists() and sft_output.exists() and ids_output.samefile(sft_output)
    ):
        raise ValueError("ID and SFT output paths must differ")
    if any(not isinstance(sid, str) or not sid.strip() or "\n" in sid or "\r" in sid
           for sid in selected_ids):
        raise ValueError("Selected IDs must be nonempty single-line strings")
    _atomic_write(ids_output, (f"{sid}\n".encode() for sid in selected_ids))
    _atomic_write(sft_output, (row.data for row in rows))
    return len(rows)
