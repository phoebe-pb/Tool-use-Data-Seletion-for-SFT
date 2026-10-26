"""Verify completed gradient provenance across the selector-only metrics update."""

import ast
import hashlib
import subprocess

from script.eval.ours import metrics as m
from scripts.selection import common

METRICS_PATH = "script/eval/ours/metrics.py"
REFERENCE_COMMIT = "e02397631e8bdb6261f33dae651be8606e2b621d"
REFERENCE_SHA256 = "47037228f31a127c278a5edc7385d1be3f5b9432eedf98f424876be0ce0ea211"
# Extraction uses these constants and helpers. Selection discovery and the
# frozen-file guard's selector paths changed; gradient computation did not.
EXTRACTION_SYMBOLS = (
    "ROOT", "DOMAINS", "DATA", "CONFIG", "GRADIENT_CACHE", "require",
    "json_bytes", "write_json", "records", "guard_output", "verify_inputs", "sha256_bytes",
)


def symbols(source):
    result = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            result[node.name] = ast.dump(node, include_attributes=False)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    result[target.id] = ast.dump(node.value, include_attributes=False)
    return result


def verify_sources(sources):
    """Keep immutable reference/artifact hashes; accept only audited helper moves.

    The old metrics source is verified against its original Git blob, then all
    extraction-facing helpers/constants are compared with the current source.
    Every other extraction/data/model source must still match the working file.
    Returned records describe current files for the analysis publication guard;
    the unchanged reference.json retains the extraction-time source hashes.
    """
    current_records = []
    for record in sources:
        path = m.ROOT / record["path"]
        if record["path"] != METRICS_PATH or (path.is_file() and common.digest(path) == record["sha256"]):
            m.verify_inputs([record])
            current_records.append(record)
            continue
        m.require(record["sha256"] == REFERENCE_SHA256, "Unrecognized gradient metrics provenance")
        original = subprocess.run(
            ["git", "show", f"{REFERENCE_COMMIT}:{METRICS_PATH}"], cwd=m.ROOT,
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        ).stdout
        m.require(hashlib.sha256(original).hexdigest() == REFERENCE_SHA256,
                  "Original gradient metrics Git blob does not match reference")
        before, after = symbols(original), symbols(path.read_bytes())
        m.require(all(name in before and before[name] == after.get(name) for name in EXTRACTION_SYMBOLS),
                  "Gradient extraction helper semantics changed")
        current_records.extend(m.records([path]))
    return current_records
