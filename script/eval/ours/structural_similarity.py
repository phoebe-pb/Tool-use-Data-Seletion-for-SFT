"""Unchanged raw-count WL cosine for structural/gradient diagnostics only.

This diagnostic representation is independent of the binary coverage selector.
"""

from collections import defaultdict
from importlib import metadata

from scripts.selection import common
from scripts.selection.ours import build_graphs as graphs
from scripts.selection.ours import build_wl_features as wl

MAX_DEPTH = 2
NUMPY_VERSION = "1.26.4"
MAX_MATRIX_BYTES = 256 * 1024 * 1024


def require_numpy():
    try:
        import numpy as np
        installed = metadata.version("numpy")
    except (ImportError, metadata.PackageNotFoundError) as error:
        raise ValueError(f"Install the repository-pinned numpy=={NUMPY_VERSION}") from error
    graphs.require(installed == np.__version__ == NUMPY_VERSION, f"Require numpy=={NUMPY_VERSION}; installed={installed}")
    return np


def raw_vectors(records, max_depth=MAX_DEPTH):
    graphs.require(type(max_depth) is int and max_depth in (1, 2, 3), "WL max depth must be 1, 2, or 3")
    identifiers = [row["source_dialog_id"] for row in records]
    common.validate_selected_ids(identifiers, identifiers)
    return {row["source_dialog_id"]: wl.truncate_features(row["wl_features"], max_depth)
            for row in sorted(records, key=lambda row: row["source_dialog_id"])}


def cosine_matrix(vectors):
    """Sparse feature postings accumulate a Gram matrix; no dense N-by-V matrix."""
    np = require_numpy()
    identifiers = sorted(vectors)
    size = len(identifiers)
    graphs.require(size * size * 8 <= MAX_MATRIX_BYTES, "Cosine matrix exceeds the configured memory limit")
    postings = defaultdict(list)
    for index, sid in enumerate(identifiers):
        for key, count in sorted(vectors[sid].items()):
            graphs.require(type(count) is int and count > 0, "Raw WL counts must remain positive integers")
            postings[key].append((index, count))
    similarity = np.zeros((size, size), dtype=np.float64)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for key in sorted(postings):
            entries = postings[key]
            indices = np.array([index for index, _ in entries], dtype=np.intp)
            counts = np.array([count for _, count in entries], dtype=np.float64)
            similarity[np.ix_(indices, indices)] += np.multiply.outer(counts, counts)
        squared_norms = similarity.diagonal().copy()
        denominator = np.multiply.outer(squared_norms, squared_norms)
        np.sqrt(denominator, out=denominator)
        np.divide(similarity, denominator, out=similarity, where=denominator > 0)
    graphs.require(np.isfinite(similarity).all() and (similarity >= 0).all() and (similarity <= 1 + 1e-12).all(),
                   "Invalid raw-count cosine values")
    np.clip(similarity, 0.0, 1.0, out=similarity)  # Mathematical bounds; floating-point roundoff only.
    graphs.require(np.array_equal(similarity, similarity.T), "Cosine matrix must be symmetric")
    zero = squared_norms == 0
    graphs.require((similarity[zero] == 0).all() and (similarity[:, zero] == 0).all(), "Zero vectors must have zero cosine")
    return identifiers, similarity
