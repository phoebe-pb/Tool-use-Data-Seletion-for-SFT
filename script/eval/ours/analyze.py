"""Structural mechanism coverage and independent projected-gradient diagnostics."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from script.eval.ours import metrics as m
from scripts.selection import common

DESCRIPTION = "Cosine similarity of deterministic projected LoRA gradients, not exact full-gradient cosine."


def coverage_table(rows, field):
    lookup = {(row["domain"], row["budget_percent"], row["method"]): row[field] for row in rows}
    return [{"domain": domain, "budget_percent": budget,
             **{method: lookup[(domain, budget, method)] for method in m.METHODS}}
            for domain in m.DOMAINS for budget in (5, 10)]


def markdown_table(rows, fields):
    def value(item):
        return f"{item:.6f}" if isinstance(item, float) else str(item) if item is not None else "undefined"
    return "\n".join(["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"] +
                     ["| " + " | ".join(value(row[field]) for field in fields) + " |" for row in rows])


def report(summary):
    sections = ["# Frozen V1 structural validation", "No SFT training or downstream evaluation was run.",
                "Structural Coverage@K is a structural mechanism metric; Ours directly optimizes this space.",
                markdown_table(summary["structural_coverage"], ["domain", "budget_percent", *m.METHODS])]
    if summary["stage"] != "complete":
        sections += ["Gradient extraction/analysis is pending; no gradient result is inferred from structural coverage."]
    else:
        sections += ["## Structural–Gradient Spearman", DESCRIPTION,
                     "H=2 is the frozen main setting; H=1/H=3 are representation sensitivity only. All within-domain unordered i<j pairs; no IID pairwise p-values.",
                     markdown_table(summary["correlation"], ["domain", "H1", "H2_main", "H3"]),
                     "## Held-out gradient-space coverage",
                     "Selected trajectories are excluded from the evaluation rows; negative cosine values are retained. Gradients were never used for selection.",
                     markdown_table(summary["gradient_coverage"], ["domain", "budget_percent", *m.METHODS]),
                     markdown_table(summary["gradient_differences"], ["domain", "budget_percent", "Ours_minus_Random", "Ours_minus_NovelSelect"]),
                     "## Projection stability",
                     markdown_table(summary["projection_stability"], ["domain", "seed0_vs_seed1_spearman"]),
                     "## H=2 structural-similarity bins",
                     "Empirical deciles use inverted-CDF cut points. Equal structural values stay in the lower bin; bins can be unequal or empty.",
                     markdown_table(summary["bins"], ["domain", "bin", "pair_count", "mean_structural", "mean_gradient", "median_gradient"]),
                     "## Findings", *summary["findings"]]
    return "\n\n".join(sections) + "\n"


def load_gradients(cache, candidates):
    cache = Path(cache)
    manifest_path = cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    m.require(manifest["stage"] == "complete" and manifest["version"] == 1, "Require a complete gradient cache")
    sources = [manifest["reference"], *manifest["artifacts"]]
    m.verify_inputs(sources)
    reference = json.loads((m.ROOT / manifest["reference"]["path"]).read_text())
    m.require(reference["reference_seed"] == 0 and reference["evaluation"] is True
              and reference["optimizer"] is None and reference["scheduler"] is None
              and reference["projection"]["dimension"] == 16384 and reference["projection"]["seeds"] == [0, 1],
              "Unexpected gradient reference/projection semantics")
    m.verify_inputs(reference["sources"] + reference["model_sources"])
    verification = json.loads((cache / "state_verification.json").read_text())
    m.require(verification["parameters_unchanged"] is True and verification["before_sha256"] ==
              verification["after_sha256"] == reference["initial_lora_sha256"], "Reference parameters changed")
    rows = [json.loads(line) for line in (cache / "trajectories.jsonl").read_text().splitlines()]
    identifiers = [row["source_dialog_id"] for row in rows]
    expected = sorted(sid for ids in candidates.values() for sid in ids)
    m.require(identifiers == expected and len(rows) == manifest["count"] == verification["completed_trajectories"],
              "Gradient pool/count/order mismatch")
    reference_hash = common.digest(m.ROOT / manifest["reference"]["path"])
    for row in rows:
        m.require(row["domain"] in candidates and row["source_dialog_id"] in candidates[row["domain"]]
                  and row["initial_lora_sha256"] == reference["initial_lora_sha256"]
                  and row["reference_sha256"] == reference_hash
                  and row["projection_dimension"] == 16384 and row["projection_seeds"] == [0, 1],
                  "Gradient row reference/domain mismatch")
    arrays = [np.load(cache / f"seed{seed}.npy", allow_pickle=False, mmap_mode="r") for seed in (0, 1)]
    for seed, array in enumerate(arrays):
        m.require(array.shape == (len(rows), 16384) and array.dtype == np.float64 and np.isfinite(array).all(), "Invalid gradient array")
        norms = np.sqrt(np.einsum("ij,ij->i", array, array))
        m.require(np.allclose(norms, [row["sketch_l2_norms"][seed] for row in rows], rtol=1e-12, atol=1e-12),
                  "Gradient array/norm metadata mismatch")
    return identifiers, arrays, reference, sources + reference["sources"] + reference["model_sources"] + m.records([manifest_path])


def plot_results(directory, summary):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    names = []
    for domain in m.DOMAINS:
        bins = [row for row in summary["bins"] if row["domain"] == domain and row["pair_count"]]
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        ax.plot([row["bin"] for row in bins], [row["mean_gradient"] for row in bins], marker="o")
        ax.set(xlabel="H=2 structural similarity decile", ylabel="Mean projected-gradient cosine", title=domain)
        name = f"struct_grad_bins_{domain.lower()}.png"
        fig.savefig(directory / name, dpi=160, metadata={"Software": "Frozen V1 validation"})
        plt.close(fig)
        names.append(name)
    for budget in (5, 10):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for ax, key, title in zip(axes, ("structural_coverage", "gradient_coverage"),
                                  ("Structural coverage (mechanism)", "Held-out gradient coverage")):
            for index, method in enumerate(m.METHODS):
                values = [next(row[method] for row in summary[key] if row["domain"] == domain
                               and row["budget_percent"] == budget) for domain in m.DOMAINS]
                ax.bar(np.arange(2) + (index - 1) * .25, values, width=.25, label=method)
            ax.set(xticks=np.arange(2), xticklabels=m.DOMAINS, title=f"{title}, {budget}%")
            ax.legend()
        name = f"coverage_{budget}pct.png"
        fig.savefig(directory / name, dpi=160, metadata={"Software": "Frozen V1 validation"})
        plt.close(fig)
        names.append(name)
    return names


def analyze(output=m.OUTPUT, gradient_cache=m.GRADIENT_CACHE, structural_only=False, plots=True):
    output = Path(output).resolve()
    frozen = m.records(m.frozen_files())
    m.guard_output(output, frozen)
    feature_rows, selections, sources = m.load_inputs()
    candidates = {domain: [row["source_dialog_id"] for row in rows] for domain, rows in feature_rows.items()}
    sources += frozen + m.records(Path(__file__).parent.glob("*.py"))
    matrices, structural_rows = {}, []
    for domain in m.DOMAINS:
        identifiers, matrix = m.structural_matrix(feature_rows[domain])
        matrices[domain] = matrix
        for budget in (5, 10):
            for method in m.METHODS:
                selected = selections[method][budget][domain]
                value, numerator, denominator = m.structural_coverage(matrix, identifiers, selected)
                structural_rows.append({"domain": domain, "budget_percent": budget, "method": method,
                                        "selected_count": len(selected), "coverage": value,
                                        "numerator": numerator, "full_set_denominator": denominator})
    summary = {"stage": "structural_only" if structural_only else "complete", "main_depth": 2,
               "gradient_representation": DESCRIPTION,
               "candidate_counts": {domain: len(ids) for domain, ids in candidates.items()},
               "structural_coverage": coverage_table(structural_rows, "coverage")}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".analysis-", dir=output) as temporary:
        stage = Path(temporary)
        m.write_csv(stage / "structural_coverage.csv", structural_rows, list(structural_rows[0]))
        if not structural_only:
            gradient_ids, arrays, reference, gradient_sources = load_gradients(gradient_cache, candidates)
            m.guard_output(output, gradient_sources)
            sources += gradient_sources
            lookup = {sid: index for index, sid in enumerate(gradient_ids)}
            correlations, stability, bins, gradient_rows, cosine_stats = [], [], [], [], {}
            for domain in m.DOMAINS:
                identifiers = candidates[domain]
                indices = [lookup[sid] for sid in identifiers]
                gradients = [m.gradient_cosine(array[indices]) for array in arrays]
                pairs = [m.off_diagonal(matrix) for matrix in gradients]
                stability.append({"domain": domain, "pair_count": len(pairs[0]),
                                  "seed0_vs_seed1_spearman": m.spearman(*pairs)})
                cosine_stats[domain] = {"zero_gradient_sketches": int(np.sum(np.linalg.norm(arrays[0][indices], axis=1) == 0)),
                                        "minimum_pair_cosine": float(pairs[0].min()), "maximum_pair_cosine": float(pairs[0].max()),
                                        "negative_pairs": int(np.sum(pairs[0] < 0))}
                for depth in (1, 2, 3):
                    matrix = matrices[domain] if depth == 2 else m.structural_matrix(feature_rows[domain], depth)[1]
                    structural = m.off_diagonal(matrix)
                    correlations.append({"domain": domain, "depth": depth, "setting": "main" if depth == 2 else "sensitivity",
                                         "pair_count": len(structural), "spearman": m.spearman(structural, pairs[0])})
                    if depth == 2:
                        bins += [{"domain": domain, **row} for row in m.decile_bins(structural, pairs[0])]
                for budget in (5, 10):
                    for method in m.METHODS:
                        selected = selections[method][budget][domain]
                        gradient_rows.append({"domain": domain, "budget_percent": budget, "method": method,
                                              "selected_count": len(selected), "heldout_count": len(identifiers) - len(selected),
                                              "coverage": m.gradient_coverage(gradients[0], identifiers, selected)})
            summary.update({"correlation": [{"domain": domain, **{f"H{depth}" + ("_main" if depth == 2 else ""):
                                next(row["spearman"] for row in correlations if row["domain"] == domain and row["depth"] == depth)
                                for depth in (1, 2, 3)}} for domain in m.DOMAINS],
                            "projection_stability": stability, "bins": bins, "gradient_cosine_statistics": cosine_stats,
                            "gradient_coverage": coverage_table(gradient_rows, "coverage"),
                            "reference_lora_sha256": reference["initial_lora_sha256"]})
            summary["gradient_differences"] = [{"domain": row["domain"], "budget_percent": row["budget_percent"],
                "Ours_minus_Random": row["Ours"] - row["Random"],
                "Ours_minus_NovelSelect": row["Ours"] - row["NovelSelect"]} for row in summary["gradient_coverage"]]
            summary["findings"] = []
            for row in summary["correlation"]:
                rho = row["H2_main"]
                association = "positive" if rho is not None and rho > 0 else "negative" if rho is not None and rho < 0 else "undefined or zero"
                summary["findings"].append(f"{row['domain']}: structural–gradient association at H=2 is {association} (Spearman={rho}).")
            for key, label in (("structural_coverage", "structural mechanism"), ("gradient_coverage", "held-out gradient")):
                for row in summary[key]:
                    better = row["Ours"] > row["Random"] and row["Ours"] > row["NovelSelect"]
                    summary["findings"].append(f"{row['domain']} {row['budget_percent']}% {label}: Ours " +
                        ("exceeds both baselines." if better else "does not exceed both baselines; this comparison does not support superiority."))
            summary["findings"].append("Projection stability is diagnostic only. H and selections remain frozen. No naive pairwise p-values, optional subsampling intervals, or additional Random seeds were used.")
            for name, rows in (("struct_grad_correlation.csv", correlations), ("struct_grad_bins.csv", bins),
                               ("gradient_coverage.csv", gradient_rows)):
                m.write_csv(stage / name, rows, list(rows[0]))
            m.write_json(stage / "gradient_projection_stability.json", stability)
            if plots:
                plot_results(stage, summary)
        m.write_json(stage / "summary.json", summary)
        common._atomic_write(stage / "summary.md", [report(summary).encode()])
        files = sorted(path.name for path in stage.iterdir())
        unique_sources = {row["path"]: row for row in sources}
        sources = [unique_sources[key] for key in sorted(unique_sources)]
        m.verify_inputs(sources)
        manifest = {"version": 1, "stage": summary["stage"], "sources": sources,
                    "configuration": {"main_depth": 2, "sensitivity_depths": [1, 3], "pairs": "within-domain unordered i<j",
                        "gradient_similarity": DESCRIPTION, "negative_gradient_cosines": "retained",
                        "heldout_gradient_coverage": "mean over D\\S of max over S", "gradient_selection_access": False,
                        "binning": "inverted-CDF deciles; equal values in lower bin; empty bins retained",
                        "blas_threads": 1, "numpy_version": np.__version__},
                    "frozen_inputs_unchanged": True,
                    "artifacts": [{"path": name, "sha256": common.digest(stage / name)} for name in files]}
        m.write_json(stage / "manifest.json", manifest)
        common_paths = [*files, "manifest.json"]
        for name in common_paths:
            (stage / name).replace(output / name)
        m.verify_inputs(frozen)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=m.OUTPUT)
    parser.add_argument("--gradient-cache", type=Path, default=m.GRADIENT_CACHE)
    parser.add_argument("--structural-only", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    result = analyze(args.output_dir, args.gradient_cache, args.structural_only, not args.no_plots)
    print(report(result))


if __name__ == "__main__":
    main()
