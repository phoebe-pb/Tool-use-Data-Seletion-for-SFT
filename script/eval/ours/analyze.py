"""Exp1 structural/gradient correlation with appendix robustness checks."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from script.eval.ours import metrics as m
from script.eval.ours import gradient_provenance
from scripts.selection import common

DESCRIPTION = "Cosine similarity of deterministic projected LoRA gradients, not exact full-gradient cosine."
REMOVED_ARTIFACTS = ("structural_coverage.csv", "gradient_coverage.csv", "coverage_5pct.png", "coverage_10pct.png")


def markdown_table(rows, fields):
    def value(item):
        return f"{item:.6f}" if isinstance(item, float) else str(item) if item is not None else "undefined"
    return "\n".join(["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"] +
                     ["| " + " | ".join(value(row[field]) for field in fields) + " |" for row in rows])


def report(summary):
    sections = ["# Exp1: Structural–Gradient correlation",
                "No SFT training or downstream evaluation was run. All trajectories use the same untrained LoRA reference state.",
                DESCRIPTION,
                "## Main Exp1: H=2 Spearman",
                "Frozen cumulative WL depths 0–2, raw-count cosine. All within-domain unordered i<j pairs; no IID pairwise p-values. Selected IDs are not used.",
                markdown_table(summary["correlation"], ["domain", "pair_count", "H2_main"]),
                "## Exp1 figure: H=2 similarity bins",
                "Empirical deciles use inverted-CDF cut points. Equal structural values stay in the lower bin; bins can be unequal or empty."]
    for domain in m.DOMAINS:
        name = f"struct_grad_bins_{domain.lower()}.png"
        if name in summary.get("figures", []):
            sections.append(f"![{domain}: H=2 structural similarity versus mean gradient cosine]({name})")
    sections += [markdown_table(summary["bins"], ["domain", "bin", "pair_count", "mean_structural", "mean_gradient", "median_gradient"]),
                 "## Appendix A: WL depth robustness",
                 "H=1 and H=3 are appendix sensitivity checks; H=2 remains the main setting.",
                 markdown_table(summary["appendix"]["depth_robustness"], ["domain", "H1", "H3"]),
                 "## Appendix B: Projection implementation check",
                 "Pairwise gradient-similarity Spearman between CountSketch projection seeds 0 and 1. This checks implementation stability and does not choose a selector or WL depth.",
                 markdown_table(summary["appendix"]["projection_stability"], ["domain", "seed0_vs_seed1_spearman"]),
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
    verified_sources = gradient_provenance.verify_sources(reference["sources"] + reference["model_sources"])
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
    return identifiers, arrays, reference, sources + verified_sources + m.records([manifest_path])


def plot_results(directory, summary):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["svg.hashsalt"] = "pb-exp1-h2-bins-v1"
    import matplotlib.pyplot as plt
    names = []
    for domain in m.DOMAINS:
        bins = [row for row in summary["bins"] if row["domain"] == domain and row["pair_count"]]
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        ax.plot([row["bin"] for row in bins], [row["mean_gradient"] for row in bins], marker="o")
        ax.set(xlabel="H=2 structural similarity decile", ylabel="Mean projected-gradient cosine", title=domain)
        for extension in ("png", "svg"):
            name = f"struct_grad_bins_{domain.lower()}.{extension}"
            metadata = {"Software": "PB Exp1"} if extension == "png" else {"Date": None, "Creator": "PB Exp1"}
            fig.savefig(directory / name, dpi=160, metadata=metadata)
            names.append(name)
        plt.close(fig)
    return names


def analyze(output=m.OUTPUT, gradient_cache=m.GRADIENT_CACHE, plots=True):
    output = Path(output).resolve()
    frozen = m.records(m.frozen_files())
    m.guard_output(output, frozen)
    feature_rows, sources = m.load_inputs()
    candidates = {domain: [row["source_dialog_id"] for row in rows] for domain, rows in feature_rows.items()}
    sources += frozen + m.records(Path(__file__).parent.glob("*.py"))
    gradient_ids, arrays, reference, gradient_sources = load_gradients(gradient_cache, candidates)
    m.guard_output(output, gradient_sources)
    sources += gradient_sources
    lookup = {sid: index for index, sid in enumerate(gradient_ids)}
    correlations, robustness, stability, bins, cosine_stats = [], [], [], [], {}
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
        sensitivity = {"domain": domain}
        for depth in (1, 2, 3):
            matrix = m.structural_matrix(feature_rows[domain], depth)[1]
            structural = m.off_diagonal(matrix)
            rho = m.spearman(structural, pairs[0])
            if depth == 2:
                correlations.append({"domain": domain, "pair_count": len(structural), "H2_main": rho})
                bins += [{"domain": domain, **row} for row in m.decile_bins(structural, pairs[0])]
            else:
                sensitivity[f"H{depth}"] = rho
        robustness.append(sensitivity)
    summary = {"stage": "complete", "main_experiment": "Exp1", "main_depth": 2,
               "gradient_representation": DESCRIPTION,
               "candidate_counts": {domain: len(ids) for domain, ids in candidates.items()},
               "correlation": correlations, "bins": bins,
               "appendix": {"depth_robustness": robustness, "projection_stability": stability},
               "gradient_cosine_statistics": cosine_stats,
               "reference_lora_sha256": reference["initial_lora_sha256"]}
    summary["findings"] = []
    for row in correlations:
        rho = row["H2_main"]
        association = "positive" if rho is not None and rho > 0 else "negative" if rho is not None and rho < 0 else "undefined or zero"
        summary["findings"].append(f"{row['domain']}: structural–gradient association at H=2 is {association} (Spearman={rho}).")
    summary["findings"].append("The association is diagnostic and does not establish downstream gains or causal equivalence. WL depth and projection settings were not chosen using these results.")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".analysis-", dir=output) as temporary:
        stage = Path(temporary)
        m.write_csv(stage / "struct_grad_correlation.csv", correlations, list(correlations[0]))
        m.write_csv(stage / "appendix_depth_robustness.csv", robustness, list(robustness[0]))
        m.write_csv(stage / "struct_grad_bins.csv", bins, list(bins[0]))
        m.write_json(stage / "gradient_projection_stability.json", stability)
        summary["figures"] = plot_results(stage, summary) if plots else []
        m.write_json(stage / "summary.json", summary)
        common._atomic_write(stage / "summary.md", [report(summary).encode()])
        files = sorted(path.name for path in stage.iterdir())
        unique_sources = {row["path"]: row for row in sources}
        sources = [unique_sources[key] for key in sorted(unique_sources)]
        m.verify_inputs(sources)
        configuration = {"main_experiment": "Exp1", "main_depth": 2,
                         "appendix_depths": [1, 3], "projection_stability_role": "appendix implementation check",
                         "pairs": "within-domain unordered i<j", "selected_id_access": False,
                         "gradient_similarity": DESCRIPTION, "negative_gradient_cosines": "retained",
                         "binning": "inverted-CDF deciles; equal values in lower bin; empty bins retained",
                         "blas_threads": 1, "numpy_version": np.__version__}
        if plots:
            import matplotlib
            configuration["matplotlib_version"] = matplotlib.__version__
        manifest = {"version": 2, "stage": "complete", "sources": sources,
                    "configuration": configuration, "frozen_inputs_unchanged": True,
                    "artifacts": [{"path": name, "sha256": common.digest(stage / name)} for name in files]}
        m.write_json(stage / "manifest.json", manifest)
        # Remove retired experiment artifacts only after successful computation
        # and source verification. Full-pool Exp1 files are replaced below.
        retired = list(REMOVED_ARTIFACTS)
        if not plots:
            retired += [f"struct_grad_bins_{domain.lower()}.{ext}" for domain in m.DOMAINS for ext in ("png", "svg")]
        for name in retired:
            (output / name).unlink(missing_ok=True)
        for name in [*files, "manifest.json"]:
            (stage / name).replace(output / name)
        m.verify_inputs(frozen)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=m.OUTPUT)
    parser.add_argument("--gradient-cache", type=Path, default=m.GRADIENT_CACHE)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    result = analyze(args.output_dir, args.gradient_cache, not args.no_plots)
    print(report(result))


if __name__ == "__main__":
    main()
