"""Run Exp1 and appendix checks using the shared complete gradient cache."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from script.eval.ours import metrics as m
from scripts.selection import common
from scripts.selection.ours import build_graphs as graphs
from scripts.selection.ours import build_wl_features as wl


def prepare_caches():
    """Validate complete pool inputs and create only missing graph/WL caches."""
    m.require(m.DATA.is_file(), "Missing canonical candidate pool; follow the existing README setup")
    with m.DATA.open("rb") as stream:
        m.require(not stream.read(128).startswith(b"version https://git-lfs.github.com/spec/"),
                  "Hydrate data/processed/areal/areal_traj.jsonl using the existing README setup first")
    watched = m.records([m.DATA, *list((m.ROOT / "scripts/selection/ours").glob("*.py"))])
    if not (graphs.DEFAULT_CACHE / "manifest.json").exists():
        graphs.build_cache()
    if not (wl.DEFAULT_CACHE / "manifest.json").exists():
        wl.build_cache()
    m.load_inputs()  # Validate the complete canonical/WL pools; no selected IDs.
    m.verify_inputs(watched)


def directory_hashes(directory):
    return {str(path.relative_to(directory)): common.digest(path)
            for path in sorted(Path(directory).rglob("*")) if path.is_file()}


def run(stage="all", output=m.OUTPUT, gradient_cache=m.GRADIENT_CACHE, plots=True):
    from script.eval.ours.analyze import analyze, load_gradients
    output, gradient_cache = Path(output).resolve(), Path(gradient_cache).resolve()
    m.require(not (output == gradient_cache or output in gradient_cache.parents or gradient_cache in output.parents),
              "Analysis and gradient cache must be separate directories")
    prepare_caches()
    if stage in ("all", "gradients"):
        if (gradient_cache / "manifest.json").exists():
            candidates = common.load_candidates(m.DATA, m.DOMAINS)
            load_gradients(gradient_cache, candidates)
        else:
            from script.eval.ours.extract_gradients import run as extract
            extract(cache=gradient_cache)
    if stage in ("all", "analysis"):
        analyze(output=output, gradient_cache=gradient_cache, plots=plots)
        first = directory_hashes(output)
        with TemporaryDirectory(prefix="validation-rerun-") as temporary:
            other = Path(temporary)
            analyze(output=other, gradient_cache=gradient_cache, plots=plots)
            second = directory_hashes(other)
        m.require(first == second, "CPU analysis rerun is not byte-identical")
        print(json.dumps({"analysis_outputs_byte_identical": True, "artifacts": len(first)}, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "gradients", "analysis"), default="all")
    parser.add_argument("--output-dir", type=Path, default=m.OUTPUT)
    parser.add_argument("--gradient-cache", type=Path, default=m.GRADIENT_CACHE)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    run(args.stage, args.output_dir, args.gradient_cache, not args.no_plots)


if __name__ == "__main__":
    main()
