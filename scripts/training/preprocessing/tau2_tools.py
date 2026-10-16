"""Official tau2 registries, isolated from the SFT Python dependencies."""

import argparse
from functools import lru_cache
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
CHECKOUT = ROOT / "third_party/tau2-bench-v1.0.1"
COMMIT = "fc0055dc4e0a316c3f83133267fbd6faaa770992"
INJECTION_DOMAINS = ("airline", "retail")


@lru_cache(maxsize=3)
def official_environment(domain):
    """Shared with the compatibility audit; no corpus validation is run here."""
    if domain not in (*INJECTION_DOMAINS, "telecom"):
        raise ValueError(f"Unsupported tau2 domain: {domain}")
    commit = subprocess.check_output(
        ["git", "-C", str(CHECKOUT), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != COMMIT:
        raise ValueError(f"Unexpected evaluation checkout: {commit}")
    # Always import the same pinned checkout, even if another tau2 is installed.
    sys.path.insert(0, str(CHECKOUT / "src"))
    module = import_module(f"tau2.domains.{domain}.environment")
    if not Path(module.__file__).resolve().is_relative_to(CHECKOUT.resolve()):
        raise ValueError(f"Unexpected tau2 module: {module.__file__}")
    return module.get_environment(solo_mode=False)


@lru_cache(maxsize=2)
def get_tau2_domain_tools(domain):
    """Load each registry once per SFT process using the existing tau2 venv.

    The worker exports each official Tool.openai_schema without reconstruction.
    Keeping tau2 imports in a separate interpreter preserves SFT dependencies
    and random state. The returned list is reused for every row of the domain.
    """
    if domain not in INJECTION_DOMAINS:
        raise ValueError(f"Tool-schema injection is limited to {INJECTION_DOMAINS}")
    python = ROOT / ".venv-tau2/bin/python"
    if not python.is_file():
        raise FileNotFoundError(f"Official schema loading requires {python}; see README.md")
    result = subprocess.run(
        [str(python), "-m", "scripts.training.preprocessing.tau2_tools", "--domain", domain],
        cwd=ROOT, env={**os.environ, "TAU2_DATA_DIR": str(CHECKOUT / "data")},
        text=True, stdout=subprocess.PIPE, check=True,
    )
    return json.loads(result.stdout)


def tools_for_areal_row(row):
    """Select a complete registry by domain; leave Telecom preprocessing alone."""
    sid = row["metadata"]["source_dialog_id"]
    for domain in INJECTION_DOMAINS:
        if sid.startswith(f"{domain}_dialog_"):
            return get_tau2_domain_tools(domain)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=INJECTION_DOMAINS, required=True)
    args = parser.parse_args()
    tools = official_environment(args.domain).get_tools()
    print(json.dumps([tool.openai_schema for tool in tools]))


if __name__ == "__main__":
    main()
