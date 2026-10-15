"""Check one Airline and one Retail rendering; no audit or training.

Run: .venv-sft/bin/python scripts/audit/check_tau2_schema_injection.py
"""

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import yaml
from transformers import AutoTokenizer

from training.preprocessing.qwen3_adapter import adapt_areal_row
from training.preprocessing.qwen3_target_masking import encode_target_only
from training.preprocessing.tau2_tools import COMMIT, get_tau2_domain_tools, tools_for_areal_row

DATA = ROOT / "data/selected/areal/random/airline_retail_5pct_seed0_sft.jsonl"
IDS = DATA.with_name("airline_retail_5pct_seed0_ids.txt")
CONFIG = ROOT / "training/configs/qwen3_8b_lora_tau2_tools.yaml"
OUTPUT = ROOT / "data/audit/areal/tau2_schema_injection"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    watched = (DATA, IDS, CONFIG, ROOT / "training/preprocessing/qwen3_adapter.py")
    before = {str(p.relative_to(ROOT)): digest(p) for p in watched}
    samples, selected_ids, counts = {}, set(), Counter()
    # Count records without rendering/tokenizing the selected dataset.
    with DATA.open() as handle:
        for line in handle:
            row = json.loads(line)
            sid = row["metadata"]["source_dialog_id"]
            domain = sid.split("_dialog_")[0]
            selected_ids.add(sid)
            counts[domain] += 1
            if row["answer"].get("tool_calls"):
                samples.setdefault(domain, row)
    assert counts == {"airline": 649, "retail": 580}
    assert len(selected_ids) == 97 and selected_ids == set(IDS.read_text().splitlines())
    cfg = yaml.safe_load(CONFIG.read_text())
    assert cfg["model"]["inject_tau2_tool_schemas"] is True
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model"]["name"], revision=cfg["model"]["revision"],
        cache_dir=ROOT / ".cache/huggingface/hub", local_files_only=True,
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    examples = {}
    for domain in ("airline", "retail"):
        row = samples[domain]
        snapshot = deepcopy(row)
        tools = tools_for_areal_row(row)
        assert tools is get_tau2_domain_tools(domain)
        schemas_snapshot = deepcopy(tools)
        encoded, start = encode_target_only(tokenizer, row, tools=tools)
        baseline, old_start = encode_target_only(tokenizer, row)
        assert all(label == -100 for label in encoded["labels"][:start])
        assert encoded["labels"][start:] == encoded["input_ids"][start:]
        assert encoded["input_ids"][start:] == baseline["input_ids"][old_start:]
        adapted = adapt_areal_row(row)
        history, answer = adapted["messages"], adapted["answer"]
        prompt = tokenizer.apply_chat_template(
            history, tools=tools, tokenize=False, add_generation_prompt=True,
        )
        full = tokenizer.apply_chat_template(
            history + [answer], tools=tools, tokenize=False, add_generation_prompt=False,
        )
        assert history[0] == row["messages"][0], "System message changed"
        assert full.startswith("<|im_start|>system\n" + history[0]["content"] + "\n\n# Tools\n")
        definitions = re.search(r"<tools>\n(.*?)\n</tools>", full, re.S)
        assert definitions and [json.loads(s) for s in definitions.group(1).splitlines()] == tools
        assert full.startswith(prompt)
        target = tokenizer.decode(encoded["input_ids"][start:], skip_special_tokens=False,
                                  clean_up_tokenization_spaces=False)
        assert full[len(prompt):] == target
        assert target.index("</think>") < target.index("<tool_call>")
        assert target.endswith(tokenizer.eos_token + "\n")
        assert row == snapshot and tools == schemas_snapshot, "Input or schemas mutated"
        path = OUTPUT / f"{domain}_5pct_seed0_rendered.txt"
        path.write_text(full)
        examples[domain] = {
            "source_dialog_id": row["metadata"]["source_dialog_id"],
            "turn_index": row["metadata"]["turn_index"],
            "rendered_path": str(path.relative_to(ROOT)), "tool_count": len(tools),
            "target_start_token": start, "sequence_tokens": len(encoded["input_ids"]),
            "current_target": target,
        }
    assert get_tau2_domain_tools.cache_info().misses == 2
    after = {str(p.relative_to(ROOT)): digest(p) for p in watched}
    assert before == after, "Inputs changed during sanity check"
    summary = {
        "status": "passed", "training_launched": False, "compatibility_audit_run": False,
        "rendered_examples_checked": 2, "rows": sum(counts.values()),
        "trajectories": len(selected_ids), "domains": dict(counts),
        "unchanged_sha256": after, "tau2_commit": COMMIT,
        "tokenizer_revision": cfg["model"]["revision"], "examples": examples,
    }
    (OUTPUT / "sanity_check.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
