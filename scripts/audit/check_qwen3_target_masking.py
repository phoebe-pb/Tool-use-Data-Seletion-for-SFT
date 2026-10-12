"""Focused target-only masking sanity check; no training or dataset writes.

Run: .venv-sft/bin/python scripts/audit/check_qwen3_target_masking.py
Use --representative-only to skip the subsequent complete Airline/Retail scan.
"""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from training.preprocessing import adapt_areal_row
from training.preprocessing.qwen3_target_masking import encode_target_only

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def rows(path):
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            row = json.loads(line)
            identifier = row["metadata"]["source_dialog_id"]
            domain = next((d for d in ("airline", "retail")
                           if identifier.startswith(d + "_dialog_")), None)
            if domain:
                yield number, domain, len(line), row


def representatives(path):
    selected = {}
    scores = {}
    for number, domain, size, row in rows(path):
        answer = row["answer"]
        calls = answer.get("tool_calls") or []
        candidates = {
            "text": bool(answer["content"]) and not calls,
            "single call": len(calls) == 1 and bool(answer.get("thinking")),
            "multiple calls": len(calls) > 1,
            "mixed text + calls": bool(answer["content"]) and bool(calls),
            "empty reasoning": not answer.get("thinking"),
            "longest serialized history": True,
            "most history messages": True,
        }
        for case, matches in candidates.items():
            score = -size if case == "longest serialized history" else (
                -len(row["messages"]) if case == "most history messages" else size
            )
            key = domain, case
            if matches and (key not in scores or score < scores[key]):
                scores[key] = score
                selected[key] = number, row
    for domain in ("airline", "retail"):
        for case in ("text", "single call", "multiple calls", "most history messages"):
            require((domain, case) in selected, f"Missing coverage: {domain} {case}")
    return selected


def check_row(tokenizer, row, *, diagnostic=False):
    adapted = adapt_areal_row(row)
    history, answer = adapted["messages"], adapted["answer"]
    encoded, target_start = encode_target_only(tokenizer, row)
    full_ids, labels = encoded["input_ids"], encoded["labels"]
    require(len(full_ids) == len(labels), "Input/label length mismatch")
    require(all(label == -100 for label in labels[:target_start]), "Context receives loss")
    require(labels[target_start:] == full_ids[target_start:], "Target labels differ from input IDs")

    target = tokenizer.decode(full_ids[target_start:], skip_special_tokens=False,
                              clean_up_tokenization_spaces=False)
    closing = tokenizer.eos_token + "\n"
    require(target.endswith(closing), "Target is missing native assistant EOS/closing newline")
    closing_ids = tokenizer(closing, add_special_tokens=False)["input_ids"]
    require(full_ids[-len(closing_ids):] == closing_ids, "Assistant closing token IDs missing")
    require(labels[-len(closing_ids):] == closing_ids, "Assistant closing tokens not supervised")

    # Check only the CURRENT answer, without investigating historical suppression.
    body = target[:-len(closing)]
    thinking = re.match(r"<think>\n(.*?)\n</think>\n\n", body, re.S)
    require(thinking is not None, "First supervised tokens are not the native current-answer thinking block")
    require(thinking.group(1) == (answer.get("reasoning_content") or "").strip("\n"),
            "Current reasoning incomplete or different")
    rest = body[thinking.end():]
    call_blocks = re.findall(r"<tool_call>\n(.*?)\n</tool_call>", rest, re.S)
    calls = answer.get("tool_calls") or []
    require(len(call_blocks) == len(calls), "Current tool calls incomplete")
    for serialized, call in zip(call_blocks, calls):
        function = call.get("function", call)
        arguments = function["arguments"]
        expected = json.loads(arguments) if isinstance(arguments, str) else arguments
        require(json.loads(serialized) == {"name": function["name"], "arguments": expected},
                "Current tool name/arguments changed or reordered")
    visible = rest.split("<tool_call>\n", 1)[0]
    content = answer["content"].lstrip("\n")
    require(visible == content + ("\n" if calls and answer["content"] else ""),
            "Current visible content incomplete or different")
    require("<|im_start|>assistant" not in target, "Generation header receives loss")

    if diagnostic:
        prompt = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(history + [answer], tokenize=False, add_generation_prompt=False)
        require(prompt.endswith("<|im_start|>assistant\n"), "Unexpected generation prefix")
        require(full.startswith(prompt), "Context/full rendered-text prefix mismatch")
        require(full[len(prompt):] == target, "Token boundary differs from rendered current-answer boundary")
        print("  Last 100 characters before target:", repr(prompt[-100:]))
        snippet = target if len(target) <= 380 else target[:200] + "\n… [truncated] …\n" + target[-120:]
        print("  Supervised target:\n" + snippet)
    return target_start, len(full_ids)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/areal/tau2_sft_train.jsonl")
    parser.add_argument("--representative-only", action="store_true")
    args = parser.parse_args()
    source_hash = digest(args.data)
    adapter = ROOT / "training/preprocessing/qwen3_adapter.py"
    adapter_hash = digest(adapter)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, cache_dir=ROOT / ".cache/huggingface/hub", local_files_only=True,
    )
    print(f"Tokenizer: {MODEL}@{REVISION}; native template; enable_thinking unset; tools omitted")
    print("No truncation/padding. Context includes assistant generation header; loss starts after it.")
    samples = representatives(args.data)
    for (domain, case), (number, row) in sorted(samples.items()):
        snapshot = deepcopy(row)
        metadata = row["metadata"]
        print(f"\n{domain}: {case}; {metadata['source_dialog_id']} turn={metadata['turn_index']} line={number}")
        try:
            start, total = check_row(tokenizer, row, diagnostic=case in ("text", "single call"))
        except Exception as exc:
            raise AssertionError(f"{metadata['source_dialog_id']} turn={metadata['turn_index']} line={number}: {exc}") from exc
        require(row == snapshot, "Raw representative row mutated")
        print(f"  PASS: context/prompt={start}; target_start={start}; full={total}; target={total-start}")
    counts = Counter()
    shapes = Counter()
    largest = (0, None)
    started = time.monotonic()
    if not args.representative_only:
        print("\nChecking all Airline/Retail rows…", flush=True)
        for number, domain, _, row in rows(args.data):
            metadata = row["metadata"]
            try:
                _, total = check_row(tokenizer, row)
            except Exception as exc:
                raise AssertionError(f"{domain} {metadata['source_dialog_id']} turn={metadata['turn_index']} line={number}: {exc}") from exc
            counts[domain] += 1
            answer = row["answer"]
            shapes["empty reasoning"] += int(not answer.get("thinking"))
            shapes["mixed text + calls"] += int(bool(answer["content"]) and bool(answer.get("tool_calls")))
            if total > largest[0]:
                largest = total, (metadata["source_dialog_id"], metadata["turn_index"], number)
            if sum(counts.values()) % 1000 == 0:
                print(f"  PASS {sum(counts.values()):,} rows ({time.monotonic()-started:.1f}s)", flush=True)
    require(digest(args.data) == source_hash, "Raw dataset changed")
    require(digest(adapter) == adapter_hash, "Adapter changed")
    print(f"\nPASS: {len(samples)} representative cases; complete scan={dict(counts)}; failures=0")
    print(f"Unusual targets checked: {dict(shapes)}; largest full sequence={largest}")
    print("SAFE: target_start = len(prompt_ids), guarded by exact token-prefix equality.")
    print("Supervise full_ids[target_start:] including current reasoning/content/calls and assistant EOS/newline.")
    print("Dataset and adapter unchanged. No training pipeline, tool schemas, or historical reasoning changes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
