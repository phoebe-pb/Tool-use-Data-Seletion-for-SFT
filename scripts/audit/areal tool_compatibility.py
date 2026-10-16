"""Compare full AReaL assistant calls with evaluation schemas; write one summary."""

import json
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.training.preprocessing.tau2_tools import official_environment

SOURCE = ROOT / "data/raw/areal/tau2_sft_train.jsonl"
REPORT = ROOT / "data/audit/areal/2. areal tool_compatibility.md"
DOMAINS = ("airline", "retail", "telecom")


def replace_table(text, header, rows):
    lines = text.splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.strip() == header)
    end = start + 2  # Retain the original header and alignment row verbatim.
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    lines[start + 2:end] = [row + "\n" for row in rows]
    return "".join(lines)


def reproduce(text, commands):
    text, count = re.subn(
        r"## Reproduce\b[\s\S]*\Z",
        lambda _: "## Reproduce\n\n```bash\n" + "\n".join(commands) + "\n```\n",
        text,
    )
    if count != 1:
        raise ValueError("Expected one Reproduce section")
    return text


def official_validators():
    validators, user_tool_names = {}, {}
    for domain in DOMAINS:
        environment = official_environment(domain)
        validators[domain] = {}
        user_tool_names[domain] = (
            {tool.name for tool in environment.get_user_tools()}
            if environment.user_tools is not None else set()
        )
        for tool in environment.get_tools():
            schema = tool.openai_schema["function"]["parameters"]
            Draft202012Validator.check_schema(schema)
            validators[domain][tool.name] = Draft202012Validator(schema)
    return validators, user_tool_names


def main():
    validators, user_tool_names = official_validators()
    counts = Counter()
    telecom_user_calls = 0

    @lru_cache(maxsize=32768)
    def check(domain, name, arguments_json):
        if name not in validators[domain]:
            return "name_absent"
        return ("valid" if validators[domain][name].is_valid(json.loads(arguments_json))
                else "argument_invalid")

    with SOURCE.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            metadata = row["metadata"]
            sid = metadata["source_dialog_id"]
            if sid.startswith("airline_dialog_"):
                domain = "airline"
            elif sid.startswith("retail_dialog_"):
                domain = "retail"
            elif "task_id" in metadata:
                domain = "telecom"
            else:
                raise ValueError(f"Unknown domain: {sid}")
            if row["answer"]["role"] != "assistant":
                raise ValueError(f"Non-assistant target: {sid}")
            for call in row["answer"].get("tool_calls") or []:
                function = call.get("function", call)
                name, arguments = function["name"], function["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not isinstance(arguments, dict):
                    raise ValueError(f"Non-object arguments: {sid}/{name}")
                status = check(domain, name, json.dumps(arguments, sort_keys=True))
                counts[domain, "target", status] += 1
                if domain == "telecom" and status == "name_absent" and name in user_tool_names[domain]:
                    telecom_user_calls += 1


    text = REPORT.read_text(encoding="utf-8")
    rows = []
    for domain in DOMAINS:
        valid = counts[domain, "target", "valid"]
        invalid = counts[domain, "target", "argument_invalid"]
        missing = counts[domain, "target", "name_absent"]
        total = valid + invalid + missing
        percent = 100 * valid / total if total else 0
        rows.append(f"| {domain.title()} | {total:,} | {valid:,} ({percent:.3f}%) | {invalid} | {missing} |")
    text = replace_table(text, "| Domain | Target calls | Exact name & valid arguments | Same-name invalid arguments | Name absent |", rows)
    compatible = all(counts[d, "target", status] == 0 for d in ("airline", "retail")
                     for status in ("argument_invalid", "name_absent"))
    text = re.sub(r"- Airline and Retail:.*", "- Airline and Retail: " + (
        "all supervised tool-call targets are valid under the official tau2 assistant schemas."
        if compatible else "incompatible supervised tool-call targets found; see results."), text)
    text = re.sub(r"- Telecom:.*", f"- Telecom: {telecom_user_calls} supervised assistant calls use tools that are only available to the user, not in the official Tau2 assistant tool schema.", text)
    text = text.replace("(`scriptxx)", "(`scripts/training/preprocessing/tau2_tools.py`, called by `scripts/training/train_sft.py`)")
    text = reproduce(text, [".venv-tau2/bin/python 'scripts/audit/areal tool_compatibility.py'"])
    REPORT.write_text(text, encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
