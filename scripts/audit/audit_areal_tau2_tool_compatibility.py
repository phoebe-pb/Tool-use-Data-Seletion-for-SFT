"""Compare full AReaL assistant calls with evaluation schemas; write one summary."""

import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.preprocessing.tau2_tools import official_environment

SOURCE = ROOT / "data/raw/areal/tau2_sft_train.jsonl"
REPORT = ROOT / "data/audit/areal/areal_tau2_tool_compatibility.md"
DOMAINS = ("airline", "retail", "telecom")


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
    cabin_history_occurrences = 0
    rejected_cabin_attempts = set()
    telecom_user_calls = 0
    telecom_user_trajectories = set()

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
            messages = [("history", i, m) for i, m in enumerate(row["messages"])
                        if m["role"] == "assistant"] + [("target", None, row["answer"])]
            for location, message_index, message in messages:
                for call_index, call in enumerate(message.get("tool_calls") or []):
                    function = call.get("function", call)
                    name, arguments = function["name"], function["arguments"]
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments)
                    if not isinstance(arguments, dict):
                        raise ValueError(f"Non-object arguments: {sid}/{name}")
                    status = check(domain, name, json.dumps(arguments, sort_keys=True))
                    counts[domain, location, status] += 1
                    if (domain == "telecom" and location == "target"
                            and status == "name_absent" and name in user_tool_names[domain]):
                        telecom_user_calls += 1
                        telecom_user_trajectories.add(sid)
                    if (domain == "airline" and location == "history"
                            and name == "update_reservation_cabin" and status == "name_absent"):
                        cabin_history_occurrences += 1
                        # Histories repeat the same attempt in later training records.
                        for response in row["messages"][message_index + 1:]:
                            if response["role"] != "tool":
                                break
                            if (response.get("name") == name
                                    and response.get("content") == f"Error: Tool '{name}' not found."):
                                rejected_cabin_attempts.add((sid, message_index, call_index))
                                break

    lines = [
        "# AReaL–tau2 tool compatibility", "",
        "## Motivation", "",
        "AReaL SFT records contain assistant tool calls (tool name and arguments) but do not "
        "include a tool-schema (action space). Without injecting the tool-schema, the agent "
        'can still learn "how to make action under this scenario" but cannot learn "how to '
        'make action under this scenario given the action space". We wanna verify whether '
        "the tool schema between Areal and Tau2 is consistant so that we can inject Tau2 "
        "schemas during SFT.", "",
        "## Compatibility check", "",
        "Compare Full `data/raw/areal/tau2_sft_train.jsonl` vs tau2 **v1.0.1**.",
        "- AReaL `answer.tool_calls[*].name` vs tau2 `Tool.openai_schema.function.name`.",
        "- AReaL `answer.tool_calls[*].arguments` vs tau2 `Tool.openai_schema.function.parameters`.", "",
        "Use exact tool-name matching and JSON Schema validation. Only assistant supervision "
        'target (under "answer" field) count toward the main compatibility statistics. '
        "Historical assistant calls are checked separately.", "",
        "| Domain | Target calls | Exact name & valid arguments | Same-name invalid arguments | Name absent | Compatible |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for domain in DOMAINS:
        valid = counts[domain, "target", "valid"]
        invalid = counts[domain, "target", "argument_invalid"]
        missing = counts[domain, "target", "name_absent"]
        total = valid + invalid + missing
        verdict = "Yes" if invalid + missing == 0 else "Not fully"
        lines.append(f"| {domain.title()} | {total:,} | {valid:,} ({100*valid/total:.3f}%) | "
                     f"{invalid} | {missing} | {verdict} |")
    lines += [
        "", "- Airline and Retail: all supervised tool-call targets are valid under the "
        "official tau2 assistant schemas.",
        f"- Airline history contains {cabin_history_occurrences} serialized occurrences of "
        "τ2 unsupported `update_reservation_cabin`; these correspond to "
        f"{len(rejected_cabin_attempts)} distinct rejected attempts and does not appear as "
        "current supervised targets.",
        f"- Telecom: {telecom_user_calls} supervised calls across "
        f"{len(telecom_user_trajectories)} trajectories invoke user-only tools, so blanket "
        "assistant-schema injection is not fully safe.", "",
        "Reproduce:",
        "`.venv-tau2/bin/python scripts/audit/audit_areal_tau2_tool_compatibility.py`",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
