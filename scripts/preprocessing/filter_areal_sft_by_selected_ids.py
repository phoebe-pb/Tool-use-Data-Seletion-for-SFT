"""Filter original released AReaL SFT rows by selected trajectory IDs."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_selected_ids(path):
    selected = set()
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            identifier = line.rstrip("\r\n")
            if not identifier.strip():
                raise ValueError(f"selected-ID line {number}: empty ID")
            if identifier in selected:
                raise ValueError(f"selected-ID line {number}: duplicate {identifier!r}")
            selected.add(identifier)
    return selected


def filter_rows(raw, selected_ids, output):
    for source in (raw, selected_ids):
        if output.resolve() == source.resolve() or (
            output.exists() and output.samefile(source)
        ):
            raise ValueError("output must differ from both input files")
    selected = read_selected_ids(selected_ids)
    recovered = set()
    row_count = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with raw.open("rb") as source, NamedTemporaryFile(
            mode="wb", dir=output.parent, prefix=f".{output.name}.", delete=False
        ) as destination:
            temporary = Path(destination.name)
            for number, line in enumerate(source, 1):
                try:
                    identifier = json.loads(line)["metadata"]["source_dialog_id"]
                    if not isinstance(identifier, str) or not identifier.strip():
                        raise ValueError("invalid source_dialog_id")
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"raw line {number}: {exc}") from exc
                if identifier in selected:
                    # Copy bytes verbatim, including whitespace and line endings.
                    destination.write(line)
                    recovered.add(identifier)
                    row_count += 1
        missing = selected - recovered
        if missing:
            examples = ", ".join(repr(identifier) for identifier in sorted(missing)[:5])
            raise ValueError(f"{len(missing)} selected IDs absent from raw data: {examples}")
        temporary.replace(output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return len(recovered), row_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--selected-ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        trajectories, rows = filter_rows(args.raw, args.selected_ids, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"trajectories={trajectories}, raw SFT rows={rows} -> {args.output}")


if __name__ == "__main__":
    main()
