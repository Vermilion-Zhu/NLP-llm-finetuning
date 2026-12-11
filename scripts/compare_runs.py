import argparse
from pathlib import Path

from .common import read_indexed, write_jsonl


def main():
    parser = argparse.ArgumentParser(description="Join two or more scores.jsonl on the same question IDs.")
    parser.add_argument("--run", action="append", nargs=2, required=True, metavar=("NAME", "SCORES"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = {name: read_indexed(Path(path)) for name, path in args.run}
    if len(runs) < 2 or len(runs) != len(args.run):
        parser.error("Provide two or more distinctly named runs")
    first = next(iter(runs.values()))
    for name, rows in runs.items():
        if rows.keys() != first.keys():
            parser.error(f"{name}: comparison expects the same IDs for each run")
        if any(rows[key]["category"] != row["category"] for key, row in first.items()):
            parser.error(f"{name}: categories disagree across runs")
    write_jsonl(args.output, (
        {"id": key, "category": row["category"], "runs": {name: rows[key] for name, rows in runs.items()}}
        for key, row in first.items()
    ))
    print(f"Joined {len(first)} questions across {len(runs)} runs")


if __name__ == "__main__":
    main()
