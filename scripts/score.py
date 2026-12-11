import argparse
from collections import Counter
import json
from pathlib import Path

from .common import read_indexed, valid_calls, write_json, write_jsonl
from .predict import category_for


def reject_json_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def parse_calls(raw_output):
    text = raw_output.lstrip(" \t\r\n")
    if not text.startswith("["):
        return None
    try:
        calls, _ = json.JSONDecoder(parse_constant=reject_json_constant).raw_decode(text)
    except ValueError:
        return None
    return calls if valid_calls(calls) else None


def inspect_prediction(question, answer, prediction):
    calls = parse_calls(prediction["raw_output"])
    # Member B implements the BFCL matching rules using question['function']
    # and answer['ground_truth'], then assigns correct and error labels.
    return {
        "id": question["id"],
        "category": category_for(question["id"]),
        "format_valid": calls is not None,
        "parsed_calls": calls,
        "correct": None,
        "errors": ["format"] if calls is None else [],
    }


def main():
    parser = argparse.ArgumentParser(description="Check benchmark coverage and parse prediction format for handoff.")
    parser.add_argument("--benchmark-dir", type=Path, default=Path("benchmark"))
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-subset", action="store_true", help="Accept a smoke run with fewer questions")
    args = parser.parse_args()
    questions = read_indexed(args.benchmark_dir / f"{args.split}_questions.jsonl")
    answers = read_indexed(args.benchmark_dir / f"{args.split}_answers.jsonl")
    predictions = read_indexed(args.predictions)
    missing = questions.keys() - predictions.keys()
    unknown = predictions.keys() - questions.keys()
    if questions.keys() != answers.keys():
        parser.error("Question and answer IDs differ")
    if unknown or (missing and not args.allow_subset):
        parser.error(f"Prediction coverage mismatch: {len(missing)} missing, {len(unknown)} unknown")
    rows = [inspect_prediction(questions[key], answers[key], prediction) for key, prediction in predictions.items()]
    counts = Counter(row["category"] for row in rows)
    format_counts = Counter(row["category"] for row in rows if row["format_valid"])
    write_jsonl(args.output_dir / "scores.jsonl", rows)
    write_json(args.output_dir / "summary.json", {
        "status": "format_only",
        "split": args.split,
        "rows": len(rows),
        "format_valid": sum(format_counts.values()),
        "by_category": {
            category: {"rows": count, "format_valid": format_counts[category]}
            for category, count in sorted(counts.items())
        },
    })
    print(f"Wrote format checks for {len(rows)} predictions; semantic scoring is pending")


if __name__ == "__main__":
    main()
