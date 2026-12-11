import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from .common import add_model_arguments, load_tokenizer, model_source, read_jsonl, sha256, valid_calls, write_json
from .prompt import IGNORE_INDEX, encode_example, encoding_preview


def read_training_rows(path):
    for number, row in enumerate(read_jsonl(path), 1):
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) != 3 or any(
            not isinstance(message, dict)
            or message.get("role") != role
            or not isinstance(message.get("content"), str)
            for message, role in zip(messages, ("system", "user", "assistant"))
        ):
            raise ValueError(f"{path}:{number}: expected system, user and assistant text messages")
        try:
            calls = json.loads(messages[-1]["content"])
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: invalid assistant JSON") from exc
        if not valid_calls(calls):
            raise ValueError(f"{path}:{number}: invalid call array or call fields")
        yield row, len(calls)


def read_ids(path):
    source_ids = set()
    row_indices = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        for line, row in enumerate(csv.DictReader(source), 1):
            row_index = int(row["row_index"])
            source_id = row["source_id"].strip()
            if int(row["line_1based"]) != line or row_index < 0 or row_index in row_indices:
                raise ValueError(f"{path}: invalid alignment or repeated row_index at record {line}")
            if not source_id or source_id in source_ids:
                raise ValueError(f"{path}: empty or repeated source_id at record {line}")
            source_ids.add(source_id)
            row_indices.add(row_index)
    return source_ids, row_indices


def audit_split(path, tokenizer=None, max_length=None):
    id_path = path.with_name(f"{path.stem}_ids.csv")
    source_ids, row_indices = read_ids(id_path)
    call_counts = Counter()
    lengths = []
    oversized = []
    preview = None
    supervised_tokens = 0
    for number, (row, call_count) in enumerate(read_training_rows(path), 1):
        call_counts[call_count] += 1
        if tokenizer is not None:
            encoded = encode_example(tokenizer, row)
            length = len(encoded["input_ids"])
            lengths.append(length)
            supervised_tokens += sum(label != IGNORE_INDEX for label in encoded["labels"])
            if max_length is not None and length > max_length:
                oversized.append(number)
            if preview is None:
                preview = encoding_preview(tokenizer, encoded)
    row_count = sum(call_counts.values())
    if not row_count or row_count != len(source_ids):
        raise ValueError(f"{path}: found {row_count} rows and {len(source_ids)} source IDs")
    stats = {"rows": row_count, "calls_per_example": dict(sorted(call_counts.items())), "sha256": sha256(path)}
    if lengths:
        stats.update(max_tokens=max(lengths), supervised_tokens=supervised_tokens, oversized_lines=oversized)
    return stats, source_ids, row_indices, preview


def main():
    parser = argparse.ArgumentParser(description="Audit the supplied training splits and optionally inspect tokenization.")
    parser.add_argument("--data-dir", type=Path, default=Path("train"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenize", action="store_true", help="Tokenize the initial train and validation splits")
    parser.add_argument("--max-length", type=int)
    add_model_arguments(parser)
    args = parser.parse_args()
    if args.max_length is not None and (args.max_length < 1 or not args.tokenize):
        parser.error("--max-length needs a positive value and --tokenize")
    tokenizer = load_tokenizer(*model_source(args)) if args.tokenize else None
    stats, previews = {}, {}
    known_ids, known_indices = set(), set()
    for split in ("initial_train", "validation", "extension_pool"):
        split_tokenizer = tokenizer if split != "extension_pool" else None
        result, source_ids, row_indices, preview = audit_split(
            args.data_dir / f"{split}.jsonl", split_tokenizer, args.max_length
        )
        if known_ids & source_ids or known_indices & row_indices:
            raise ValueError(f"{split}: overlap with a previous training split")
        known_ids.update(source_ids)
        known_indices.update(row_indices)
        stats[split] = result
        if preview is not None:
            previews[split] = preview
        print(f"{split}: {result['rows']} rows, {result['calls_per_example'].get(0, 0)} empty call arrays")
    write_json(args.output_dir / "data_stats.json", stats)
    if previews:
        write_json(args.output_dir / "encoding_preview.json", previews)
    print(f"Data audit written to {args.output_dir}")


if __name__ == "__main__":
    main()
