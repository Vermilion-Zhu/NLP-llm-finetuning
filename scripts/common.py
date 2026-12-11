import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


BASE_MODEL = "Qwen/Qwen2.5-0.5B"
BASE_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            yield row


@contextmanager
def atomic_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary_path = Path(file.name)
            yield file
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_output(path) as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def write_jsonl(path, rows):
    with atomic_output(path) as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_indexed(path):
    indexed = {}
    for row in read_jsonl(path):
        key = row.get("id")
        if not isinstance(key, str) or not key or key in indexed:
            raise ValueError(f"{path}: missing, invalid or duplicate id {key!r}")
        indexed[key] = row
    if not indexed:
        raise ValueError(f"{path}: no records")
    return indexed


def valid_calls(calls):
    return isinstance(calls, list) and all(
        isinstance(call, dict)
        and set(call) == {"name", "arguments"}
        and isinstance(call["name"], str)
        and isinstance(call["arguments"], dict)
        for call in calls
    )


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def add_model_arguments(parser):
    parser.add_argument("--model-path", type=Path, help="Local snapshot of the course Base model")
    parser.add_argument("--revision", default=BASE_REVISION)
    parser.add_argument("--offline", action="store_true")


def model_source(args):
    if args.model_path is not None:
        if not args.model_path.is_dir():
            raise ValueError(f"Model directory is missing: {args.model_path}")
        return str(args.model_path.resolve()), {"local_files_only": True}
    return BASE_MODEL, {"revision": args.revision, "local_files_only": args.offline}


def load_tokenizer(source, options):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(source, fix_mistral_regex=False, **options)


def resolve_precision(device, precision="auto"):
    import torch

    if device == "cpu":
        if precision not in ("auto", "fp32"):
            raise ValueError("CPU smoke testing requires fp32")
        return "fp32"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Enable a GPU or use --device cpu for local smoke tests.")
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if precision == "auto":
        return "bf16" if bf16 else "fp16"
    if precision == "bf16" and not bf16:
        raise RuntimeError("This GPU does not have native BF16 support")
    return precision
