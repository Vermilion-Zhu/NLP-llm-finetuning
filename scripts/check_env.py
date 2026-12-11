import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
import shutil
from tempfile import TemporaryFile

from .common import add_model_arguments, load_tokenizer, model_source, resolve_precision, write_json
from .prompt import render_prompt, stop_token_ids


def main():
    parser = argparse.ArgumentParser(description="Check the runtime and attached course files.")
    parser.add_argument("--data-dir", type=Path, default=Path("train"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--check-tokenizer", action="store_true")
    add_model_arguments(parser)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryFile(dir=args.output_dir) as probe:
        probe.write(b"write check")
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "requested_device": args.device,
        "free_disk_gib": round(shutil.disk_usage(args.output_dir).free / 2**30, 2),
        "data_dir": str(args.data_dir.resolve()),
        "packages": {},
        "errors": [],
    }
    errors = report["errors"]
    for name in ("torch", "transformers", "peft", "accelerate", "huggingface-hub", "safetensors"):
        try:
            report["packages"][name] = version(name)
        except PackageNotFoundError:
            errors.append(f"Package is missing: {name}")
    for split in ("initial_train", "validation", "extension_pool"):
        for name in (f"{split}.jsonl", f"{split}_ids.csv"):
            path = args.data_dir / name
            if not path.is_file() or not path.stat().st_size:
                errors.append(f"Missing or empty data file: {path}")

    try:
        import torch
        from packaging.version import Version

        if Version(torch.__version__) < Version("2.6"):
            errors.append("PyTorch 2.6 or newer is required to reload complete Trainer checkpoints")
        report["torch_cuda_build"] = torch.version.cuda
        report["cuda_available"] = torch.cuda.is_available()
        precision = resolve_precision(args.device, args.precision)
        report["precision"] = precision
        dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
        if args.device == "cuda":
            gpu = torch.cuda.get_device_properties(0)
            free, total = torch.cuda.mem_get_info(0)
            report["gpu"] = {
                "name": gpu.name,
                "capability": [gpu.major, gpu.minor],
                "total_gib": round(total / 2**30, 2),
                "free_gib": round(free / 2**30, 2),
            }
        matrix = torch.ones((8, 8), device=args.device, dtype=dtype)
        report["tensor_check"] = float((matrix @ matrix)[0, 0].item()) == 8.0
        if not report["tensor_check"]:
            errors.append("Unexpected result from PyTorch matrix multiplication")
    except Exception as exc:
        errors.append(f"PyTorch check failed: {exc}")

    try:
        from peft import LoraConfig
        from transformers import Trainer

        report["training_imports"] = [Trainer.__name__, LoraConfig.__name__]
    except Exception as exc:
        errors.append(f"Training imports failed: {exc}")

    if args.check_tokenizer:
        try:
            source, options = model_source(args)
            tokenizer = load_tokenizer(source, options)
            render_prompt(tokenizer, [{"role": "user", "content": "check"}])
            report["tokenizer"] = {"source": source, "stop_ids": stop_token_ids(tokenizer)}
        except Exception as exc:
            errors.append(f"Tokenizer check failed: {exc}")

    out_path = args.output_dir / "env.json"
    write_json(out_path, report)
    print(f"Environment report: {out_path}")
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    print(f"Environment check passed on {args.device} ({report['precision']})")


if __name__ == "__main__":
    main()
