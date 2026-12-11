import argparse
from http.client import HTTPException
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .common import BASE_MODEL, BASE_REVISION, sha256, write_json


MODELSCOPE_REVISION = "e332bac62ed3c70fed5412a1cb5883c36efc4015"
MODEL_URL = f"https://modelscope.cn/models/{BASE_MODEL}/resolve/{MODELSCOPE_REVISION}"
# In both official repositories these seven files have identical contents.
FILE_HASHES = {
    "config.json": "479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b",
    "generation_config.json": "8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "model.safetensors": "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342",
}


def ensure_file(path, expected_hash, offline):
    if path.is_file():
        if sha256(path) != expected_hash:
            raise ValueError(f"SHA-256 mismatch: {path}; use a clean model directory")
        print(f"Verified {path.name}", flush=True)
        return
    if offline:
        raise ValueError(f"Missing file: {path}")

    print(f"Downloading {path.name} from ModelScope", flush=True)
    temporary_path = None
    try:
        with urlopen(f"{MODEL_URL}/{path.name}", timeout=60) as source:
            with NamedTemporaryFile(dir=path.parent, delete=False) as output:
                temporary_path = Path(output.name)
                copyfileobj(source, output, length=1024 * 1024)
        if sha256(temporary_path) != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Fetch and verify the official course Base from ModelScope.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--tokenizer-only", action="store_true", help="Fetch tokenizer and config files only")
    parser.add_argument("--offline", action="store_true", help="Verify an existing snapshot without downloading")
    args = parser.parse_args()
    model_dir = args.model_dir.resolve()
    if not args.offline:
        model_dir.mkdir(parents=True, exist_ok=True)
    hashes = {
        name: digest for name, digest in FILE_HASHES.items()
        if not args.tokenizer_only or name != "model.safetensors"
    }
    try:
        for name, digest in hashes.items():
            ensure_file(model_dir / name, digest, args.offline)
    except (OSError, HTTPException, ValueError) as exc:
        parser.exit(1, f"ModelScope snapshot check failed: {exc}\n")
    write_json(args.report, {
        "model": BASE_MODEL,
        "path": str(model_dir),
        "modelscope_revision": MODELSCOPE_REVISION,
        "matching_huggingface_revision": BASE_REVISION,
        "verified_sha256": hashes,
    })
    print(f"Snapshot report: {args.report}")


if __name__ == "__main__":
    main()
