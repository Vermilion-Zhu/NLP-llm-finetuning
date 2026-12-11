import argparse
import csv
from pathlib import Path

from .common import add_model_arguments, load_tokenizer, model_source, read_indexed, resolve_precision, write_jsonl
from .prompt import benchmark_messages, render_prompt, stop_token_ids


def category_for(key):
    return key.rsplit("_", 1)[0]


def select_ids(questions, id_file, limit):
    if id_file is None:
        selected = list(questions)
    else:
        with id_file.open(encoding="utf-8-sig", newline="") as source:
            selected = [row["id"] for row in csv.DictReader(source)]
        if len(selected) != len(set(selected)) or set(selected) - questions.keys():
            raise ValueError(f"{id_file}: contains duplicate or unknown question IDs")
    return selected[:limit]


def predict_rows(args, selected, questions, system_text, user_format):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    source, options = model_source(args)
    precision = resolve_precision(args.device, args.precision)
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    tokenizer = load_tokenizer(source, options)
    model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype, **options)
    if args.adapter is not None:
        if not (args.adapter / "adapter_config.json").is_file():
            raise ValueError(f"Adapter files not found: {args.adapter}")
        model = PeftModel.from_pretrained(model, str(args.adapter.resolve()), local_files_only=True)
    model.to(args.device).eval()
    stop_ids = stop_token_ids(tokenizer)
    with torch.inference_mode():
        for key in selected:
            messages = benchmark_messages(questions[key], system_text, user_format)
            prompt = render_prompt(tokenizer, messages)
            encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(args.device)
            prompt_length = encoded["input_ids"].shape[-1]
            if prompt_length + args.max_new_tokens > model.config.max_position_embeddings:
                raise ValueError(f"{key}: prompt and generation budget exceed the context window")
            output = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
            generated = output[0, prompt_length:].tolist()
            end_id = generated[-1] if generated and generated[-1] in stop_ids else None
            text_ids = generated[:-1] if end_id is not None else generated
            yield {
                "id": key,
                "category": category_for(key),
                "prompt": prompt,
                "raw_output": tokenizer.decode(text_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                "stop_token_id": end_id,
                "model": source,
                "revision": args.revision,
                "adapter": str(args.adapter.resolve()) if args.adapter else None,
                "precision": precision,
                "max_new_tokens": args.max_new_tokens,
            }


def main():
    parser = argparse.ArgumentParser(description="Generate smoke predictions with a Base or LoRA adapter.")
    parser.add_argument("--benchmark-dir", type=Path, default=Path("benchmark"))
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ids", type=Path, help="CSV of question IDs, for example quick100_ids.csv")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("auto", "fp16", "bf16", "fp32"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    add_model_arguments(parser)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Generation budget and sample limit must be positive")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    questions = read_indexed(args.benchmark_dir / f"{args.split}_questions.jsonl")
    selected = select_ids(questions, args.ids, args.limit)
    if not selected:
        parser.error("No questions selected")
    system_text = (args.benchmark_dir / "system_prompt.txt").read_text(encoding="utf-8-sig").strip()
    user_format = (args.benchmark_dir / "user_message_format.txt").read_text(encoding="utf-8-sig").rstrip("\n")
    write_jsonl(args.output, predict_rows(args, selected, questions, system_text, user_format))
    print(f"Wrote {len(selected)} predictions to {args.output}")


if __name__ == "__main__":
    main()
