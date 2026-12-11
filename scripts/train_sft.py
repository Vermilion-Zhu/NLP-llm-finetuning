import argparse
from itertools import islice
import json
import os
from pathlib import Path
from time import perf_counter

from .common import add_model_arguments, load_tokenizer, model_source, resolve_precision, sha256, write_json
from .prepare_data import read_ids, read_training_rows
from .prompt import IGNORE_INDEX, encode_example, encoding_preview


def encode_split(path, tokenizer, limit, max_length):
    examples = []
    for line, (row, _) in enumerate(islice(read_training_rows(path), limit), 1):
        encoded = encode_example(tokenizer, row)
        length = len(encoded["input_ids"])
        if length > max_length:
            raise ValueError(f"{path}:{line}: {length} tokens exceed max_length={max_length}; increase the cap")
        examples.append(encoded)
    if not examples:
        raise ValueError(f"{path}: no examples selected")
    return examples


def check_data_isolation(train_file, validation_file):
    train_hash, validation_hash = sha256(train_file), sha256(validation_file)
    if train_hash == validation_hash:
        raise ValueError("Training and validation files are identical")
    train_ids, train_indices = read_ids(train_file.with_name(f"{train_file.stem}_ids.csv"))
    val_ids, val_indices = read_ids(validation_file.with_name(f"{validation_file.stem}_ids.csv"))
    if train_ids & val_ids or train_indices & val_indices:
        raise ValueError("Training and validation sources overlap")
    return train_hash, validation_hash


def collate(examples, pad_id):
    import torch

    width = max(len(example["input_ids"]) for example in examples)
    input_ids, attention_mask, labels = [], [], []
    for example in examples:
        length = len(example["input_ids"])
        pad_count = width - length
        input_ids.append(example["input_ids"] + [pad_id] * pad_count)
        attention_mask.append([1] * length + [0] * pad_count)
        labels.append(example["labels"] + [IGNORE_INDEX] * pad_count)
    return {
        "input_ids": torch.tensor(input_ids),
        "attention_mask": torch.tensor(attention_mask),
        "labels": torch.tensor(labels),
    }


def split_metrics(examples):
    return {
        "rows": len(examples),
        "max_tokens": max(len(example["input_ids"]) for example in examples),
        "supervised_tokens_per_pass": sum(
            label != IGNORE_INDEX for example in examples for label in example["labels"]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Run assistant-only LoRA SFT from the course Base checkpoint.")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("train"))
    parser.add_argument("--train-file", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("auto", "fp16", "bf16", "fp32"), default="auto")
    add_model_arguments(parser)
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, set_seed

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("This entry point uses a single process and GPU")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = args.output_dir.resolve()
    info_path = output / "run_config.json"
    if (info_path.exists() or (output / "adapter").exists()) and args.resume_from_checkpoint is None:
        parser.error(f"{output} already contains a run; pass its checkpoint or use a new output directory")
    train_file = args.train_file or args.data_dir / "initial_train.jsonl"
    validation_file = args.data_dir / "validation.jsonl"
    train_hash, validation_hash = check_data_isolation(train_file, validation_file)
    source, options = model_source(args)
    precision = resolve_precision(args.device, args.precision)
    revision = args.revision
    run_info = {
        "model": source,
        "revision": revision,
        "precision": precision,
        "device": args.device,
        "config": config,
        "train_sha256": train_hash,
        "validation_sha256": validation_hash,
    }
    checkpoint = None
    if args.resume_from_checkpoint is not None:
        checkpoint = args.resume_from_checkpoint.resolve()
        checkpoint_report = checkpoint.parent / "run_config.json"
        checkpoint_files = (
            "trainer_state.json", "adapter_config.json", "adapter_model.safetensors",
            "optimizer.pt", "scheduler.pt", "rng_state.pth",
        )
        if not checkpoint_report.is_file() or not all((checkpoint / name).is_file() for name in checkpoint_files):
            parser.error("Resume requires a full checkpoint and its parent run_config.json")
        reports = {checkpoint_report, info_path} if info_path.exists() else {checkpoint_report}
        for report in reports:
            old_run_info = json.loads(report.read_text(encoding="utf-8"))
            if any(old_run_info.get(key) != value for key, value in run_info.items()):
                parser.error(f"Training configuration, data or Base differs from {report}")

    set_seed(config["seed"])
    tokenizer = load_tokenizer(source, options)
    train_examples = encode_split(train_file, tokenizer, config.get("train_limit"), config["max_length"])
    validation_examples = encode_split(validation_file, tokenizer, config.get("validation_limit"), config["max_length"])
    run_info.update(train=split_metrics(train_examples), validation=split_metrics(validation_examples))
    write_json(info_path, run_info)
    write_json(output / "encoding_preview.json", {
        "train": encoding_preview(tokenizer, train_examples[0]),
        "validation": encoding_preview(tokenizer, validation_examples[0]),
    })

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats(0)
    start_time = perf_counter()
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32, **options)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config["lora_rank"],
        lora_alpha=config["lora_alpha"],
        target_modules=config["lora_modules"],
        bias="none",
    ))
    trainable, total = model.get_nb_trainable_parameters()
    training_args = TrainingArguments(
        output_dir=str(output),
        use_cpu=args.device == "cpu",
        fp16=precision == "fp16",
        bf16=precision == "bf16",
        seed=config["seed"],
        data_seed=config["seed"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        gradient_checkpointing=config.get("gradient_checkpointing", False),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=config["learning_rate"],
        max_steps=config.get("max_steps", -1),
        num_train_epochs=config.get("epochs", 2),
        eval_strategy="steps",
        eval_steps=config["eval_steps"],
        save_strategy="steps",
        save_steps=config["eval_steps"],
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=1,
        dataloader_num_workers=0,
        report_to="none",
    )
    if training_args.n_gpu > 1:
        parser.error("Expose one CUDA device with CUDA_VISIBLE_DEVICES=0 before launching")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_examples,
        eval_dataset=validation_examples,
        data_collator=lambda examples: collate(examples, tokenizer.pad_token_id),
        processing_class=tokenizer,
    )
    result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    trainer.save_model(str(output / "adapter"))
    write_json(output / "metrics.json", {
        "train": result.metrics,
        "log_history": trainer.state.log_history,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_loss": trainer.state.best_metric,
        "optimizer_steps": trainer.state.global_step,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_fraction": trainable / total,
        "elapsed_seconds": perf_counter() - start_time,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(0) if args.device == "cuda" else None,
    })
    print(f"Adapter saved to {output / 'adapter'}")


if __name__ == "__main__":
    main()
