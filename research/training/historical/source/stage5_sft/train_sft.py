"""Stage 5: response-only QLoRA SFT with strict shared Llama tokenization.

No model is loaded until main() runs. --smoke-test performs five optimizer
steps in a separate directory; these steps are not a full training result.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import re
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.io import OUTPUTS_DIR, load_json
from utils.tokenisation import encode_prompt_completion, tokenizer_fingerprint
from utils.model_loading import load_nf4_model


@dataclass
class SFTConfig:
    model_id: str = "meta-llama/Llama-3.2-1B-Instruct"
    revision: str | None = None
    train_file: str = "dpo_train.json"
    val_file: str = "dpo_val.json"
    output_dir: str = "sft"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list = field(default_factory=lambda: ["q_proj", "v_proj"])
    num_epochs: float = 2
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2e-4
    max_seq_length: int = 4096
    max_prompt_length: int = 1536
    seed: int = 42


CFG = SFTConfig()


def format_sft_example(tokenizer, prompt, chosen, cfg=None):
    cfg = cfg or CFG
    row = encode_prompt_completion(
        tokenizer, prompt, chosen, max_seq_length=cfg.max_seq_length,
        max_prompt_length=cfg.max_prompt_length,
    )
    return {key: row[key] for key in ("input_ids", "attention_mask", "labels")}


def load_split(filename):
    data = load_json(filename)
    if not isinstance(data, list) or not data:
        raise ValueError(f"{filename} must contain a nonempty list of examples.")
    return data


def validate_splits(train, val):
    """Check exact prompts, stable prompt IDs, and scenario groups for leakage."""
    for name, rows in (("train", train), ("val", val)):
        for i, row in enumerate(rows):
            if row.get("split", name) != name:
                raise ValueError(f"{name} row {i} has split={row.get('split')!r}.")
            if row.get("synthetic") is not False:
                raise ValueError(
                    f"{name} row {i} is synthetic or lacks measured-judge provenance. "
                    "Training requires Stage4 real-provider rows explicitly marked synthetic=false."
                )
    for key in ("prompt", "prompt_id", "scenario_group"):
        left = {str(row[key]).strip() for row in train if row.get(key) is not None}
        right = {str(row[key]).strip() for row in val if row.get(key) is not None}
        if left & right:
            raise ValueError(f"Train/validation leakage detected in {key}.")


def build_sft_dataset(examples, tokenizer, split_name, cfg=None):
    from datasets import Dataset
    rows = []
    for i, example in enumerate(examples):
        try:
            rows.append(format_sft_example(tokenizer, example["prompt"], example["chosen"], cfg))
        except Exception as exc:
            raise ValueError(f"{split_name} row {i} ({example.get('prompt_id', 'no id')}): {exc}") from exc
    return Dataset.from_list(rows)


def make_collator(tokenizer):
    import torch
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("A padding token must be set before building the collator.")

    def collate(batch):
        width = max(len(row["input_ids"]) for row in batch)
        result = {key: [] for key in ("input_ids", "attention_mask", "labels")}
        for row in batch:
            n_pad = width - len(row["input_ids"])
            result["input_ids"].append(row["input_ids"] + [pad_id] * n_pad)
            result["attention_mask"].append(row["attention_mask"] + [0] * n_pad)
            result["labels"].append(row["labels"] + [-100] * n_pad)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in result.items()}
    return collate


def check_gpu(torch):
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires the allocated NVIDIA GPU; CUDA is unavailable.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The allocated GPU does not support bfloat16; inspect the allocation first.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one allocated GPU using CUDA_VISIBLE_DEVICES before training.")
    properties = torch.cuda.get_device_properties(0)
    return {
        "name": properties.name, "memory_bytes": properties.total_memory,
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "cuda_runtime": torch.version.cuda,
    }


def prepare_output(name, smoke_test, resume=None):
    output = Path(name)
    if not output.is_absolute():
        output = OUTPUTS_DIR / output
    if smoke_test:
        output = output.with_name(output.name + "_smoke")
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f"{output} is nonempty. Choose a new --output-dir or explicitly resume.")
    if resume and smoke_test:
        raise ValueError("Smoke tests must start fresh; choose a new output directory.")
    if resume:
        checkpoint = Path(resume).resolve()
        if checkpoint.parent != output.resolve() or not checkpoint.is_dir():
            raise ValueError("Resume checkpoint must exist inside this run's output directory.")
        if not (output / "run_manifest.json").is_file():
            raise ValueError("Cannot resume without the original run manifest.")
    output.mkdir(parents=True, exist_ok=True)
    return output.resolve()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def data_digest(rows):
    serialized = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def hash_model_files(directory):
    """Hash saved weights/config/tokenizer files with bounded memory use."""
    directory = Path(directory)
    hashes = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            hashes[path.relative_to(directory).as_posix()] = digest.hexdigest()
    if not any(name.endswith(".safetensors") or name.endswith(".bin") for name in hashes):
        raise ValueError(f"No model weights found in {directory}.")
    return hashes


def validate_model_revision(model_id, revision):
    if not Path(model_id).is_dir() and not re.fullmatch(r"[0-9a-fA-F]{40}", revision or ""):
        raise ValueError("Remote SFT model requires --revision with an immutable 40-character hexadecimal commit.")


def write_manifest(output, cfg, tokenizer, gpu, train, val, smoke_test, **extra):
    libraries = {}
    for name in ("torch", "transformers", "trl", "peft", "accelerate", "datasets", "bitsandbytes"):
        try:
            libraries[name] = version(name)
        except PackageNotFoundError:
            libraries[name] = None
    manifest = {
        "status": "started", "smoke_test": smoke_test, "config": asdict(cfg),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(), "platform": platform.platform(),
        "libraries": libraries, "gpu": gpu, "tokenizer": tokenizer_fingerprint(tokenizer),
        "model_commit": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
        "model_loading_sha256": hashlib.sha256((ROOT / "utils/model_loading.py").read_bytes()).hexdigest(),
        "train_examples": len(train), "val_examples": len(val),
        "train_sha256": data_digest(train), "val_sha256": data_digest(val), **extra,
    }
    previous = output / "run_manifest.json"
    if previous.exists():
        prior = json.loads(previous.read_text(encoding="utf-8"))
        for key in ("config", "train_sha256", "val_sha256", "tokenizer", "smoke_test", "source_model_files", "model_loading_sha256"):
            if prior.get(key) != manifest.get(key):
                raise ValueError(f"Resume rejected: {key} differs from the existing run manifest.")
        return prior
    write_json(previous, manifest)
    return manifest


def merge_adapter(model_path, adapter_dir, merged_dir, tokenizer, revision=None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    # Merge from unquantized weights to avoid quantization error accumulation.
    base = AutoModelForCausalLM.from_pretrained(
        str(model_path), revision=revision, dtype=torch.bfloat16, device_map="cpu", use_safetensors=True,
    )
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    merged.config.use_cache = True
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    return hash_model_files(merged_dir)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--model-id", default=CFG.model_id)
    parser.add_argument("--revision")
    parser.add_argument("--train-file", default=CFG.train_file)
    parser.add_argument("--val-file", default=CFG.val_file)
    parser.add_argument("--output-dir", default=CFG.output_dir)
    parser.add_argument("--max-length", type=int, default=CFG.max_seq_length)
    parser.add_argument("--max-prompt-length", type=int, default=CFG.max_prompt_length)
    parser.add_argument("--epochs", type=float, default=CFG.num_epochs)
    parser.add_argument("--batch-size", type=int, default=CFG.per_device_train_batch_size)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=CFG.gradient_accumulation_steps)
    parser.add_argument("--learning-rate", type=float, default=CFG.learning_rate)
    parser.add_argument("--seed", type=int, default=CFG.seed)
    parser.add_argument("--resume-from-checkpoint")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = SFTConfig(
        model_id=args.model_id, revision=args.revision, train_file=args.train_file,
        val_file=args.val_file, output_dir=args.output_dir, max_seq_length=args.max_length,
        max_prompt_length=args.max_prompt_length, num_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate, seed=args.seed,
    )
    validate_model_revision(cfg.model_id, cfg.revision)
    import torch
    from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    gpu = check_gpu(torch)
    set_seed(cfg.seed)
    train, val = load_split(cfg.train_file), load_split(cfg.val_file)
    validate_splits(train, val)
    if args.smoke_test:
        train, val = train[:10], val[:4]
    output = prepare_output(cfg.output_dir, args.smoke_test, args.resume_from_checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, revision=cfg.revision)
    tokenizer.clean_up_tokenization_spaces = False
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_dataset = build_sft_dataset(train, tokenizer, "train", cfg)
    val_dataset = build_sft_dataset(val, tokenizer, "val", cfg)
    manifest = write_manifest(
        output, cfg, tokenizer, gpu, train, val, args.smoke_test, stage="sft",
        source_model_files=hash_model_files(cfg.model_id) if Path(cfg.model_id).is_dir() else None,
    )
    model = load_nf4_model(cfg.model_id, revision=cfg.revision,
        dtype=torch.bfloat16, device=0, attn_implementation="sdpa")
    resolved_revision = getattr(model.config, "_commit_hash", None)
    if not Path(cfg.model_id).is_dir() and resolved_revision != cfg.revision:
        raise ValueError("Loaded model revision differs from the requested immutable commit.")
    manifest["resolved_model_revision"] = resolved_revision
    manifest["quantization_loader"] = model.rlaif_quantization_loader
    write_json(output / "run_manifest.json", manifest)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules, bias="none", task_type=TaskType.CAUSAL_LM,
    ))
    training_args = TrainingArguments(
        output_dir=str(output), num_train_epochs=cfg.num_epochs,
        max_steps=5 if args.smoke_test else -1,
        per_device_train_batch_size=cfg.per_device_train_batch_size, per_device_eval_batch_size=1,
        gradient_accumulation_steps=1 if args.smoke_test else cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate, warmup_ratio=0 if args.smoke_test else 0.05,
        lr_scheduler_type="cosine", weight_decay=0.01, max_grad_norm=1.0,
        bf16=True, fp16=False, gradient_checkpointing=True, logging_steps=1 if args.smoke_test else 5,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=3,
        load_best_model_at_end=not args.smoke_test, metric_for_best_model="eval_loss",
        greater_is_better=False, report_to="none", seed=cfg.seed, data_seed=cfg.seed,
        remove_unused_columns=False, optim="adamw_torch", dataloader_pin_memory=True,
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=train_dataset, eval_dataset=val_dataset,
        data_collator=make_collator(tokenizer), processing_class=tokenizer,
    )
    started = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    if args.smoke_test and trainer.state.global_step != 5:
        raise RuntimeError("SFT smoke test did not complete exactly five optimizer steps.")
    evaluation = trainer.evaluate()
    metrics = {
        "train": result.metrics, "validation": evaluation,
        "train_and_validation_elapsed_seconds": time.perf_counter() - started,
        "elapsed_scope": "Trainer.train plus final Trainer.evaluate; excludes data/model loading, merge and allocation idle time",
    }
    write_json(output / "metrics.json", metrics)
    adapter_dir = output / "final_adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    manifest.update(status="trained", metrics=metrics)
    write_json(output / "run_manifest.json", manifest)
    if not args.no_merge and not args.smoke_test:
        manifest["merged_model_files"] = merge_adapter(
            cfg.model_id, adapter_dir, output / "final_merged", tokenizer, cfg.revision,
        )
    manifest.update(status="complete", completed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    write_json(output / "run_manifest.json", manifest)
    print(f"SFT {'smoke test' if args.smoke_test else 'training'} complete: {output}")


if __name__ == "__main__":
    main()
