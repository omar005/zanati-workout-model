"""Continue the verified epoch-10 adapter once on unchanged new references."""
import argparse
import gc
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "source")]
from grounding_trial_common_20261113 import APPROVED, CHECKPOINTS, LIMITS, TRAINING, read, require, sha, write


def verify_adapter_tensors(model, directory):
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    expected = load_file(str(Path(directory) / "adapter_model.safetensors"), device="cpu")
    actual = get_peft_model_state_dict(model)
    require(actual.keys() == expected.keys(), "Starting adapter tensor names differ")
    require(all(torch.equal(actual[key].detach().cpu().to(expected[key].dtype), expected[key]) for key in expected),
            "Starting adapter weights differ; never train a fresh or stacked adapter")
    return len(expected)


def training_arguments(output):
    return dict(output_dir=str(output), num_train_epochs=10, max_steps=210,
                per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=3,
                learning_rate=5e-5, warmup_steps=11, lr_scheduler_type="cosine", weight_decay=.01,
                max_grad_norm=1., bf16=True, fp16=False, gradient_checkpointing=True, logging_steps=7,
                eval_strategy="epoch", save_strategy="steps", save_steps=105, save_total_limit=2,
                load_best_model_at_end=False, report_to="none", seed=42, data_seed=42,
                remove_unused_columns=False, optim="adamw_torch", dataloader_pin_memory=True,
                dataloader_drop_last=False, disable_tqdm=True)


def train(packet, output):
    import torch
    from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed
    from peft import PeftModel, prepare_model_for_kbit_training
    from stage5_sft.train_sft import SFTConfig, build_sft_dataset, check_gpu, hash_model_files, make_collator, merge_adapter, write_manifest
    from utils.model_loading import load_nf4_model
    from utils.tokenisation import tokenizer_fingerprint
    torch.set_num_threads(4)
    set_seed(42)
    require(check_gpu(torch)["name"] == "NVIDIA A40", "Approved A40 required")
    require(not output.exists(), "Training output already exists; no training retry")
    for name, expected in packet["adapter_files"].items():
        path = Path(packet["adapter_dir"]) / name
        require(path.is_file() and not path.is_symlink() and sha(path) == expected, "Pinned starting adapter file differs")
    state = read(Path(packet["adapter_dir"]) / "trainer_state.json")
    require(state["global_step"] == 420 and state["epoch"] == 10, "Wrong starting adapter checkpoint")
    config = read(Path(packet["adapter_dir"]) / "adapter_config.json")
    require(config["r"] == 16 and config["lora_alpha"] == 32 and config["lora_dropout"] == .05
            and set(config["target_modules"]) == {"q_proj", "v_proj"} and config["bias"] == "none", "Adapter recipe differs")
    train_rows, val_rows = read(HERE / "train.json"), read(HERE / "val.json")
    require(len(train_rows) == 63 and len(val_rows) == 7 and 63 % 3 == 0, "Data or exact update schedule differs")
    output.mkdir(mode=0o700)
    cfg = SFTConfig(model_id=packet["model_dir"], train_file=str(HERE / "train.json"), val_file=str(HERE / "val.json"),
                    output_dir=str(output), num_epochs=10, per_device_train_batch_size=1, gradient_accumulation_steps=3,
                    learning_rate=5e-5, max_seq_length=2048, max_prompt_length=1504, seed=42)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, local_files_only=True, trust_remote_code=False)
    tokenizer.clean_up_tokenization_spaces = False
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    require(tokenizer_fingerprint(tokenizer)["sha256"] == packet["tokenizer_sha256"], "Official tokenizer differs")
    dataset = build_sft_dataset(train_rows, tokenizer, "train", cfg)
    validation = build_sft_dataset(val_rows, tokenizer, "val", cfg)
    manifest = write_manifest(output, cfg, tokenizer, check_gpu(torch), train_rows, val_rows, False,
        stage="grounding_continuation", source_model_files=hash_model_files(cfg.model_id),
        source_adapter_files=packet["adapter_files"], source_reference_manifest_sha256=packet["reference_manifest_sha256"],
        profile_is_synthetic=True, provider_output_is_actual=True, fresh_optimizer=True,
        source_adapter_step=420, source_adapter_epoch=10)
    model = load_nf4_model(cfg.model_id, dtype=torch.bfloat16, device=0, local_files_only=True)
    model.config.use_cache = False
    manifest["quantization_loader"] = model.rlaif_quantization_loader
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(model, packet["adapter_dir"], is_trainable=True, local_files_only=True)
    matched = verify_adapter_tensors(model, packet["adapter_dir"])
    trainable = [name for name, value in model.named_parameters() if value.requires_grad]
    require(trainable and all("lora_A" in name or "lora_B" in name for name in trainable), "Base weights unexpectedly trainable")
    report = {"status": "training_started_NON_RELEASE", "training_runs": 1, "schedule": TRAINING,
              "source_adapter_epoch": 10, "source_adapter_step": 420, "matched_starting_adapter_tensors": matched,
              "new_optimizer_steps": 0, "trainable_parameter_names": trainable, "checkpoints": {},
              "profile_is_synthetic": True, "provider_output_is_actual": True}
    path = output / "TRAINING_REPORT.json"
    write(path, report)
    started = time.monotonic()
    trainer = None
    try:
        args = TrainingArguments(**training_arguments(output))
        trainer = Trainer(model=model, args=args, train_dataset=dataset, eval_dataset=validation,
                          data_collator=make_collator(tokenizer), processing_class=tokenizer)
        report["before_validation"] = trainer.evaluate()
        require(math.isfinite(report["before_validation"]["eval_loss"]), "Initial validation loss is nonfinite")
        write(path, report)
        report["training_entered"] = True
        write(path, report)
        metrics = trainer.train().metrics
        report["new_optimizer_steps"] = trainer.state.global_step
        require(trainer.state.global_step == 210 and abs(trainer.state.epoch - 10) < 1e-8, "Unexpected number of optimizer steps/epochs")
        evaluations = [x for x in trainer.state.log_history if "eval_loss" in x and x.get("step", 0) > 0]
        require(len(evaluations) == 10 and {x["step"] for x in evaluations} == set(range(21, 211, 21))
                and all(math.isfinite(x["eval_loss"]) for x in evaluations)
                and math.isfinite(metrics["train_loss"]), "Epoch loss observations or values differ")
        report.update(train_metrics=metrics, log_history=trainer.state.log_history)
        manifest.update(status="trained", metrics={"train": metrics, "epoch_validation": evaluations})
        write(path, report)
        del trainer, model
        trainer = None
        gc.collect()
        torch.cuda.empty_cache()
        for role, point in CHECKPOINTS.items():
            checkpoint = output / f"checkpoint-{point['step']}"
            state = read(checkpoint / "trainer_state.json")
            require(state["global_step"] == point["step"] and abs(state["epoch"] - point["epoch"]) < 1e-8, "Checkpoint identity differs")
            merged = output / (role + "_merged")
            files = merge_adapter(cfg.model_id, checkpoint, merged, tokenizer)
            report["checkpoints"][role] = {**point, "adapter_files": hash_model_files(checkpoint),
                                          "merged_dir": str(merged), "merged_files": files}
            write(path, report)
        report["status"] = "training_complete_NON_RELEASE"
        manifest["status"] = "complete"
    except BaseException as error:
        if trainer is not None:
            report["new_optimizer_steps"] = trainer.state.global_step
        report.update(status="stopped_NON_RELEASE", error_type=type(error).__name__, error=str(error)[:500])
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        write(path, report)
        write(output / "run_manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--packet-sha256", required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    approval = read(args.approval)
    require(approval["status"] == APPROVED and approval["packet_sha256"] == args.packet_sha256
            and approval["limits"] == LIMITS, "A new exact training/resource approval is required")
    from grounding_trial_runner_20261113 import load_packet
    packet = load_packet(args.packet, args.packet_sha256)
    require(approval["runner_sha256"] == packet["source_files"]["grounding_trial_runner_20261113.py"], "Runner approval differs")
    train(packet, args.output_dir)


if __name__ == "__main__":
    main()
