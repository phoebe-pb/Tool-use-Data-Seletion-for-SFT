"""Production LoRA SFT with audited target-only Qwen3 supervision.

Optional --timing-steps stops through a callback; the full epoch/LR schedule stays intact.
"""

import argparse
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PROCESS_START = time.monotonic()

import torch
import yaml
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed

from scripts.training.preprocessing.qwen3_target_masking import encode_target_only
from scripts.training.preprocessing.tau2_tools import tools_for_areal_row


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class SelectedRows(Dataset):
    def __init__(self, path, tokenizer, *, inject_tau2_tool_schemas=False,
                 include_historical_reasoning=False):
        self.items, self.metadata = [], []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                tools = tools_for_areal_row(row) if inject_tau2_tool_schemas else None
                encoded, _ = encode_target_only(
                    tokenizer, row, tools=tools, include_historical_reasoning=include_historical_reasoning,
                )
                encoded["row_index"] = len(self.items)
                self.items.append(encoded)
                self.metadata.append(row["metadata"])
        if not self.items:
            raise ValueError("Empty selected SFT dataset")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class TargetOnlyCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, items):
        batch = self.tokenizer.pad(
            [{"input_ids": x["input_ids"], "attention_mask": x["attention_mask"]} for x in items],
            padding=True, return_tensors="pt",
        )
        width = batch["input_ids"].shape[1]
        labels = []
        for x in items:
            padding = [-100] * (width - len(x["labels"]))
            labels.append(x["labels"] + padding if self.tokenizer.padding_side == "right"
                          else padding + x["labels"])
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        batch["row_indices"] = [x["row_index"] for x in items]
        return batch


class MeasuredTrainer(Trainer):
    examples_processed = 0
    supervised_tokens_processed = 0
    current_batch = None
    finite_loss = True
    last_loss = None

    def training_step(self, model, inputs, num_items_in_batch=None):
        indices = inputs.pop("row_indices")
        self.current_batch = {"row_indices": indices,
                              "sequence_lengths": inputs["attention_mask"].sum(dim=1).tolist(),
                              "padded_length": inputs["input_ids"].shape[1]}
        # Counters track completed micro-batches only.
        examples = inputs["input_ids"].shape[0]
        supervised = int((inputs["labels"][:, 1:] != -100).sum().item())
        result = super().training_step(model, inputs, num_items_in_batch)
        self.examples_processed += examples
        self.supervised_tokens_processed += supervised
        return result

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        result = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        loss = result[0] if return_outputs else result
        self.last_loss = float(loss.detach().item())
        self.finite_loss = bool(torch.isfinite(loss.detach()).all().item())
        if not self.finite_loss:
            raise FloatingPointError("Non-finite training loss; stopping without recipe changes")
        return result


class AdapterSaveCallback(TrainerCallback):
    def __init__(self, publisher):
        self.publisher = publisher

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self.publisher.save(
                Path(args.output_dir) / f"checkpoint-{state.global_step}", step=state.global_step,
            )


class TimingLog(TrainerCallback):
    def __init__(self, output, timing_steps):
        self.output, self.timing_steps = output, timing_steps
        self.records = []
        self.last_end = None
        self.trainer = None

    def on_train_begin(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.last_end = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        now = time.monotonic()
        t = self.trainer
        counters = torch.tensor([t.examples_processed, t.supervised_tokens_processed],
                                device=t.accelerator.device, dtype=torch.long)
        counters = t.accelerator.reduce(counters, reduction="sum").tolist()
        free, total = torch.cuda.mem_get_info()
        self.pending = {
            "optimizer_step": state.global_step,
            "seconds_per_optimizer_step": now - self.last_end,
            "examples_processed": counters[0], "supervised_tokens_processed": counters[1],
            "gpu_allocated_bytes": torch.cuda.memory_allocated(),
            "gpu_reserved_bytes": torch.cuda.memory_reserved(),
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "gpu_free_bytes": free, "gpu_total_bytes": total,
            "elapsed_wall_seconds": now - PROCESS_START,
            "finite_loss": t.finite_loss,
        }
        self.last_end = now
        if self.timing_steps and state.global_step >= self.timing_steps:
            control.should_training_stop = True

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs or not hasattr(self, "pending"):
            return
        record = {**self.pending, "loss": logs["loss"],
                  "learning_rate": logs.get("learning_rate"), "epoch": logs.get("epoch")}
        self.records.append(record)
        if state.is_world_process_zero:
            with (self.output / "optimizer_steps.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print("OPTIMIZER_STEP " + json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--timing-steps", type=int)
    parser.add_argument("--adapter-publish-dir", type=Path,
                        help="Copy only adapter files here after each save and at completion; must be under checkpoints/")
    parser.add_argument("--push-adapters", action="store_true",
                        help="Commit and push only the copied adapter files to origin using Git LFS")
    args = parser.parse_args()
    if args.push_adapters and not args.adapter_publish_dir:
        parser.error("--push-adapters requires --adapter-publish-dir")
    output = args.output_dir.resolve()
    if output == args.data.resolve().parent or ROOT / "data" in output.parents:
        raise ValueError("Training output must be separate from source data")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh output directory to preserve previous results")
    output.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(args.config.read_text())
    recipe = cfg["training"].copy()
    ratio = recipe.pop("warmup_ratio")
    # Transformers 5.19 expresses warmup ratios as fractional warmup_steps.
    warmup_key = "warmup_ratio" if "warmup_ratio" in inspect.signature(TrainingArguments).parameters else "warmup_steps"
    train_args = TrainingArguments(
        output_dir=str(output), **recipe, **{warmup_key: ratio},
        gradient_checkpointing=cfg["runtime"]["gradient_checkpointing"],
        auto_find_batch_size=cfg["runtime"]["auto_find_batch_size"],
        logging_strategy="steps", logging_steps=cfg["runtime"]["logging_steps"],
        logging_nan_inf_filter=False, save_steps=cfg["runtime"]["save_steps"],
        remove_unused_columns=False, report_to="none", disable_tqdm=True,
        seed=args.seed, data_seed=args.seed,
    )
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The frozen recipe requires CUDA with BF16 support")
    if cfg["model"].get("inject_tool_schemas", False):
        raise ValueError("Use model.inject_tau2_tool_schemas for official Airline/Retail schemas")
    if cfg["runtime"]["truncation"] or cfg["runtime"]["packing"]:
        raise ValueError("This audited production pipeline does not truncate or pack")
    publisher = None
    if args.adapter_publish_dir:
        from scripts.training.adapter_checkpoints import AdapterCheckpoints

        if train_args.world_size != 1:
            raise ValueError("Adapter publishing currently supports single-process training")
        publisher = AdapterCheckpoints(ROOT, args.adapter_publish_dir, push=args.push_adapters)
    set_seed(args.seed)
    source_hash = digest(args.data)
    adapter_hash = digest(ROOT / "scripts/training/preprocessing/qwen3_adapter.py")
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model"]["name"], revision=cfg["model"]["revision"],
        cache_dir=ROOT / ".cache/huggingface/hub", local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        raise ValueError("Native tokenizer must define a padding token")
    dataset = SelectedRows(
        args.data, tokenizer,
        inject_tau2_tool_schemas=cfg["model"].get("inject_tau2_tool_schemas", False),
        include_historical_reasoning=cfg["model"].get("include_historical_reasoning", False),
    )
    trajectories = len({m["source_dialog_id"] for m in dataset.metadata})
    print("DATA " + json.dumps({"rows": len(dataset), "trajectories": trajectories,
        "domains": dict(Counter(m["source_dialog_id"].split("_dialog_")[0] for m in dataset.metadata)),
        "min_sequence_tokens": min(len(x["input_ids"]) for x in dataset.items),
        "max_sequence_tokens": max(len(x["input_ids"]) for x in dataset.items),
        "source_sha256": source_hash}), flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["name"], revision=cfg["model"]["revision"],
        cache_dir=ROOT / ".cache/huggingface/hub", local_files_only=True,
        dtype=torch.bfloat16,
    )
    matches = {name: sum(module_name.endswith("." + name) and isinstance(module, torch.nn.Linear)
                        for module_name, module in model.named_modules())
               for name in cfg["lora"]["target_modules"]}
    if not all(matches.values()):
        raise AssertionError(f"Missing LoRA target modules: {matches}")
    model = get_peft_model(model, LoraConfig(**cfg["lora"]))
    if any(p.requires_grad and "lora_" not in name for name, p in model.named_parameters()):
        raise AssertionError("Unexpected trainable base-model weights")
    logger = TimingLog(output, args.timing_steps)
    callbacks = [logger] + ([AdapterSaveCallback(publisher)] if publisher else [])
    trainer = MeasuredTrainer(model=model, args=train_args, train_dataset=dataset,
                             data_collator=TargetOnlyCollator(tokenizer), callbacks=callbacks)
    logger.trainer = trainer
    dataloader = trainer.get_train_dataloader()
    effective_batch = train_args.per_device_train_batch_size * train_args.gradient_accumulation_steps * train_args.world_size
    values = trainer.set_initial_training_values(train_args, dataloader)
    steps_per_epoch, total_steps = values[1], values[-1]
    warmup_steps = train_args.get_warmup_steps(total_steps)
    if args.timing_steps is not None and args.timing_steps <= max(3, warmup_steps):
        raise ValueError("Timing run must extend beyond startup and scheduler warmup")
    preflight = {
        "config": str(args.config.resolve()), "data": str(args.data.resolve()),
        "environment": sys.prefix, "python": sys.version, "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "gpu_count": torch.cuda.device_count(), "world_size": train_args.world_size,
        "seed": args.seed, "sft_rows": len(dataset), "trajectories": trajectories,
        "micro_batches_per_epoch": len(dataloader), "optimizer_steps_per_epoch": steps_per_epoch,
        "total_optimizer_steps": total_steps, "warmup_optimizer_steps": warmup_steps,
        "effective_batch_size": effective_batch, "lora_matches": matches,
        "source_sha256_before": source_hash, "adapter_sha256_before": adapter_hash,
        "frozen_config": cfg, "max_steps": train_args.max_steps,
        "timing_callback_stop_after": args.timing_steps,
        "adapter_publish_dir": str(publisher.destination) if publisher else None,
        "push_adapters": args.push_adapters,
    }
    if trainer.is_world_process_zero():
        (output / "run_config.json").write_text(json.dumps(preflight, indent=2) + "\n")
        print("PREFLIGHT " + json.dumps(preflight), flush=True)
    status, error = "completed", None
    try:
        trainer.train()
        if args.timing_steps:
            status = "timing_stopped"
        else:
            trainer.save_model()
            tokenizer.save_pretrained(output)
            if publisher:
                publisher.save(output, step=trainer.state.global_step, final=True)
    except torch.cuda.OutOfMemoryError as exc:
        status, error = "cuda_oom", str(exc)
        print("CUDA_OOM " + json.dumps({"error": error,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "batch": trainer.current_batch}), flush=True)
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception as exc:
        status, error = "failed", str(exc)
        raise
    finally:
        hash_after = digest(args.data)
        if hash_after != source_hash or digest(ROOT / "scripts/training/preprocessing/qwen3_adapter.py") != adapter_hash:
            raise AssertionError("Source data or adapter changed")
        stable = [r["seconds_per_optimizer_step"] for r in logger.records
                  if r["optimizer_step"] > max(3, warmup_steps)][-20:]
        mean = statistics.mean(stable) if stable else None
        batch = trainer.current_batch
        if batch:
            batch = {**batch, "metadata": [dataset.metadata[i] for i in batch["row_indices"]]}
        summary = {"status": status, "error": error, "completed_optimizer_steps": trainer.state.global_step,
            "finite_loss": trainer.finite_loss if trainer.last_loss is not None else None,
            "last_loss": trainer.last_loss,
            "completed_micro_batch_examples": trainer.examples_processed,
            "stable_steps_measured": len(stable), "excluded_initial_steps": max(3, warmup_steps),
            "mean_seconds_per_optimizer_step": mean,
            "median_seconds_per_optimizer_step": statistics.median(stable) if stable else None,
            "estimated_seconds_per_epoch": mean * steps_per_epoch if stable else None,
            "estimated_seconds_all_epochs": mean * total_steps if stable else None,
            "estimate_note": "Approximate; sequence lengths and final accumulation groups vary. Startup excluded.",
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "elapsed_wall_seconds": time.monotonic() - PROCESS_START,
            "source_sha256_after": hash_after, "source_unchanged": hash_after == source_hash,
            "last_batch": batch}
        if trainer.is_world_process_zero():
            (output / "timing_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print("SUMMARY " + json.dumps(summary), flush=True)
    return 0 if status in ("completed", "timing_stopped") else 2


if __name__ == "__main__":
    raise SystemExit(main())
