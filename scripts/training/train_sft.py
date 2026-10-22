"""Production LoRA SFT with native full-trajectory assistant-only Qwen3 supervision.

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

from scripts.training.preprocessing.qwen3_trajectory import encode_trajectory_assistant_only
from scripts.selection.common import load_candidates, validate_selected_ids
from scripts.training.preprocessing.tau2_tools import tools_for_areal_row


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class SelectedTrajectories(Dataset):
    def __init__(self, path, ids_path, tokenizer, *, inject_tau2_tool_schemas=True,
                 max_sequence_tokens=32768):
        selected = validate_selected_ids(ids_path.read_text().splitlines(),
                                         load_candidates(path, ("Airline", "Retail")))
        if not selected:
            raise ValueError("Empty selected trajectory dataset")
        wanted, found = set(selected), {}
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                sid = row["metadata"]["source_dialog_id"]
                if sid in wanted:
                    if sid in found:
                        raise ValueError(f"Duplicate canonical trajectory: {sid}")
                    found[sid] = row
        if set(found) != wanted:
            raise ValueError("Selected trajectory IDs are absent from the canonical pool")
        self.items, self.metadata = [], []
        for sid in selected:
            row = found[sid]
            if any("reasoning" in message for message in row["messages"]):
                raise ValueError(f"{sid}: expected observable-only processed trajectory; rebuild preprocessing")
            tools = tools_for_areal_row(row) if inject_tau2_tool_schemas else None
            encoded = encode_trajectory_assistant_only(
                tokenizer, row["messages"], tools=tools, max_sequence_tokens=max_sequence_tokens,
            )
            encoded["trajectory_index"] = len(self.items)
            self.items.append(encoded)
            self.metadata.append(row["metadata"])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class TrajectoryCollator:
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
        batch["trajectory_indices"] = [x["trajectory_index"] for x in items]
        return batch


class MeasuredTrainer(Trainer):
    trajectories_processed = 0
    supervised_tokens_processed = 0
    current_batch = None

    def training_step(self, model, inputs, num_items_in_batch=None):
        indices = inputs.pop("trajectory_indices")
        self.current_batch = {"trajectory_indices": indices,
                              "sequence_lengths": inputs["attention_mask"].sum(dim=1).tolist(),
                              "padded_length": inputs["input_ids"].shape[1]}
        # Counters track completed micro-batches only.
        trajectories = inputs["input_ids"].shape[0]
        supervised = int((inputs["labels"][..., 1:] != -100).sum().item())
        result = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
        self.trajectories_processed += trajectories
        self.supervised_tokens_processed += supervised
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
        counters = torch.tensor([t.trajectories_processed, t.supervised_tokens_processed],
                                device=t.accelerator.device, dtype=torch.long)
        counters = t.accelerator.reduce(counters, reduction="sum").tolist()
        free, total = torch.cuda.mem_get_info()
        self.pending = {
            "optimizer_step": state.global_step,
            "seconds_per_optimizer_step": now - self.last_end,
            "trajectories_processed": counters[0], "supervised_tokens_processed": counters[1],
            "gpu_allocated_bytes": torch.cuda.memory_allocated(),
            "gpu_reserved_bytes": torch.cuda.memory_reserved(),
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "gpu_free_bytes": free, "gpu_total_bytes": total,
            "elapsed_wall_seconds": now - PROCESS_START,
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
    parser.add_argument("--ids", type=Path, required=True)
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

        use_liger_kernel=cfg["runtime"].get("use_liger_kernel", False),
        liger_kernel_config=cfg["runtime"].get("liger_kernel_config"),

        logging_strategy="steps", logging_steps=cfg["runtime"]["logging_steps"],
        logging_nan_inf_filter=False, save_steps=cfg["runtime"]["save_steps"],
        remove_unused_columns=False, report_to="none", disable_tqdm=True,
        seed=args.seed, data_seed=args.seed,
    )
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The frozen recipe requires CUDA with BF16 support")
    if (cfg["model"].get("representation") != "native_qwen3_observable_trajectory" or
            cfg["model"].get("loss_masking") != "assistant_only" or
            cfg["model"].get("max_sequence_tokens") != 32768 or
            cfg["model"].get("inject_tau2_tool_schemas") is not True):
        raise ValueError("Require observable trajectories, assistant-only loss, official tools and 32768 tokens")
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
    renderer_hash = digest(ROOT / "scripts/training/preprocessing/qwen3_trajectory.py")
    ids_hash = digest(args.ids)
    config_hash = digest(args.config)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model"]["name"], revision=cfg["model"]["revision"],
        cache_dir=ROOT / ".cache/huggingface/hub", local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        raise ValueError("Native tokenizer must define a padding token")
    dataset = SelectedTrajectories(
        args.data, args.ids, tokenizer,
        inject_tau2_tool_schemas=cfg["model"].get("inject_tau2_tool_schemas", False),
        max_sequence_tokens=cfg["model"]["max_sequence_tokens"],
    )
    trajectories = len(dataset)
    lengths = sorted(len(item["input_ids"]) for item in dataset.items)
    supervised_tokens = sum(sum(label != -100 for label in item["labels"][1:]) for item in dataset.items)
    print("DATA " + json.dumps({"trajectories": trajectories,
        "domains": dict(Counter(m["source_dialog_id"].split("_dialog_")[0] for m in dataset.metadata)),
        "min_sequence_tokens": min(len(x["input_ids"]) for x in dataset.items),
        "max_sequence_tokens": max(len(x["input_ids"]) for x in dataset.items),
        "median_sequence_tokens": statistics.median(lengths),
        "p90_sequence_tokens": lengths[min(len(lengths)-1, int((len(lengths)-1)*0.9))],
        "supervised_tokens_total": supervised_tokens,
        "source_sha256": source_hash, "ids_sha256": ids_hash}), flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["name"], revision=cfg["model"]["revision"],
        cache_dir=ROOT / ".cache/huggingface/hub", local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation=cfg["model"]["attn_implementation"],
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
                             data_collator=TrajectoryCollator(tokenizer), callbacks=callbacks)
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
        "seed": args.seed, "trajectories": trajectories,
        "supervised_tokens_total": supervised_tokens,
        "micro_batches_per_epoch": len(dataloader), "optimizer_steps_per_epoch": steps_per_epoch,
        "total_optimizer_steps": total_steps, "warmup_optimizer_steps": warmup_steps,
        "effective_batch_size": effective_batch, "lora_matches": matches,
        "source_sha256_before": source_hash, "renderer_sha256_before": renderer_hash,
        "ids": str(args.ids.resolve()), "ids_sha256_before": ids_hash, "config_sha256_before": config_hash,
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
        if (hash_after != source_hash or digest(args.ids) != ids_hash or digest(args.config) != config_hash or
                digest(ROOT / "scripts/training/preprocessing/qwen3_trajectory.py") != renderer_hash):
            raise AssertionError("Canonical data, selected IDs, config, or trajectory renderer changed")
        stable = [r["seconds_per_optimizer_step"] for r in logger.records
                  if r["optimizer_step"] > max(3, warmup_steps)][-20:]
        mean = statistics.mean(stable) if stable else None
        batch = trainer.current_batch
        if batch:
            batch = {**batch, "metadata": [dataset.metadata[i] for i in batch["trajectory_indices"]]}
        summary = {"status": status, "error": error, "completed_optimizer_steps": trainer.state.global_step,
            "completed_micro_batch_trajectories": trainer.trajectories_processed,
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
