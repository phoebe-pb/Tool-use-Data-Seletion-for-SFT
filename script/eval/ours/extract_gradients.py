"""Resumable per-trajectory gradients at one untrained, immutable LoRA state.

No optimizer, scheduler, Trainer, or trained checkpoint is used. The production
encoder, tool registries, model revision, LoRA recipe, and causal-LM loss are
reused. CountSketch is a diagnostic representation, never a selection input.
"""

import argparse
from contextlib import nullcontext
import fcntl
from functools import wraps
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import time

# Set before importing torch/NumPy. CUDA and FlashAttention backward are fixed.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from script.eval.ours import metrics as m
from scripts.selection import common
from scripts.training.preprocessing.qwen3_trajectory import encode_trajectory_assistant_only
from scripts.training.preprocessing.tau2_tools import tools_for_areal_row

DIMENSION = 16384
SEEDS = (0, 1)
CHUNK_SIZE = 262144


def splitmix64(coordinates):
    with np.errstate(over="ignore"):
        value = np.asarray(coordinates, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return value ^ (value >> np.uint64(31))


class CountSketch:
    """Streaming signed hashing with independent bucket/sign streams per seed.

    Cached mappings cost three bytes per coordinate per seed, rather than a
    coordinates-by-dimension projection matrix. Only nonzero chunks need maps.
    Accumulation is float64 in canonical parameter/chunk order on CPU.
    """

    def __init__(self, dimension=DIMENSION, seeds=SEEDS, chunk_size=CHUNK_SIZE):
        m.require(type(dimension) is int and 0 < dimension <= 65536 and bool(seeds)
                  and len(set(seeds)) == len(seeds) and chunk_size > 0
                  and all(type(seed) is int and 0 <= seed < 2**32 for seed in seeds), "Invalid sketch configuration")
        self.dimension, self.seeds, self.chunk_size = dimension, tuple(seeds), chunk_size
        self.maps = {}

    def mapping(self, offset, size, seed):
        key = (offset, size, seed)
        if key not in self.maps:
            coordinates = np.arange(offset, offset + size, dtype=np.uint64)
            salt = np.uint64((seed * 0xD6E8FEB86659FD93) & ((1 << 64) - 1))
            buckets = (splitmix64(coordinates ^ salt) % np.uint64(self.dimension)).astype(np.uint16)
            signs = (2 * (splitmix64(coordinates ^ salt ^ np.uint64(0xA0761D6478BD642F)) >> np.uint64(63)).astype(np.int8) - 1)
            self.maps[key] = buckets, signs
        return self.maps[key]

    def add(self, sketches, values, offset):
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        m.require(np.isfinite(values).all(), "Nonfinite LoRA gradient")
        if not np.any(values):
            return
        for index, seed in enumerate(self.seeds):
            buckets, signs = self.mapping(offset, len(values), seed)
            sketches[index] += np.bincount(buckets, weights=values * signs, minlength=self.dimension)

    def project(self, named_parameters):
        sketches = np.zeros((len(self.seeds), self.dimension), dtype=np.float64)
        offset, squared_norm = 0, 0.0
        for _, parameter in sorted(named_parameters):
            m.require(parameter.grad is not None, "Missing trainable LoRA gradient")
            flat = parameter.grad.detach().reshape(-1)
            for start in range(0, flat.numel(), self.chunk_size):
                values = flat[start:start + self.chunk_size].float().cpu().numpy().astype(np.float64)
                squared_norm += float(values @ values)
                self.add(sketches, values, offset + start)
            offset += flat.numel()
        return sketches, float(np.sqrt(squared_norm))


def trainable_parameters(model):
    parameters = sorted((name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad)
    m.require(bool(parameters) and all("lora_" in name for name, _ in parameters), "Require only actual LoRA trainable parameters")
    return parameters


def parameter_hash(parameters):
    import torch
    digest = hashlib.sha256()
    for name, parameter in sorted(parameters):
        digest.update(m.json_bytes({"name": name, "shape": list(parameter.shape), "dtype": str(parameter.dtype)}))
        # Byte view also works for BF16 (NumPy itself has no BF16 dtype).
        digest.update(parameter.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def encode_row(tokenizer, row, maximum=32768):
    m.require(not any("reasoning" in message for message in row["messages"]), "Expected canonical observable trajectory")
    return encode_trajectory_assistant_only(tokenizer, row["messages"], tools=tools_for_areal_row(row),
                                           max_sequence_tokens=maximum)


def extract_one(model, encoded, projector, *, device="cpu", production=False, offload=False):
    import torch
    model.eval()
    model.zero_grad(set_to_none=True)
    parameters = trainable_parameters(model)
    inputs = {key: torch.tensor([value], device=device, dtype=torch.long) for key, value in encoded.items()}
    supervised = sum(label != -100 for label in encoded["labels"][1:])
    m.require(supervised > 0, "No supervised assistant targets after causal shift")
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if production else nullcontext()
    saved = torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else nullcontext()
    try:
        with autocast, saved:
            # Production's Liger causal-LM loss, explicitly fused also in eval.
            # skip_logits does not change the assistant-token mean objective.
            kwargs = {"use_cache": False, "skip_logits": True} if production else {}
            loss = model(**inputs, **kwargs).loss
        m.require(loss.ndim == 0 and torch.isfinite(loss).item(), "Invalid trajectory loss")
        loss.backward()
        sketches, exact_norm = projector.project(parameters)
        return {"sequence_tokens": len(encoded["input_ids"]), "supervised_tokens": supervised,
                "loss": float(loss.detach()), "full_gradient_l2_norm": exact_norm,
                "sketch_l2_norms": [float(np.linalg.norm(sketch)) for sketch in sketches]}, sketches
    finally:
        model.zero_grad(set_to_none=True)


def checkpoint_eval_layers(model):
    """Non-reentrant checkpointing while every module remains in eval mode."""
    from torch.utils.checkpoint import checkpoint
    for layer in model.get_base_model().model.layers:
        original = layer.forward

        def wrap(forward):
            @wraps(forward)
            def checked(*args, **kwargs):
                return checkpoint(forward, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)
            return checked

        layer.forward = wrap(original)


def save_array(path, array):
    import io
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    common._atomic_write(Path(path), [stream.getvalue()])


def read_completed(directory, rows, initial_hash, reference_hash):
    """Validate commit markers before skipping any encoding or differentiation."""
    completed = []
    for sid in sorted(rows):
        meta_path, array_path = directory / f"{sid}.json", directory / f"{sid}.npy"
        if not meta_path.exists():
            continue
        record = json.loads(meta_path.read_text())
        m.require(record["source_dialog_id"] == sid and record["domain"] == rows[sid]["metadata"]["domain"]
                  and record["initial_lora_sha256"] == initial_hash and record["reference_sha256"] == reference_hash
                  and record["projection_seeds"] == list(SEEDS) and record["projection_dimension"] == DIMENSION
                  and array_path.is_file() and record["sketch_sha256"] == common.digest(array_path),
                  f"Corrupt resumed row: {sid}")
        sketches = np.load(array_path, allow_pickle=False)
        m.require(sketches.shape == (len(SEEDS), DIMENSION) and sketches.dtype == np.float64
                  and np.isfinite(sketches).all(), "Invalid resumed sketch")
        m.require(np.allclose(np.linalg.norm(sketches, axis=1), record["sketch_l2_norms"], rtol=1e-12, atol=1e-12),
                  "Resumed sketch norm mismatch")
        completed.append(record)
    return completed


def model_sources(config):
    snapshot = (m.ROOT / ".cache/huggingface/hub" /
                ("models--" + config["model"]["name"].replace("/", "--")) /
                "snapshots" / config["model"]["revision"])
    m.require(snapshot.is_dir(), f"Missing pinned model snapshot: {snapshot}")
    # Keep snapshot paths (not machine-dependent blob symlink targets) in metadata.
    return [dict(path=str(path.relative_to(m.ROOT)), sha256=common.digest(path))
            for path in sorted(snapshot.iterdir()) if path.is_file()]


def load_reference(config):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from peft import LoraConfig, get_peft_model
    from liger_kernel.transformers import apply_liger_kernel_to_qwen3
    m.require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Require BF16 CUDA GPU")
    m.require(config["model"]["representation"] == "native_qwen3_observable_trajectory"
              and config["model"]["loss_masking"] == "assistant_only"
              and config["model"]["inject_tau2_tool_schemas"] is True
              and config["model"]["max_sequence_tokens"] == 32768
              and not config["runtime"]["truncation"] and not config["runtime"]["packing"], "Production recipe changed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    set_seed(0)
    apply_liger_kernel_to_qwen3(**config["runtime"]["liger_kernel_config"])
    kwargs = {"revision": config["model"]["revision"], "cache_dir": m.ROOT / ".cache/huggingface/hub",
              "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["name"], **kwargs)
    model = AutoModelForCausalLM.from_pretrained(config["model"]["name"], **kwargs,
                dtype=torch.bfloat16, attn_implementation=config["model"]["attn_implementation"])
    matches = {name: sum(module_name.endswith("." + name) and isinstance(module, torch.nn.Linear)
                        for module_name, module in model.named_modules()) for name in config["lora"]["target_modules"]}
    m.require(all(matches.values()), f"Missing LoRA targets: {matches}")
    model = get_peft_model(model, LoraConfig(**config["lora"])).to("cuda")
    checkpoint_eval_layers(model)
    model.eval()
    m.require(not any(module.training for module in model.modules()), "Dropout must be disabled")
    return model, tokenizer


def run(cache=m.GRADIENT_CACHE, data=m.DATA, config_path=m.CONFIG, limit=None):
    import torch
    import yaml
    m.require(limit is None or limit >= 0, "Extraction limit cannot be negative")
    cache, data, config_path = Path(cache).resolve(), Path(data).resolve(), Path(config_path).resolve()
    frozen = m.records(m.frozen_files() + [data, config_path])
    m.guard_output(cache, frozen)
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = yaml.safe_load(config_path.read_text())
        candidate_ids = common.load_candidates(data, m.DOMAINS)
        wanted = {sid for ids in candidate_ids.values() for sid in ids}
        rows = {}
        for line in data.read_text().splitlines():
            row = json.loads(line)
            sid = row["metadata"]["source_dialog_id"]
            if sid in wanted:
                m.require(sid not in rows, f"Duplicate trajectory: {sid}")
                rows[sid] = row
        m.require(set(rows) == wanted, "Canonical candidate pool incomplete")
        sources = m.records([data, config_path, m.ROOT / "requirements-train.txt",
                    m.ROOT / "scripts/training/train_sft.py", Path(__file__), Path(m.__file__),
                    m.ROOT / "scripts/training/preprocessing/qwen3_trajectory.py",
                    m.ROOT / "scripts/training/preprocessing/tau2_tools.py"])
        state = {"version": 1, "reference_seed": 0, "model": config["model"], "lora": config["lora"],
                 "projection": {"algorithm": "CountSketch splitmix64 bucket and independent sign streams",
                                "dimension": DIMENSION, "seeds": list(SEEDS), "chunk_size": CHUNK_SIZE,
                                "accumulation": "float64 CPU; parameter name then coordinate order"},
                 "sources": sources, "model_sources": model_sources(config),
                 "tau2_checkout": __import__("scripts.training.preprocessing.tau2_tools", fromlist=["COMMIT"]).COMMIT,
                 "tool_schemas_sha256": {domain: m.sha256_bytes(m.json_bytes(tools_for_areal_row(rows[candidate_ids[domain][0]])))
                                         for domain in m.DOMAINS},
                 "runtime": {name: metadata.version(name) for name in
                    ("torch", "transformers", "peft", "tokenizers", "numpy", "flash-attn", "liger-kernel")},
                 "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                 "evaluation": True, "optimizer": None, "scheduler": None,
                 "processing_order": "pending trajectories longest first, ID tie-break; canonical final publication",
                 "loss": "production Liger causal-LM assistant-token mean; eval skip_logits=True",
                 "activation_memory": "non-reentrant decoder checkpoints with CPU saved-tensor offload"}
        model, tokenizer = load_reference(config)
        parameters = trainable_parameters(model)
        initial_hash = parameter_hash(parameters)
        state["initial_lora_sha256"] = initial_hash
        state["parameter_order"] = [{"name": name, "shape": list(p.shape), "dtype": str(p.dtype)} for name, p in parameters]
        reference_path = cache / "reference.json"
        if reference_path.exists():
            m.require(json.loads(reference_path.read_text()) == state, "Resume reference/input/runtime mismatch; use a fresh cache")
        else:
            m.write_json(reference_path, state)
        projector = CountSketch()
        directory = cache / "rows"
        directory.mkdir(exist_ok=True)
        reference_hash = common.digest(reference_path)
        completed = read_completed(directory, rows, initial_hash, reference_hash)
        committed = {row["source_dialog_id"] for row in completed}
        # Probe the memory boundary first. Reuse these exact production encodings
        # for backward; completed rows are neither encoded nor differentiated again.
        encodings = {sid: encode_row(tokenizer, rows[sid], config["model"]["max_sequence_tokens"])
                     for sid in sorted(rows) if sid not in committed}
        if encodings:
            lengths = sorted(len(value["input_ids"]) for value in encodings.values())
            print(json.dumps({"preflight_pending": len(encodings), "min_tokens": lengths[0],
                              "max_tokens": lengths[-1], "median_tokens": lengths[len(lengths) // 2]}), flush=True)
        order = sorted(encodings, key=lambda sid: (-len(encodings[sid]["input_ids"]), sid))
        extracted = 0
        try:
            for sid in order:
                if limit is not None and extracted >= limit:
                    break
                meta_path, array_path = directory / f"{sid}.json", directory / f"{sid}.npy"
                started = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                encoded = encodings.pop(sid)
                stats, sketches = extract_one(model, encoded, projector, device="cuda", production=True, offload=True)
                save_array(array_path, sketches)
                record = {"source_dialog_id": sid, "domain": rows[sid]["metadata"]["domain"], **stats,
                          "projection_seeds": list(SEEDS), "projection_dimension": DIMENSION,
                          "initial_lora_sha256": initial_hash, "reference_sha256": reference_hash,
                          "sketch_sha256": common.digest(array_path)}
                m.write_json(meta_path, record)  # Commit marker, after durable sketch publication.
                extracted += 1
                print(json.dumps({"completed": len(completed) + 1, "total": len(rows), **stats, "id": sid,
                                  "seconds": time.monotonic() - started,
                                  "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}), flush=True)
                completed.append(record)
        finally:
            after_hash = parameter_hash(parameters)
            m.require(after_hash == initial_hash, "Reference LoRA parameters changed during extraction")
            m.verify_inputs(frozen + sources + state["model_sources"])
            m.write_json(cache / "state_verification.json", {"before_sha256": initial_hash, "after_sha256": after_hash,
                         "parameters_unchanged": True, "completed_trajectories": len(completed)})
        if len(completed) == len(rows):
            completed.sort(key=lambda row: row["source_dialog_id"])
            common._atomic_write(cache / "trajectories.jsonl", [
                (json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
                for record in completed])
            for index, seed in enumerate(SEEDS):
                # Canonical order, deterministic NPY headers (no ZIP timestamps).
                values = np.stack([np.load(directory / f"{row['source_dialog_id']}.npy", allow_pickle=False)[index]
                                   for row in completed])
                save_array(cache / f"seed{seed}.npy", values)
            m.write_json(cache / "manifest.json", {"version": 1, "stage": "complete", "count": len(completed),
                         "reference": m.records([reference_path])[0],
                         "artifacts": m.records([cache / name for name in
                            ("trajectories.jsonl", "seed0.npy", "seed1.npy", "state_verification.json")])})
        return len(completed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=m.GRADIENT_CACHE)
    parser.add_argument("--data", type=Path, default=m.DATA)
    parser.add_argument("--config", type=Path, default=m.CONFIG)
    parser.add_argument("--limit", type=int, help="Extract at most this many new rows; never publish an incomplete cache")
    args = parser.parse_args()
    run(args.cache_dir, args.data, args.config, args.limit)


if __name__ == "__main__":
    main()
