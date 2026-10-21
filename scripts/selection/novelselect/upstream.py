"""External adapters for the unmodified NovelSum checkout and SFT runtime."""

import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / "third_party/NovelSum"


def upstream_module(name):
    # Keep script-local imports working without creating caches in third_party.
    sys.path.insert(0, str(UPSTREAM))
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        module = importlib.import_module(name)
    finally:
        sys.dont_write_bytecode = previous
    if Path(module.__file__).resolve().parent != UPSTREAM.resolve():
        raise ValueError(f"Unexpected upstream module: {module.__file__}")
    return module


class TransformersEmbedder:
    """Last-layer mean pooling using the existing SFT PyTorch/Transformers."""

    def __init__(self, model_path, gpu_id, max_length):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(f"cuda:{gpu_id}")
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa",
        ).to(self.device).eval()

    def embed(self, texts):
        import torch
        from tqdm import tqdm

        outputs = []
        with torch.inference_mode():
            for text in tqdm(texts, desc="Embedding trajectories"):
                inputs = self.tokenizer(
                    text, return_tensors="pt", truncation=False, add_special_tokens=False,
                ).to(self.device)
                if inputs["input_ids"].shape[1] > self.max_length:
                    raise ValueError("Canonical trajectory exceeds embedding length limit; rebuild preprocessing")
                hidden = self.model(**inputs, use_cache=False).last_hidden_state
                mask = inputs["attention_mask"].bool().unsqueeze(-1)
                hidden.masked_fill_(~mask, 0)
                pooled = hidden.sum(dim=1, dtype=torch.float32) / mask.sum(dim=1)
                outputs.append(pooled[0].cpu().tolist())
                del hidden, mask, pooled, inputs
        return outputs


def embed_files(paths, model_path, gpu_id, max_length):
    model = TransformersEmbedder(model_path, gpu_id, max_length)
    for source, destination in paths.items():
        embeddings = model.embed(json.loads(Path(source).read_text()))
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(embeddings, allow_nan=False) + "\n")


def run_novelselect(embeddings, *, density_device="cuda", **kwargs):
    """Keep upstream greedy/density code; optionally adapt only index creation."""
    module = upstream_module("novelselect")
    if density_device == "cuda":
        if not hasattr(module.faiss, "StandardGpuResources"):
            raise RuntimeError("GPU density requires GPU-enabled Faiss; alternatively pass --density-device cpu")
        return module.novelselect(embeddings, **kwargs)
    if density_device != "cpu":
        raise ValueError(f"Unknown density device: {density_device}")

    original = module.FaissIndex

    class CpuFaissIndex(original):
        def __init__(self, data, gpu_id):
            self.gpu_id = None
            self.device = module.torch.device("cpu")
            self.data = module.np.unique(data.astype(module.np.float32).reshape(-1, data.shape[-1]), axis=0)
            self.index = module.faiss.IndexFlatL2(self.data.shape[1])
            self.gpu_index = self.index
            self.gpu_index.add(self.data)

    # The selector is sequential. Restore its global even when selection fails.
    module.FaissIndex = CpuFaissIndex
    try:
        return module.novelselect(embeddings, **kwargs)
    finally:
        module.FaissIndex = original
