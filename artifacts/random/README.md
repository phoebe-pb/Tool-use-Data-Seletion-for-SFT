# Random LoRA artifacts

Each directory contains one final LoRA adapter trained from a Random-selected subset:

- `5pct_seed0`, `5pct_seed1`, `5pct_seed2`
- `10pct_seed0`, `10pct_seed1`, `10pct_seed2`

All adapters use:

- Base model: `Qwen/Qwen3-8B`
- Base revision: `b968826d9c46dd6066d109eabc6255188de91218`
- Training config: `training/configs/qwen3_8b_lora.yaml`

## Download adapter weights

Adapter weights are tracked with Git LFS.

Download all Random adapters:

```bash
git lfs pull \
  --include="artifacts/random/*/adapter_model.safetensors"
```

## Load an adapter
Load the exact pinned Qwen3-8B base model and tokenizer, then attach the selected LoRA adapter with PEFT.

Example:
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model = "Qwen/Qwen3-8B"
revision = "b968826d9c46dd6066d109eabc6255188de91218"
adapter_path = "artifacts/random/5pct_seed0"

tokenizer = AutoTokenizer.from_pretrained(
    base_model,
    revision=revision,
)

model = AutoModelForCausalLM.from_pretrained(
    base_model,
    revision=revision,
    torch_dtype="auto",
)

model = PeftModel.from_pretrained(
    model,
    adapter_path,
)
```
Per-run metadata, training configuration, logs, and trainer state are stored alongside each adapter for reproducibility.