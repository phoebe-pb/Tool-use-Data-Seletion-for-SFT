# Validation experiments

- **Structural–Gradient correlation**: frozen WL similarity versus projected LoRA-gradient similarity.
- **Structural Coverage@K**: Random / NovelSelect / Ours structural coverage at 5% and 10%.
- **Gradient-space coverage**: held-out gradient coverage at one shared, untrained reference state.

```bash
.venv-sft/bin/python -m script.eval.ours.run_experiments
```
