# Structural–Gradient validation

- **Main Exp1**: H=2 structural–gradient Spearman over all within-domain pairs.
- **Exp1 figure**: H=2 similarity deciles versus mean projected-gradient cosine.
- **Appendix robustness**: H=1/H=3 Spearman.
- **Appendix implementation check**: projection-seed stability.

```bash
.venv-sft/bin/python -m script.eval.ours.run_experiments --stage analysis
```

Reuse the complete 1,930-trajectory gradient cache. No selected IDs, rankings,
training, or downstream evaluation are required. Figures require Matplotlib
3.10.7 (with the existing NumPy 1.26.4); `--no-plots` writes tables only.
The runner verifies a byte-identical second analysis, including figures.
