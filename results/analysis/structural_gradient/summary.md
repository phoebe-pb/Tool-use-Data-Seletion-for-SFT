# Exp1: Structural–Gradient correlation

No SFT training or downstream evaluation was run. All trajectories use the same untrained LoRA reference state.

Cosine similarity of deterministic projected LoRA gradients, not exact full-gradient cosine.

## Main Exp1: H=2 Spearman

Frozen cumulative WL depths 0–2, raw-count cosine. All within-domain unordered i<j pairs; no IID pairwise p-values. Selected IDs are not used.

| domain | pair_count | H2_main |
| --- | --- | --- |
| Airline | 431985 | 0.161235 |
| Retail | 499500 | 0.169159 |

## Exp1 figure: H=2 similarity bins

Empirical deciles use inverted-CDF cut points. Equal structural values stay in the lower bin; bins can be unequal or empty.

![Airline: H=2 structural similarity versus mean gradient cosine](struct_grad_bins_airline.png)

![Retail: H=2 structural similarity versus mean gradient cosine](struct_grad_bins_retail.png)

| domain | bin | pair_count | mean_structural | mean_gradient | median_gradient |
| --- | --- | --- | --- | --- | --- |
| Airline | 1 | 43214 | 0.090756 | 0.677175 | 0.684528 |
| Airline | 2 | 43186 | 0.286167 | 0.690421 | 0.701620 |
| Airline | 3 | 43222 | 0.387754 | 0.707184 | 0.717328 |
| Airline | 4 | 43178 | 0.441307 | 0.718302 | 0.728948 |
| Airline | 5 | 43194 | 0.479528 | 0.718340 | 0.729590 |
| Airline | 6 | 43206 | 0.511896 | 0.720595 | 0.732259 |
| Airline | 7 | 43642 | 0.543723 | 0.720659 | 0.731280 |
| Airline | 8 | 42809 | 0.577601 | 0.717942 | 0.728063 |
| Airline | 9 | 43188 | 0.619582 | 0.714620 | 0.724068 |
| Airline | 10 | 43146 | 0.717055 | 0.715258 | 0.724297 |
| Retail | 1 | 50347 | 0.289843 | 0.702043 | 0.710256 |
| Retail | 2 | 50963 | 0.360461 | 0.715871 | 0.724795 |
| Retail | 3 | 48551 | 0.391549 | 0.721661 | 0.731470 |
| Retail | 4 | 50278 | 0.414514 | 0.724448 | 0.733860 |
| Retail | 5 | 53158 | 0.435581 | 0.728331 | 0.737929 |
| Retail | 6 | 48153 | 0.454015 | 0.730508 | 0.739566 |
| Retail | 7 | 49173 | 0.473157 | 0.730274 | 0.739045 |
| Retail | 8 | 49457 | 0.494361 | 0.731464 | 0.741888 |
| Retail | 9 | 49476 | 0.522799 | 0.729700 | 0.739647 |
| Retail | 10 | 49944 | 0.612218 | 0.732860 | 0.743400 |

## Appendix A: WL depth robustness

H=1 and H=3 are appendix sensitivity checks; H=2 remains the main setting.

| domain | H1 | H3 |
| --- | --- | --- |
| Airline | 0.164282 | 0.159170 |
| Retail | 0.164597 | 0.170684 |

## Appendix B: Projection implementation check

Pairwise gradient-similarity Spearman between CountSketch projection seeds 0 and 1. This checks implementation stability and does not choose a selector or WL depth.

| domain | seed0_vs_seed1_spearman |
| --- | --- |
| Airline | 0.997383 |
| Retail | 0.995563 |

## Findings

Airline: structural–gradient association at H=2 is positive (Spearman=0.16123542776436706).

Retail: structural–gradient association at H=2 is positive (Spearman=0.16915925424334202).

The association is diagnostic and does not establish downstream gains or causal equivalence. WL depth and projection settings were not chosen using these results.
