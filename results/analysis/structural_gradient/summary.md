# Frozen V1 structural validation

No SFT training or downstream evaluation was run.

Structural Coverage@K is a structural mechanism metric; Ours directly optimizes this space.

| domain | budget_percent | Random | NovelSelect | Ours |
| --- | --- | --- | --- | --- |
| Airline | 5 | 0.743412 | 0.715894 | 0.800227 |
| Airline | 10 | 0.778932 | 0.756627 | 0.832084 |
| Retail | 5 | 0.683923 | 0.663792 | 0.763513 |
| Retail | 10 | 0.739817 | 0.699325 | 0.820481 |

## Structural–Gradient Spearman

Cosine similarity of deterministic projected LoRA gradients, not exact full-gradient cosine.

H=2 is the frozen main setting; H=1/H=3 are representation sensitivity only. All within-domain unordered i<j pairs; no IID pairwise p-values.

| domain | H1 | H2_main | H3 |
| --- | --- | --- | --- |
| Airline | 0.164282 | 0.161235 | 0.159170 |
| Retail | 0.164597 | 0.169159 | 0.170684 |

## Held-out gradient-space coverage

Selected trajectories are excluded from the evaluation rows; negative cosine values are retained. Gradients were never used for selection.

| domain | budget_percent | Random | NovelSelect | Ours |
| --- | --- | --- | --- | --- |
| Airline | 5 | 0.786244 | 0.772657 | 0.789672 |
| Airline | 10 | 0.794107 | 0.793116 | 0.796368 |
| Retail | 5 | 0.790650 | 0.791514 | 0.793109 |
| Retail | 10 | 0.797397 | 0.796145 | 0.798006 |

| domain | budget_percent | Ours_minus_Random | Ours_minus_NovelSelect |
| --- | --- | --- | --- |
| Airline | 5 | 0.003428 | 0.017015 |
| Airline | 10 | 0.002261 | 0.003251 |
| Retail | 5 | 0.002459 | 0.001596 |
| Retail | 10 | 0.000609 | 0.001862 |

## Projection stability

| domain | seed0_vs_seed1_spearman |
| --- | --- |
| Airline | 0.997383 |
| Retail | 0.995563 |

## H=2 structural-similarity bins

Empirical deciles use inverted-CDF cut points. Equal structural values stay in the lower bin; bins can be unequal or empty.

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

## Findings

Airline: structural–gradient association at H=2 is positive (Spearman=0.16123542776436706).

Retail: structural–gradient association at H=2 is positive (Spearman=0.16915925424334208).

Airline 5% structural mechanism: Ours exceeds both baselines.

Airline 10% structural mechanism: Ours exceeds both baselines.

Retail 5% structural mechanism: Ours exceeds both baselines.

Retail 10% structural mechanism: Ours exceeds both baselines.

Airline 5% held-out gradient: Ours exceeds both baselines.

Airline 10% held-out gradient: Ours exceeds both baselines.

Retail 5% held-out gradient: Ours exceeds both baselines.

Retail 10% held-out gradient: Ours exceeds both baselines.

Projection stability is diagnostic only. H and selections remain frozen. No naive pairwise p-values, optional subsampling intervals, or additional Random seeds were used.
