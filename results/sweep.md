## Sensitivity of the neural baselines (AF features, illicit F1, mean ± std over 3 seeds)
| Change from paper setup | Model | F1 | Δ vs paper setup | Paper F1 |
|---|---|---|---|---|
| paper configuration | GCN | 0.514 ± 0.031 | +0.000 | 0.628 |
| paper configuration | SkipGCN | 0.561 ± 0.017 | +0.000 | 0.705 |
| paper configuration | MLP | 0.528 ± 0.003 | +0.000 | 0.653 |
| directed edges | GCN | 0.372 ± 0.017 | -0.142 | 0.628 |
| directed edges | SkipGCN | 0.482 ± 0.025 | -0.079 | 0.705 |
| raw features (no z-scoring) | GCN | 0.529 ± 0.026 | +0.015 | 0.628 |
| raw features (no z-scoring) | SkipGCN | 0.547 ± 0.010 | -0.014 | 0.705 |
| raw features (no z-scoring) | MLP | 0.575 ± 0.007 | +0.046 | 0.653 |
| class weighting flipped | GCN | 0.444 ± 0.009 | -0.070 | 0.628 |
| class weighting flipped | SkipGCN | 0.507 ± 0.007 | -0.054 | 0.705 |
| class weighting flipped | MLP | 0.521 ± 0.007 | -0.008 | 0.653 |
| 5x fewer epochs | GCN | 0.467 ± 0.017 | -0.047 | 0.628 |
| 5x fewer epochs | SkipGCN | 0.515 ± 0.022 | -0.046 | 0.705 |
| 5x fewer epochs | MLP | 0.287 ± 0.046 | -0.241 | 0.653 |
| 2x more epochs | GCN | 0.477 ± 0.039 | -0.037 | 0.628 |
| 2x more epochs | SkipGCN | 0.525 ± 0.048 | -0.036 | 0.705 |
| 2x more epochs | MLP | 0.517 ± 0.001 | -0.011 | 0.653 |
| learning rate 1e-2 | GCN | 0.437 ± 0.040 | -0.077 | 0.628 |
| learning rate 1e-2 | SkipGCN | 0.515 ± 0.029 | -0.046 | 0.705 |
| learning rate 1e-2 | MLP | 0.511 ± 0.034 | -0.018 | 0.653 |
| dropout 0.5 | GCN | 0.606 ± 0.027 | +0.092 | 0.628 |
| dropout 0.5 | SkipGCN | 0.635 ± 0.015 | +0.074 | 0.705 |
| dropout 0.5 | MLP | 0.552 ± 0.006 | +0.024 | 0.653 |
| weight decay 5e-4 | GCN | 0.575 ± 0.021 | +0.061 | 0.628 |
| weight decay 5e-4 | SkipGCN | 0.598 ± 0.020 | +0.037 | 0.705 |
| weight decay 5e-4 | MLP | 0.535 ± 0.002 | +0.006 | 0.653 |
| early stopping (val = steps 30-34) | GCN | 0.484 ± 0.032 | -0.030 | 0.628 |
| early stopping (val = steps 30-34) | SkipGCN | 0.541 ± 0.048 | -0.020 | 0.705 |
| early stopping (val = steps 30-34) | MLP | 0.489 ± 0.008 | -0.040 | 0.653 |
