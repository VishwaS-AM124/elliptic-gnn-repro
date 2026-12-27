# Reproducing "Anti-Money Laundering in Bitcoin" (Weber et al., KDD '19 workshop)

A reproduction of the paper's illicit-transaction classifiers on the Elliptic Bitcoin graph, run over 5 seeds,
plus three extensions (GraphSAGE, GAT, XGBoost), feature ablations, a time-step analysis of the
dark-market shutdown, and a sensitivity sweep that probes why the neural baselines fall short of the paper.

**Short version.** The tree models reproduce, and slightly beat, the paper: random forest reaches illicit
F1 **0.814 ± 0.005** against the reported 0.788. The neural models do not: GCN reaches **0.512 ± 0.022**
against 0.628, and Skip-GCN and the MLP fall about 0.12–0.14 short as well. A sensitivity sweep traces most of
that gap to regularization the paper does not specify: with dropout, GCN reaches 0.606. Every model, ours and the
paper's, collapses after the dark-market shutdown at time step 43 (illicit-weighted F1 about 0.90 before it,
about 0.02 after it for random forest).

## Data and protocol

| | |
|---|---|
| Graph | 203,769 transactions (nodes), 234,355 payment flows (edges), 49 time steps |
| Labels | 4,545 illicit, 42,019 licit, the rest unknown (unknowns stay in the graph, out of the loss) |
| Split | Temporal, as in the paper: train on time steps 1–34, test on 35–49 (labelled nodes only) |
| Features | AF = all 166; LF = the 94 local features; AGG = the 72 aggregated features only; +NE = GCN node embeddings appended |
| Metric | Precision / recall / F1 of the illicit class on the test steps |
| Seeds | 5 for every stochastic model (logistic regression is deterministic, run once) |
| Hardware | One Kaggle T4 GPU for the neural models; the full run takes about 20 minutes |

Model settings follow the paper wherever it states them: random forest with 50 trees and 50 max features;
MLP with one 50-unit hidden layer trained for 200 epochs; 2-layer GCN with a 100-dimensional hidden layer,
weighted cross-entropy (0.3 licit / 0.7 illicit), Adam with learning rate 0.001, 1,000 epochs, full batch.
Features are z-scored with statistics from the training steps only. Each time step is a separate connected
component, so training on the whole graph never lets test nodes influence training nodes.

## Results

### Reproduction (illicit class, test steps 35–49)

| Model | Features | Precision | Recall | F1 (ours, 5 seeds) | F1 (paper) | Δ |
|---|---|---|---|---|---|---|
| Logistic regression | AF | 0.317 | 0.701 | 0.436 | 0.481 | −0.045 |
| Logistic regression | AF + NE | 0.709 | 0.405 | 0.516 | 0.533 | −0.017 |
| Logistic regression | LF | 0.225 | 0.776 | 0.348 | 0.457 | −0.109 |
| Logistic regression | LF + NE | 0.773 | 0.390 | 0.518 | 0.543 | −0.025 |
| **Random forest** | **AF** | 0.933 ± 0.011 | 0.722 ± 0.002 | **0.814 ± 0.005** | 0.788 | **+0.026** |
| Random forest | AF + NE | 0.922 ± 0.018 | 0.719 ± 0.001 | 0.808 ± 0.007 | 0.796 | +0.012 |
| Random forest | LF | 0.862 ± 0.010 | 0.700 ± 0.018 | 0.772 ± 0.010 | 0.694 | +0.078 |
| Random forest | LF + NE | 0.909 ± 0.020 | 0.710 ± 0.004 | 0.797 ± 0.008 | 0.759 | +0.038 |
| MLP | AF | 0.545 ± 0.018 | 0.521 ± 0.005 | 0.533 ± 0.007 | 0.653 | −0.120 |
| MLP | AF + NE | 0.768 ± 0.052 | 0.399 ± 0.040 | 0.524 ± 0.039 | 0.689 | −0.165 |
| MLP | LF | 0.731 ± 0.041 | 0.656 ± 0.004 | 0.691 ± 0.018 | 0.649 | +0.042 |
| MLP | LF + NE | 0.758 ± 0.082 | 0.406 ± 0.036 | 0.528 ± 0.047 | 0.626 | −0.098 |
| **GCN** | **AF** | 0.668 ± 0.060 | 0.417 ± 0.018 | **0.512 ± 0.022** | 0.628 | **−0.116** |
| Skip-GCN | AF | 0.716 ± 0.020 | 0.468 ± 0.021 | 0.566 ± 0.015 | 0.705 | −0.139 |

### Extensions and ablations

| Model | Features | Precision | Recall | F1 (5 seeds) |
|---|---|---|---|---|
| XGBoost | AF + NE | 0.959 ± 0.012 | 0.712 ± 0.006 | **0.817 ± 0.004** |
| XGBoost | AF | 0.921 ± 0.007 | 0.727 ± 0.002 | 0.813 ± 0.001 |
| XGBoost | LF | 0.883 ± 0.007 | 0.706 ± 0.006 | 0.785 ± 0.003 |
| GraphSAGE | AF | 0.607 ± 0.080 | 0.530 ± 0.021 | 0.563 ± 0.032 |
| GAT | AF | 0.487 ± 0.042 | 0.406 ± 0.053 | 0.440 ± 0.032 |
| Random forest | AGG only | 0.624 ± 0.047 | 0.622 ± 0.014 | 0.621 ± 0.020 |
| MLP | AGG only | 0.855 ± 0.018 | 0.380 ± 0.028 | 0.525 ± 0.029 |

### The dark-market shutdown (time step 43)

![Illicit F1 per test time step](results/figures/illicit_f1_per_step.png)

Illicit-weighted F1 before and after the shutdown (914 illicit test transactions before, 169 after):

| Model (AF) | Steps 35–42 | Steps 43–49 |
|---|---|---|
| XGBoost | 0.904 | 0.020 |
| Random forest | 0.901 | 0.023 |
| GraphSAGE | 0.670 | 0.017 |
| Skip-GCN | 0.652 | 0.009 |
| MLP | 0.610 | 0.015 |
| GCN | 0.596 | 0.003 |
| Logistic regression | 0.593 | 0.104 |
| GAT | 0.508 | 0.023 |

## Findings

1. **Tree ensembles reproduce, and slightly beat, the paper.** Random forest on all features gets 0.814 ± 0.005
   (paper 0.788); XGBoost matches it (0.813). The seed-to-seed spread is small (≤ 0.01), so the gap to the paper
   is not noise.
2. **The neural baselines fall 0.10–0.14 F1 short, and missing regularization explains most of it.** GCN 0.512 vs
   0.628, Skip-GCN 0.566 vs 0.705, MLP (AF) 0.533 vs 0.653; their precision is reasonable (0.67–0.72 for the GCNs)
   and the shortfall is in recall (0.42–0.47). Dropout, which the paper does not specify, brings GCN to 0.606
   (see the sensitivity sweep below).
3. **Aggregated features help trees but hurt the MLP.** Random forest gains 0.04 F1 from adding the 72 aggregated
   features (LF 0.772 → AF 0.814), while the MLP loses 0.16 (LF 0.691 → AF 0.533). The paper reports the MLP
   roughly flat (0.649 → 0.653).
4. **GCN embeddings add almost nothing to trees.** +NE changes random forest by −0.006 and XGBoost by +0.004,
   within about one standard deviation; the paper reports +0.008 for random forest. For logistic regression,
   whose AF score is weak, they help (+0.08).
5. **Among GNNs, GraphSAGE beats GCN (0.563 vs 0.512) and GAT is the weakest (0.440)**, and every GNN stays far
   below the tree models on this dataset.
6. **No model survives the dark-market shutdown.** After step 43 every model's illicit F1 falls to about 0.0–0.1,
   which reproduces the paper's central warning: classifiers trained before a regime change do not detect the
   illicit activity that follows it. Logistic regression degrades least (0.104 after the shutdown).

## Sensitivity of the neural baselines

Why do the neural models fall short? One factor at a time, starting from the paper's configuration
(GCN, Skip-GCN and MLP on all features, 3 seeds each, `results/sweep.md`):

| Change from the paper's setup | GCN | Skip-GCN | MLP |
|---|---|---|---|
| none (paper's setup, no regularization) | 0.514 ± 0.031 | 0.561 ± 0.017 | 0.528 ± 0.003 |
| **dropout 0.5** | **0.606 ± 0.027** | **0.635 ± 0.015** | 0.552 ± 0.006 |
| weight decay 5e-4 | 0.575 ± 0.021 | 0.598 ± 0.020 | 0.535 ± 0.002 |
| raw features (no z-scoring) | 0.529 ± 0.026 | 0.547 ± 0.010 | 0.575 ± 0.007 |
| early stopping (validation = steps 30–34) | 0.484 ± 0.032 | 0.541 ± 0.048 | 0.489 ± 0.008 |
| 2x more epochs | 0.477 ± 0.039 | 0.525 ± 0.048 | 0.517 ± 0.001 |
| 5x fewer epochs | 0.467 ± 0.017 | 0.515 ± 0.022 | 0.287 ± 0.046 |
| class weighting flipped | 0.444 ± 0.009 | 0.507 ± 0.007 | 0.521 ± 0.007 |
| learning rate 1e-2 | 0.437 ± 0.040 | 0.515 ± 0.029 | 0.511 ± 0.034 |
| directed edges | 0.372 ± 0.017 | 0.482 ± 0.025 | n/a |
| *paper* | *0.628* | *0.705* | *0.653* |

- **Regularization is the main missing piece.** The paper specifies no dropout or weight decay. Dropout 0.5 lifts GCN
  by +0.09 to 0.606, within 0.022 of the reported 0.628, and Skip-GCN by +0.07; weight decay helps by about half as
  much. Without it, the full-batch models fit the training period (steps 1–34) too closely.
- **Undirected message passing is right.** Treating edges as directed costs GCN 0.14 F1.
- **Training length is not the issue.** Both fewer and more epochs, a higher learning rate, and early stopping on the
  last training steps all score lower than the paper's 1,000 epochs at learning rate 0.001.
- **Caveat:** this sweep is diagnostic. Each variant is scored on the test steps, so the 0.606 is evidence about the
  cause of the gap, not a tuned result to compare against the paper; the main tables above use the paper's setup
  unchanged.

## Checks

- **Hardware independence.** Seed 0 was also run on a laptop CPU. For all 19 configurations, CPU and GPU F1 agree
  within 0.01 (`results/cpu_crosscheck/`).
- **Dataset sanity tests** (`tests/test_real_data.py`): node, edge and label counts match the published dataset,
  time steps run 1–49, and no edge crosses time steps.
- **No test leakage:** z-scoring statistics and model fitting use training steps only.

## Run it

```bash
uv sync
uv run python -m elliptic_repro.experiments run --seeds 5     # downloads Elliptic on first use
uv run python -m elliptic_repro.experiments report
uv run python -m elliptic_repro.experiments sweep --seeds 3
uv run pytest
```

`kaggle/` holds the scripts that ran the same commands on a Kaggle T4. To rerun there, copy
`src/elliptic_repro/*.py` into `kaggle/code/`, upload that folder as a private Kaggle dataset
(`kaggle datasets create -p kaggle/code`), then push `kaggle/kernel` or `kaggle/kernel_sweep`
with `kaggle kernels push -p <folder>`. Change the owner in each `*-metadata.json` to your Kaggle username.

## Reference

Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., Leiserson, C. E. (2019).
*Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics.*
KDD '19 Workshop on Anomaly Detection in Finance. arXiv:1908.02591.
