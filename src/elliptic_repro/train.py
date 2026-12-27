"""Training for neural and classical models, plus evaluation metrics."""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support

from .models import NEURAL_MODELS

# Paper (Sec. 4): weighted cross-entropy with a 0.3 / 0.7 licit / illicit ratio for the GCN.
GNN_CLASS_WEIGHT = (0.3, 0.7)
SKLEARN_MODELS = ("LR", "RF", "XGBoost")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def standardize(X: np.ndarray, fit_rows: np.ndarray) -> np.ndarray:
    """Z-score columns using statistics from `fit_rows` only (no test leakage)."""
    mu = X[fit_rows].mean(axis=0)
    sd = X[fit_rows].std(axis=0)
    sd[sd == 0] = 1.0
    return ((X - mu) / sd).astype(np.float32)


# ---------------------------------------------------------------- metrics
def illicit_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1], average=None, zero_division=0
    )
    return {
        "precision": float(p[0]),
        "recall": float(r[0]),
        "f1": float(f[0]),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro")),
    }


def per_step_f1(y_true: np.ndarray, y_pred: np.ndarray, steps: np.ndarray) -> dict[int, float]:
    out = {}
    for s in np.unique(steps):
        m = steps == s
        out[int(s)] = float(f1_score(y_true[m], y_pred[m], labels=[1], average="macro", zero_division=0))
    return out


# ---------------------------------------------------------------- neural
def train_neural(
    name: str,
    X: np.ndarray,
    edge_index: torch.Tensor | None,
    y: np.ndarray,
    train_mask: np.ndarray,
    *,
    seed: int,
    epochs: int,
    lr: float = 1e-3,
    weighted: bool | None = None,
    dropout: float = 0.0,
    weight_decay: float = 0.0,
    val_mask: np.ndarray | None = None,
    eval_every: int = 20,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Full-batch training. Returns (predicted class for every node, hidden embeddings or None).

    Defaults are the paper's settings. With `val_mask`, the weights from the epoch with the best
    validation illicit F1 (checked every `eval_every` epochs) are kept: early stopping.

    Graph models see the whole graph (unlabelled + test nodes included) but the loss uses
    train nodes only. Elliptic time steps are disconnected components, so test nodes never
    influence training nodes: this is equivalent to the paper's inductive setting.
    """
    set_seed(seed)
    cls = NEURAL_MODELS[name]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = cls(X.shape[1]).to(dev)
    model.p_drop = dropout
    weighted = cls.graph if weighted is None else weighted
    weight = torch.tensor(GNN_CLASS_WEIGHT, device=dev) if weighted else None

    x = torch.from_numpy(X).to(dev)
    y_t = torch.from_numpy(np.where(y < 0, 0, y)).to(dev)
    idx = torch.from_numpy(np.flatnonzero(train_mask)).to(dev)
    if edge_index is not None:
        edge_index = edge_index.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_f1, best_state = -1.0, None
    val_idx = np.flatnonzero(val_mask) if val_mask is not None else None

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        if cls.graph:
            out = model(x, edge_index)[idx]
        else:
            out = model(x[idx])
        loss = F.cross_entropy(out, y_t[idx], weight=weight)
        loss.backward()
        opt.step()
        if val_idx is not None and (epoch % eval_every == 0 or epoch == epochs):
            model.eval()
            with torch.no_grad():
                logits = model(x, edge_index) if cls.graph else model(x)
                p_val = logits.argmax(1).cpu().numpy()[val_idx]
            f1 = illicit_metrics(y[val_idx], p_val)["f1"]
            if f1 > best_f1:
                best_f1 = f1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        if cls.graph:
            pred = model(x, edge_index).argmax(1).cpu().numpy()
            emb = model.embed(x, edge_index).cpu().numpy()
        else:
            pred = model(x).argmax(1).cpu().numpy()
            emb = None
    return pred, emb


# ---------------------------------------------------------------- classical
def make_sklearn(name: str, seed: int):
    if name == "LR":  # paper: scikit-learn defaults (max_iter raised so it converges)
        return LogisticRegression(max_iter=2000)
    if name == "RF":  # paper: 50 estimators, 50 max features
        return RandomForestClassifier(n_estimators=50, max_features=50, n_jobs=-1, random_state=seed)
    if name == "XGBoost":  # extension; common defaults, no tuning on test data
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
            eval_metric="logloss",
        )
    raise ValueError(name)


def fit_predict_sklearn(name: str, X_train, y_train, X_test, seed: int) -> np.ndarray:
    model = make_sklearn(name, seed)
    model.fit(X_train, y_train)
    return np.asarray(model.predict(X_test)).astype(np.int64)
