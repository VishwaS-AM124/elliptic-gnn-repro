"""Download and load the Elliptic Bitcoin transaction dataset (Weber et al., 2019).

Layout of the raw files (as published by Elliptic):
  elliptic_txs_features.csv  no header; col 0 = txId, col 1 = time step (1..49),
                             cols 2..166 = 165 anonymised features.
  elliptic_txs_classes.csv   txId, class   ("1" = illicit, "2" = licit, "unknown")
  elliptic_txs_edgelist.csv  txId1, txId2  (directed payment flows)

Feature sets used by the paper:
  LF  = local features: the first 94 columns *including* the time step.
  AF  = all 166 columns (LF + 72 one-hop aggregated features).
We also expose AGG = the 72 aggregated features alone, for ablations.
"""

from __future__ import annotations

import os
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Mirror used by PyTorch Geometric's EllipticBitcoinDataset (no login needed).
PYG_URL = "https://data.pyg.org/datasets/elliptic"
RAW_FILES = (
    "elliptic_txs_features.csv",
    "elliptic_txs_edgelist.csv",
    "elliptic_txs_classes.csv",
)
DEFAULT_ROOT = Path(os.environ.get("ELLIPTIC_DATA_DIR", Path.home() / "datasets" / "elliptic"))

N_LOCAL = 94  # time step + 93 local features
N_AGG = 72
N_FEATURES = N_LOCAL + N_AGG  # 166
TRAIN_LAST_STEP = 34  # paper: train on steps 1-34, test on 35-49
SHUTDOWN_STEP = 43  # dark-market shutdown reported in the paper

ILLICIT, LICIT, UNKNOWN = 1, 0, -1
FEATURE_SETS = ("AF", "LF", "AGG")


@dataclass(frozen=True)
class Elliptic:
    tx_ids: np.ndarray  # (N,) int64
    time_step: np.ndarray  # (N,) int64, 1..49
    X: np.ndarray  # (N, 166) float32; column 0 is the time step
    y: np.ndarray  # (N,) int64; 1 illicit, 0 licit, -1 unknown
    edge_index: np.ndarray  # (2, E) int64 node indices, directed src -> dst

    @property
    def num_nodes(self) -> int:
        return int(self.X.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    def masks(self) -> tuple[np.ndarray, np.ndarray]:
        return temporal_masks(self.time_step, self.y)

    def features(self, name: str) -> np.ndarray:
        return feature_slice(self.X, name)


def temporal_masks(
    time_step: np.ndarray, y: np.ndarray, last_train_step: int = TRAIN_LAST_STEP
) -> tuple[np.ndarray, np.ndarray]:
    """Labelled nodes in steps <= last_train_step (train) and > last_train_step (test)."""
    labelled = y != UNKNOWN
    return labelled & (time_step <= last_train_step), labelled & (time_step > last_train_step)


def feature_slice(X: np.ndarray, name: str) -> np.ndarray:
    if X.shape[1] != N_FEATURES:
        raise ValueError(f"expected {N_FEATURES} feature columns, got {X.shape[1]}")
    if name == "AF":
        return X
    if name == "LF":
        return X[:, :N_LOCAL]
    if name == "AGG":
        return X[:, N_LOCAL:]
    raise ValueError(f"unknown feature set {name!r}; choose from {FEATURE_SETS}")


def download(root: Path = DEFAULT_ROOT) -> Path:
    """Fetch the three raw CSVs into `root` (skips files already present)."""
    root.mkdir(parents=True, exist_ok=True)
    for name in RAW_FILES:
        target = root / name
        if target.exists():
            continue
        archive = root / f"{name}.zip"
        print(f"downloading {name} ...", flush=True)
        urllib.request.urlretrieve(f"{PYG_URL}/{name}.zip", archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(root)
        archive.unlink()
        if not target.exists():
            raise FileNotFoundError(f"{name} not found after extracting {archive.name}")
    return root


def load(root: Path = DEFAULT_ROOT) -> Elliptic:
    """Load the dataset, downloading on first use and caching a parsed .npz copy."""
    cache = root / "elliptic_parsed.npz"
    if cache.exists():
        z = np.load(cache)
        return Elliptic(z["tx_ids"], z["time_step"], z["X"], z["y"], z["edge_index"])

    download(root)
    feats = pd.read_csv(root / RAW_FILES[0], header=None)
    tx_ids = feats.iloc[:, 0].to_numpy(np.int64)
    X = feats.iloc[:, 1:].to_numpy(np.float32)
    time_step = X[:, 0].astype(np.int64)

    classes = pd.read_csv(root / RAW_FILES[2], dtype={"txId": np.int64, "class": str})
    label_map = {"1": ILLICIT, "2": LICIT, "unknown": UNKNOWN}
    by_tx = pd.Series(classes["class"].map(label_map).to_numpy(), index=classes["txId"])
    y = by_tx.reindex(tx_ids).to_numpy()
    if np.isnan(y.astype(float)).any():
        raise ValueError("some transactions have no class row")
    y = y.astype(np.int64)

    edges = pd.read_csv(root / RAW_FILES[1])
    index = pd.Index(tx_ids)
    src = index.get_indexer(edges.iloc[:, 0].to_numpy(np.int64))
    dst = index.get_indexer(edges.iloc[:, 1].to_numpy(np.int64))
    if (src < 0).any() or (dst < 0).any():
        raise ValueError("edge list references unknown transaction ids")
    edge_index = np.vstack([src, dst]).astype(np.int64)

    np.savez_compressed(cache, tx_ids=tx_ids, time_step=time_step, X=X, y=y, edge_index=edge_index)
    return Elliptic(tx_ids, time_step, X, y, edge_index)
