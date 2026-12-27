import numpy as np
import pytest
import torch

from elliptic_repro import data as D
from elliptic_repro.models import NEURAL_MODELS
from elliptic_repro.train import illicit_metrics, per_step_f1, standardize, train_neural


def test_temporal_masks_split_by_step_and_skip_unknown():
    steps = np.array([1, 10, 34, 35, 49, 20, 40])
    y = np.array([1, 0, 1, 0, 1, -1, -1])
    train, test = D.temporal_masks(steps, y)
    assert train.tolist() == [True, True, True, False, False, False, False]
    assert test.tolist() == [False, False, False, True, True, False, False]
    assert not (train & test).any()


def test_feature_slices_match_paper_definitions():
    X = np.arange(2 * 166, dtype=np.float32).reshape(2, 166)
    assert D.feature_slice(X, "AF").shape == (2, 166)
    lf = D.feature_slice(X, "LF")
    assert lf.shape == (2, 94) and lf[0, 0] == X[0, 0]  # LF includes the time step column
    assert D.feature_slice(X, "AGG").shape == (2, 72)
    with pytest.raises(ValueError):
        D.feature_slice(X[:, :100], "AF")


def test_illicit_metrics_known_values():
    y_true = np.array([1, 1, 0, 0, 1])
    y_pred = np.array([1, 0, 0, 1, 1])
    m = illicit_metrics(y_true, y_pred)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["micro_f1"] == pytest.approx(3 / 5)


def test_per_step_f1_handles_steps_without_illicit():
    y_true = np.array([1, 0, 0, 0])
    y_pred = np.array([1, 0, 0, 0])
    steps = np.array([35, 35, 36, 36])
    assert per_step_f1(y_true, y_pred, steps) == {35: 1.0, 36: 0.0}


def test_standardize_uses_only_fit_rows():
    X = np.array([[0.0], [2.0], [100.0]], dtype=np.float32)
    Z = standardize(X, np.array([True, True, False]))
    assert Z[0, 0] == pytest.approx(-1) and Z[1, 0] == pytest.approx(1)


@pytest.mark.parametrize("name", sorted(NEURAL_MODELS))
def test_models_forward_and_embed_shapes(name):
    torch.manual_seed(0)
    n, f = 30, 8
    x = torch.randn(n, f)
    ei = torch.randint(0, n, (2, 60))
    model = NEURAL_MODELS[name](f)
    out = model(x, ei) if model.graph else model(x)
    assert out.shape == (n, 2)
    if model.graph:
        assert model.embed(x, ei).shape == (n, 100)


def test_train_neural_learns_a_separable_toy_problem():
    rng = np.random.default_rng(0)
    n = 200
    y = rng.integers(0, 2, n)
    X = (rng.normal(size=(n, 4)) + y[:, None] * 3).astype(np.float32)
    ei = torch.stack([torch.arange(n), torch.arange(n)])
    mask = np.ones(n, dtype=bool)
    for name in ("MLP", "GCN"):
        pred, _ = train_neural(name, X, ei, y, mask, seed=0, epochs=300, lr=0.01)
        assert (pred == y).mean() > 0.9, name
