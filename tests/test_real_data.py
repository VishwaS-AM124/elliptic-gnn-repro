"""Checks the real dataset against the statistics published in Weber et al. (2019)."""

import numpy as np
import pytest

from elliptic_repro import data as D

pytestmark = pytest.mark.data

if not (D.DEFAULT_ROOT / "elliptic_parsed.npz").exists() and not (D.DEFAULT_ROOT / D.RAW_FILES[0]).exists():
    pytest.skip("Elliptic data not downloaded; run `python -m elliptic_repro.experiments run`", allow_module_level=True)


@pytest.fixture(scope="module")
def ds():
    return D.load()


def test_published_sizes(ds):
    assert ds.num_nodes == 203_769
    assert ds.num_edges == 234_355
    assert ds.X.shape[1] == 166


def test_published_label_counts(ds):
    assert (ds.y == D.ILLICIT).sum() == 4_545
    assert (ds.y == D.LICIT).sum() == 42_019


def test_time_steps_and_split(ds):
    assert ds.time_step.min() == 1 and ds.time_step.max() == 49
    train, test = ds.masks()
    assert ds.time_step[train].max() == 34 and ds.time_step[test].min() == 35
    assert not (train & test).any()


def test_edges_stay_within_a_time_step(ds):
    """Elliptic time steps are disconnected components: no edge crosses steps."""
    src, dst = ds.edge_index
    assert np.array_equal(ds.time_step[src], ds.time_step[dst])
