"""Stage 6 checks: the saved model file round-trips exactly.

Step 8's whole purpose is that the online half can rebuild the exact same
basis and reconstruct the exact same trajectories without depending on any
default elsewhere in the code -- so these tests check exact (bit-for-bit
where meaningful) recovery of every field, not just that loading succeeds.
"""
import tempfile
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from prodmp_processing.learning import model_io


def _round_trip(**kwargs):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "model.npz"
        model_io.save_model(path, **kwargs)
        return model_io.load_model(path)


def test_round_trip_recovers_every_field_exactly():
    rng = np.random.default_rng(0)
    mu = rng.normal(size=6 * 26)
    sigma = rng.normal(size=(6 * 26, 6 * 26))
    reference = Rotation.from_euler("xyz", [10, -20, 30], degrees=True)

    y0_d = rng.normal(size=6)
    model = _round_trip(
        mu=mu, sigma=sigma, reference=reference, mean_duration=33.8,
        alpha=25.0, alpha_x=3.0, n_basis=25, align_method="dba", fit_method="position",
        demo_sources=["a.csv", "b.csv"], y0_d=y0_d, ridge=1e-8, shrinkage=1e-6)

    assert np.array_equal(model.mu, mu)
    assert np.array_equal(model.y0_d, y0_d)
    assert np.array_equal(model.sigma, sigma)
    assert np.abs((model.reference.inv() * reference).magnitude()) < 1e-12
    assert model.mean_duration == pytest.approx(33.8)
    assert (model.alpha, model.alpha_x, model.n_basis) == (25.0, 3.0, 25)
    assert model.align_method == "dba"
    assert model.fit_method == "position"
    assert model.demo_sources == ("a.csv", "b.csv")
    assert model.ridge == pytest.approx(1e-8)
    assert model.shrinkage == pytest.approx(1e-6)
    assert model.dof_labels == model_io.DOF_LABELS
    assert model.format_version == model_io.FORMAT_VERSION


def test_forcing_route_stores_no_ridge():
    """The forcing route has no ridge parameter; must round-trip as None,
    not as some default number that would silently look like a real value."""
    model = _round_trip(
        mu=np.zeros(6 * 26), sigma=np.eye(6 * 26), reference=Rotation.identity(),
        mean_duration=30.0, alpha=25.0, alpha_x=3.0, n_basis=25,
        align_method="normalization", fit_method="forcing",
        demo_sources=["a.csv"], y0_d=np.zeros(6), ridge=None, shrinkage=1e-6)
    assert model.ridge is None


def test_save_model_creates_missing_parent_directories():
    """Chiara hit this directly: --out pointed at a directory that did not
    exist yet (a fresh checkout has no model/ folder), and the command
    crashed instead of creating it, the way every other --out path in this
    package already does."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "model" / "left" / "model.npz"
        assert not path.parent.exists()
        model_io.save_model(
            path, mu=np.zeros(2), sigma=np.eye(2), reference=Rotation.identity(),
            mean_duration=1.0, alpha=25.0, alpha_x=3.0, n_basis=1,
            align_method="normalization", fit_method="position", demo_sources=[], y0_d=np.zeros(6))
        assert path.exists()


def test_loading_a_future_format_version_is_refused():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "model.npz"
        model_io.save_model(
            path, mu=np.zeros(2), sigma=np.eye(2), reference=Rotation.identity(),
            mean_duration=1.0, alpha=25.0, alpha_x=3.0, n_basis=1,
            align_method="normalization", fit_method="position", demo_sources=[], y0_d=np.zeros(6))
        # tamper with the saved format version to simulate a future, incompatible file
        data = dict(np.load(path, allow_pickle=False))
        data["format_version"] = np.array(model_io.FORMAT_VERSION + 1)
        np.savez(path, **data)
        with pytest.raises(ValueError, match="format version"):
            model_io.load_model(path)
