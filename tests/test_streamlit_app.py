import h5py
import numpy as np

from app.streamlit_app import load_surface_artifact


def test_load_surface_artifact_reads_surface_and_optional_quadratic(tmp_path):
    path = tmp_path / "surface.h5"
    with h5py.File(path, "w") as handle:
        handle["xcoordinates"] = np.array([-1.0, 0.0, 1.0])
        handle["ycoordinates"] = np.array([-0.5, 0.5])
        handle["train_loss"] = np.ones((3, 2))
        handle["train_acc"] = np.full((3, 2), 50.0)
        handle["Q_grid"] = np.zeros((3, 2))
        handle["L_minus_Q"] = np.ones((3, 2))
        handle.attrs["asam_sharpness"] = 0.25
        handle.attrs["l2_grid"] = 1.5

    artifact = load_surface_artifact(str(path))

    np.testing.assert_allclose(artifact["loss"], np.ones((3, 2)))
    np.testing.assert_allclose(artifact["quadratic"], np.zeros((3, 2)))
    assert artifact["metrics"]["asam_sharpness"] == 0.25
    assert artifact["metrics"]["l2_grid"] == 1.5
