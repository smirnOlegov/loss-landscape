import h5py
import numpy as np

from app.demo_report import render_demo_report


def test_render_demo_report_writes_metrics_and_figures(tmp_path):
    surface = tmp_path / "surface.h5"
    with h5py.File(surface, "w") as handle:
        handle["xcoordinates"] = np.array([-1.0, 0.0, 1.0])
        handle["ycoordinates"] = np.array([-1.0, 0.0, 1.0])
        handle["train_loss"] = np.ones((3, 3))
        handle["train_acc"] = np.full((3, 3), 50.0)
        handle["Q_grid"] = np.zeros((3, 3))
        handle["L_minus_Q"] = np.ones((3, 3))
        handle.attrs["quadratic_relative_l2"] = 0.25
        handle.attrs["asam_sharpness"] = 0.5

    output = render_demo_report(str(surface), tmp_path / "demo.html", title="Demo")
    html = output.read_text()

    assert "Demo" in html
    assert "Measured loss L, log-scaled" in html
    assert "PSD quadratic approximation q, log-scaled" in html
    assert "Signed residual L - q" in html
    assert "Relative residual" in html
    assert "percentile-clipped color ranges" in html
    assert "ASAM rho-sharpness" in html
    assert "Relative L2 residual" in html
