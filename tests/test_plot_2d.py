import h5py
import numpy as np

import plot_2D


def test_plot_2d_contour_writes_pdf_outputs(tmp_path):
    surf_file = tmp_path / "surface.h5"
    with h5py.File(surf_file, "w") as handle:
        handle["xcoordinates"] = np.array([-1.0, 0.0, 1.0])
        handle["ycoordinates"] = np.array([-1.0, 0.0, 1.0])
        handle["train_loss"] = np.array(
            [
                [3.0, 2.0, 3.0],
                [2.0, 1.0, 2.0],
                [3.0, 2.0, 3.0],
            ]
        )

    plot_2D.plot_2d_contour(str(surf_file), vmin=0.5, vmax=4.0, vlevel=0.5, show=False)

    assert (tmp_path / "surface.h5_train_loss_2dcontour.pdf").exists()
    assert (tmp_path / "surface.h5_train_loss_2dcontourf.pdf").exists()
    assert (tmp_path / "surface.h5_train_loss_2dheat.pdf").exists()
    assert (tmp_path / "surface.h5_train_loss_3dsurface.pdf").exists()
