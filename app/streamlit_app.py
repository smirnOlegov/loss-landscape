import h5py
import numpy as np
import plotly.graph_objects as go
import streamlit as st


def load_surface_artifact(path, loss_key="train_loss", acc_key="train_acc"):
    with h5py.File(path, "r") as handle:
        artifact = {
            "x": handle["xcoordinates"][:],
            "loss": handle[loss_key][:],
            "accuracy": handle[acc_key][:] if acc_key in handle else None,
            "metrics": dict(handle.attrs),
        }
        artifact["y"] = handle["ycoordinates"][:] if "ycoordinates" in handle else None
        artifact["quadratic"] = handle["Q_grid"][:] if "Q_grid" in handle else None
        artifact["residual"] = handle["L_minus_Q"][:] if "L_minus_Q" in handle else None
    return artifact


def make_contour(artifact, values_key="loss", title="Loss surface"):
    values = artifact[values_key]
    y = artifact["y"] if artifact["y"] is not None else np.array([0.0])
    z = values if values.ndim == 2 else values[:, None]
    return go.Figure(
        data=go.Contour(x=artifact["x"], y=y, z=z.T, contours_coloring="heatmap"),
        layout=go.Layout(title=title, xaxis_title="alpha", yaxis_title="beta"),
    )


def make_surface(artifact, values_key="loss", title="Loss surface"):
    values = artifact[values_key]
    y = artifact["y"] if artifact["y"] is not None else np.array([0.0])
    z = values if values.ndim == 2 else values[:, None]
    return go.Figure(
        data=go.Surface(x=artifact["x"], y=y, z=z.T),
        layout=go.Layout(title=title, scene={"xaxis_title": "alpha", "yaxis_title": "beta"}),
    )


def main():
    st.set_page_config(page_title="Loss Landscape", layout="wide")
    st.title("Loss Landscape Explorer")

    path = st.sidebar.text_input("Surface HDF5 path", value="")
    loss_key = st.sidebar.text_input("Loss dataset", value="train_loss")
    acc_key = st.sidebar.text_input("Accuracy dataset", value="train_acc")
    view = st.sidebar.radio("View", ["Contour", "3D"], horizontal=True)

    if not path:
        st.info("Enter a surface .h5 path to inspect an existing artifact.")
        return

    artifact = load_surface_artifact(path, loss_key=loss_key, acc_key=acc_key)
    st.plotly_chart(
        make_surface(artifact) if view == "3D" else make_contour(artifact),
        use_container_width=True,
    )

    if artifact["quadratic"] is not None:
        left, right = st.columns(2)
        left.plotly_chart(make_contour(artifact, "quadratic", "Quadratic approximation"), use_container_width=True)
        right.plotly_chart(make_contour(artifact, "residual", "L - Q"), use_container_width=True)

    if artifact["metrics"]:
        st.dataframe(
            [{"metric": key, "value": value} for key, value in sorted(artifact["metrics"].items())],
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
