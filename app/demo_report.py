import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.offline import plot

from app.streamlit_app import load_surface_artifact


METRIC_LABELS = {
    "asam_sharpness": "ASAM rho-sharpness",
    "asam_rho": "ASAM rho",
    "quadratic_l2": "L2 residual",
    "quadratic_relative_l2": "Relative L2 residual",
    "quadratic_linf": "L-infinity residual",
    "quadratic_rmse": "Residual RMSE",
    "full_quadratic_rmse": "Full-space MC RMSE",
    "full_quadratic_relative_l2": "Full-space relative L2",
    "full_quadratic_h1": "Full-space H1 semi-norm",
}


def _surface_z(artifact, values_key):
    values = artifact[values_key]
    return values if values.ndim == 2 else values[:, None]


def _make_contour(artifact, values_key, title):
    y = artifact["y"] if artifact["y"] is not None else np.array([0.0])
    return go.Figure(
        data=go.Contour(
            x=artifact["x"],
            y=y,
            z=_surface_z(artifact, values_key).T,
            contours_coloring="heatmap",
            colorbar={"title": values_key},
        ),
        layout=go.Layout(title=title, xaxis_title="alpha", yaxis_title="beta", height=430),
    )


def _make_surface(artifact):
    y = artifact["y"] if artifact["y"] is not None else np.array([0.0])
    return go.Figure(
        data=go.Surface(x=artifact["x"], y=y, z=_surface_z(artifact, "loss").T),
        layout=go.Layout(
            title="Loss landscape: L(theta* + alpha delta + beta eta)",
            scene={"xaxis_title": "alpha", "yaxis_title": "beta", "zaxis_title": "loss"},
            height=520,
        ),
    )


def _format_metric_value(value):
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6g}"
    return str(value)


def _metrics_table(metrics):
    rows = []
    for key in sorted(metrics):
        label = METRIC_LABELS.get(key, key)
        rows.append(f"<tr><td>{label}</td><td><code>{key}</code></td><td>{_format_metric_value(metrics[key])}</td></tr>")
    return "\n".join(rows)


def _interpretation(artifact):
    metrics = artifact["metrics"]
    loss = artifact["loss"]
    center = tuple(dim // 2 for dim in loss.shape)
    center_loss = float(loss[center])
    min_loss = float(np.min(loss))
    max_loss = float(np.max(loss))
    rel_l2 = metrics.get("quadratic_relative_l2")
    asam = metrics.get("asam_sharpness")

    parts = [
        f"The local checkpoint loss at the grid center is <strong>{center_loss:.4g}</strong>.",
        f"Across this plane the loss ranges from <strong>{min_loss:.4g}</strong> to <strong>{max_loss:.4g}</strong>.",
    ]
    if rel_l2 is not None:
        parts.append(
            "The relative L2 residual measures how much structure is left after the best PSD quadratic approximation. "
            f"Here it is <strong>{float(rel_l2):.4g}</strong>; lower means the surface is more locally quadratic/convex in this projection."
        )
    if asam is not None:
        parts.append(
            "ASAM rho-sharpness measures how much the loss can rise after an adaptive perturbation around the checkpoint. "
            f"Here it is <strong>{float(asam):.4g}</strong>; lower usually indicates a flatter local basin under this radius."
        )
    return "\n".join(f"<p>{part}</p>" for part in parts)


def render_demo_report(surface_path, output_path, title="Loss Landscape Demo"):
    artifact = load_surface_artifact(surface_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    figures = [
        _make_surface(artifact),
        _make_contour(artifact, "loss", "Measured loss L"),
    ]
    if artifact["quadratic"] is not None:
        figures.append(_make_contour(artifact, "quadratic", "PSD quadratic approximation q"))
    if artifact["residual"] is not None:
        figures.append(_make_contour(artifact, "residual", "Residual L - q"))

    figure_html = "\n".join(
        plot(fig, include_plotlyjs="cdn" if index == 0 else False, output_type="div")
        for index, fig in enumerate(figures)
    )
    metric_rows = _metrics_table(artifact["metrics"])
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{title}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 32px; color: #18202a; }}
    h1, h2 {{ margin-bottom: 8px; }}
    .summary {{ max-width: 920px; line-height: 1.55; }}
    table {{ border-collapse: collapse; margin: 20px 0 32px; min-width: 640px; }}
    th, td {{ border-bottom: 1px solid #d8dee8; padding: 9px 12px; text-align: left; }}
    th {{ background: #f3f6fa; }}
    code {{ font-size: 0.92em; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <div class="summary">
    <p><strong>Artifact:</strong> {surface_path}</p>
    <p>This demo turns a trained checkpoint into a measurable local loss-landscape diagnostic: the raw surface, its PSD quadratic approximation, the residual error, and sharpness metrics live in one artifact.</p>
    {_interpretation(artifact)}
  </div>
  <h2>Metrics</h2>
  <table>
    <thead><tr><th>Name</th><th>HDF5 key</th><th>Value</th></tr></thead>
    <tbody>{metric_rows}</tbody>
  </table>
  <h2>Interactive Figures</h2>
  {figure_html}
</body>
</html>
"""
    output.write_text(html)
    return output


def main():
    parser = argparse.ArgumentParser(description="Build a static HTML demo report from a loss-landscape HDF5 artifact.")
    parser.add_argument("surface_path", help="Path to a surface .h5 artifact")
    parser.add_argument("--output", default="demo_outputs/loss_landscape_demo.html", help="HTML report path")
    parser.add_argument("--title", default="Loss Landscape Demo", help="Report title")
    args = parser.parse_args()

    output = render_demo_report(args.surface_path, args.output, title=args.title)
    print(output)


if __name__ == "__main__":
    main()
