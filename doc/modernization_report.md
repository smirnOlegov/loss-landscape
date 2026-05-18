# Modernized Loss Landscape Workbench

Date: 2026-05-19

This fork turns the original `tomgoldstein/loss-landscape` reference code into a modern, reproducible workbench for inspecting neural-network loss geometry. The original project visualizes a 1D or 2D loss surface around a trained checkpoint. This modernization keeps that core idea, but adds quantitative diagnostics: sharpness, Hessian-vector workflows, positive-semidefinite quadratic approximations, residual errors, modern model/dataset entry points, and a browser-readable demo report.

## Why this project matters

Loss-landscape plots are useful because they show how the training loss changes when the model parameters move away from a checkpoint. A flat, stable basin often indicates a solution that is less sensitive to perturbations, while a sharp basin can expose fragile or poorly conditioned solutions.

The problem with a plain surface plot is that it is mostly qualitative. Two plots can look similar while having very different local curvature, sharpness, or non-quadratic structure. This fork makes the analysis more useful by asking measurable questions:

- How sharp is this checkpoint under an ASAM-style adaptive perturbation?
- How well can a convex quadratic explain the local loss surface?
- Where does the quadratic approximation fail?
- Can two checkpoints or architectures be compared by numeric residual metrics instead of only by screenshots?
- Can the same workflow run on old CIFAR CNNs and newer model families such as ViT/Swin/DeiT?

## What was added

### Modern runtime

The project now has modern Python packaging and pinned dependencies:

- `pyproject.toml`
- `requirements.txt` with `==` pins
- PyTorch 2.x compatible code paths
- optional MPI fallback for single-process runs
- Python 3 fixes in legacy training and plotting scripts

The legacy CIFAR smoke path was restored:

```bash
python cifar10/main.py --model resnet20 --epochs 2 --save_epoch 1 --batch_size 512 --noaug --ngpu 0
python plot_surface.py --model resnet20 --model_file PATH_TO_MODEL --x=-1:1:11 --y=-1:1:11 --xnorm=filter --ynorm=filter --xignore=biasbn --yignore=biasbn --quadratic --asam
python plot_2D.py --surf_file PATH_TO_SURFACE.h5 --surf_name train_loss
```

### Centralized loss API

The new `LossEvaluator` in `loss_landscape/core/evaluator.py` is the single entry point for:

- loss and accuracy evaluation
- gradients
- Hessian-vector products
- temporary evaluation at perturbed weights or states

This removes duplicated loss logic from downstream features and makes ASAM, Hessian utilities, surface evaluation, and Streamlit/HTML tooling use the same behavior.

### Hessian and curvature APIs

`hess_vec_prod.py` now exposes reusable APIs for:

- Hessian-vector products
- `scipy.sparse.linalg.LinearOperator` wrappers
- top-k Hessian eigenpairs
- min/max Hessian eigenvalue estimates

This keeps the original paper's Hessian-curvature motivation, but makes it usable programmatically.

### ASAM rho-sharpness

`loss_landscape/metrics/asam.py` implements adaptive sharpness:

```text
rho-sharpness(theta, rho) = max L(theta + epsilon) - L(theta)
```

The implementation uses one normalized ascent step, matching the practical ASAM/SAM diagnostic pattern. The result is written into the surface `.h5` artifact as HDF5 attributes:

- `asam_sharpness`
- `asam_rho`
- `asam_adaptive`

### Quadratic approximation and residual metrics

`loss_landscape/quadratic.py` adds two complementary approximations.

`Quadratic2D` fits a local second-order model on the plotted `(alpha, beta)` plane, then projects the Hessian to the PSD cone so the approximation is convex. It writes:

- `Q_grid`
- `L_minus_Q`
- `quadratic_l2`
- `quadratic_relative_l2`
- `quadratic_linf`
- `quadratic_rmse`

`QuadraticFull` represents a low-rank full-parameter-space quadratic using Hessian eigenpairs:

```text
q(theta) = L(theta*) + 1/2 (theta - theta*)^T H_+ (theta - theta*)
```

where negative eigenvalues are clipped to zero. Monte Carlo utilities estimate the gap between the real loss and this PSD quadratic approximation.

### Modern models and training modes

The new model registry in `models/registry.py` supports:

- legacy CIFAR models
- `timm` models such as ViT, Swin, and DeiT
- LoRA/adapters through `peft`
- dynamic linear quantization
- layer cycling wrappers

This makes the loss-landscape workflow useful beyond the 2018 CIFAR CNN setting.

### Dataset factory

`datasets.py` adds deterministic loader factories for:

- CIFAR-10
- CIFAR-100
- SVHN
- Fashion-MNIST
- TinyImageNet
- ImageNet-100

Visualization uses deterministic transforms, not augmentation, because the measured loss surface should not move randomly between evaluations.

### Streamlit and static HTML demos

Two interfaces were added:

- `app/streamlit_app.py` for interactive inspection of existing `.h5` artifacts
- `app/demo_report.py` for generating a standalone HTML report

The static report is useful when you want to share or inspect a result without running a server:

```bash
python app/demo_report.py path/to/surface.h5 --output demo_outputs/loss_landscape_demo.html
```

The report shows:

- log-scaled 3D loss surface
- log-scaled 2D measured loss
- log-scaled PSD quadratic approximation
- signed residual `L - q`
- relative residual `(L - q) / L`
- ASAM and quadratic error metrics

The log scale and percentile-clipped color ranges are important: raw loss values often span orders of magnitude, which makes linear plots collapse into one color.

## Verified smoke result

A real smoke run was executed locally:

- model: ResNet-20
- dataset: CIFAR-10
- training: 2 epochs
- surface: `11 x 11` grid
- directions: filter-normalized random directions, ignoring bias/BN
- post-analysis: 2D PSD quadratic approximation and ASAM sharpness

The generated HDF5 artifact contains:

- `train_loss`
- `train_acc`
- `Q_grid`
- `L_minus_Q`
- `quadratic_relative_l2`
- `asam_sharpness`

The generated HTML demo is intentionally ignored by Git because it is a local artifact:

```text
demo_outputs/loss_landscape_resnet20_smoke.html
```

## What this gives us in practice

This fork is no longer just a plot generator. It is a local diagnostic workbench for comparing checkpoints and model families.

For a model checkpoint, it can answer:

- Is the checkpoint sitting in a visibly flat or sharp basin?
- Does the local loss look approximately convex in the sampled 2D plane?
- How large is the non-quadratic residual?
- Does a model with lower ASAM sharpness also have lower quadratic residual?
- How do full fine-tuning, LoRA fine-tuning, quantization, and architecture changes affect the local loss geometry?

This is useful for research experiments, model-comparison reports, and sanity checks before claiming that one training regime produces "flatter" or "more stable" solutions.

## Current limitations

The core modernization is implemented and tested, but not every expensive experiment has been run end to end.

Completed:

- modern dependency setup
- centralized loss API
- optional MPI fallback
- Hessian-vector and eigensolver APIs
- ASAM metric
- 2D PSD quadratic approximation
- full-space low-rank quadratic API
- Monte Carlo residual utilities
- model registry and modern model wrappers
- dataset factory
- Streamlit artifact viewer
- static HTML demo report
- real ResNet-20/CIFAR-10 smoke run
- automated tests

Still best treated as future benchmark work:

- full Hessian eigenvalue maps over a large real surface
- full-space quadratic Monte Carlo on large modern checkpoints
- complete ViT/LoRA/quantized/layer-cycling benchmark suite
- TinyImageNet/ImageNet-100 full data runs
- GPU-scale reproduction of the original paper's larger surfaces

## Useful commands

Run tests:

```bash
.venv-clean/bin/python -m pytest -q
```

Check dependency consistency:

```bash
.venv-clean/bin/python -m pip check
```

Generate a surface with quadratic and ASAM metrics:

```bash
python plot_surface.py \
  --model resnet20 \
  --model_file path/to/model_2.t7 \
  --x=-1:1:11 \
  --y=-1:1:11 \
  --xnorm=filter \
  --ynorm=filter \
  --xignore=biasbn \
  --yignore=biasbn \
  --quadratic \
  --asam \
  --asam_rho 0.05
```

Generate the standalone demo:

```bash
python app/demo_report.py path/to/surface.h5 --output demo_outputs/loss_landscape_demo.html
```

Run Streamlit:

```bash
streamlit run app/streamlit_app.py
```
