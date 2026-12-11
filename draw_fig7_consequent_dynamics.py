"""Task: compare learned rule consequents with Gaussian trajectories in Figure 7."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt

from release_tool.reproduction.checkpoints import load_rule_model
from release_tool.reproduction.figures import FigureReporter, analysis_parser
from release_tool.reproduction.rule_plots import plot_consequent_diffusion

TRAINING_RUNS = (37, 23, 78, 15, 64)


def generate_random_flight(num_trajectories=64, n_steps=40, mean=0.0, std_dev=1.0, seed=42):
    """Reproduce the original independent x and y draws without changing global RNG state."""
    rng = np.random.RandomState(seed)
    points = rng.normal(mean, std_dev, size=(num_trajectories, 2, n_steps))
    return points.transpose(0, 2, 1)


@torch.inference_mode()
def draw_consequents(device, reporter, runs=None):
    # Extract each rule's standard output before adding the last observed state.
    one_hot = torch.eye(64, device=device).unsqueeze(-1)
    outputs = []
    sources = [(None, run) for run in runs] if runs else [(f"rules/{run}", None) for run in TRAINING_RUNS]
    for key, checkpoint in sources:
        model = load_rule_model(key, device, checkpoint)
        outputs.append(model.defuzzifier(None, one_hot).cpu().numpy())
    trained = np.concatenate(outputs, axis=0)
    reference = generate_random_flight(64, 40, seed=42)
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    series = {}
    # Match the historical log-spaced lag selection on the Gaussian reference.
    for col, (name, tracks, n_lags) in enumerate((("Gaussian reference", reference, 200),
                                                  ("Trained", trained, None))):
        density, msd = axes[:, col]
        lag, values = plot_consequent_diffusion(density, msd, tracks, n_lags=n_lags)
        series[name] = pd.Series(values, index=lag)
        density.set_title(name)
    axes[0, 0].set_ylabel("Probability density")
    axes[1, 0].set_ylabel("ln(MSD)")
    for ax, panel in zip(axes.flat, "abcd"):
        ax.set_title(panel, loc="left", fontweight="bold")
    reporter.table(pd.DataFrame(series).rename_axis("lag"), "fig7_msd")
    reporter.save(figure, "fig7")


if __name__ == "__main__":
    parser = analysis_parser(__doc__, windows=False)
    parser.add_argument("--runs", type=Path, nargs="+", help="Local 64-rule runs or checkpoint directories")
    args = parser.parse_args()
    with plt.style.context("default"):
        draw_consequents(args.device, FigureReporter.from_args(args), args.runs)
