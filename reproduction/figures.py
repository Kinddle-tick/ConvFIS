"""Shared plotting, file output and batched rule inference."""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt


def analysis_parser(description, *, windows=True):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-dir", type=Path, help="Destination for SVG and CSV files")
    parser.add_argument("--device", default="cpu", help="PyTorch device for inference")
    if windows:
        parser.add_argument("--batch-size", type=positive_int, default=128)
        parser.add_argument("--limit", type=positive_int, help="Use only the first N evaluation windows")
    return parser


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


class FigureReporter:
    """Save editable SVGs and the numerical results used to draw them."""

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_args(cls, args):
        preview = getattr(args, "limit", None) is not None
        return cls(args.output_dir or ("output/preview" if preview else "output/figures"))

    def save(self, figure, name):
        path = self.output_dir / f"{name}.svg"
        with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": "ConvFIS"}):
            figure.savefig(path, bbox_inches="tight", metadata={"Date": None})
        plt.close(figure)
        print(f"Saved {path}")

    def table(self, data: pd.DataFrame, name):
        path = self.output_dir / f"{name}.csv"
        data.to_csv(path)
        print(f"Saved {path}")


@torch.inference_mode()
def infer(model, samples, field, batch_size, device):
    """Keep only the requested array from each forward pass."""
    chunks = []
    for start in range(0, len(samples), batch_size):
        batch = torch.as_tensor(samples[start:start + batch_size], device=device)
        output = model(batch, mode="test")
        if field == "firing_level":
            # Figure 6 uses the product before normalization across rules.
            values = np.prod(output["membership_degree"].cpu().numpy(), axis=-1)
        elif field == "phi":
            values = output["phi"][..., 0].cpu().numpy()
        else:
            values = output[field].cpu().numpy()
        chunks.append(values)
    return np.concatenate(chunks)
