"""Check the release on CPU using one real input window per checkpoint."""

import json

import torch

from .checkpoints import ROOT, TRAINING_MODULES, load_model
from .data import FORECAST, load_eval_data


@torch.inference_mode()
def verify():
    intervals = (6, 10, 20)
    expected = {f"benchmark/{s}s/{name}" for s in intervals for name in TRAINING_MODULES}
    expected.update(f"ablation/{2**i}" for i in range(8))
    expected.update(f"rules/{run}" for run in (37, 23, 78, 15, 64))
    expected.update(f"antecedents/{epoch}" for epoch in (0, 64, 500))
    actual = set(json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))["checkpoints"])
    if actual != expected:
        raise ValueError(f"Unexpected or missing checkpoint keys: {sorted(actual ^ expected)}")
    samples = {s: torch.from_numpy(load_eval_data(s, limit=1).samples) for s in intervals}
    for key in sorted(expected):
        seconds = int(key.split("/")[1][:-1]) if key.startswith("benchmark/") else 20
        result = load_model(key)(samples[seconds], mode="test")
        prediction = result["output"] if isinstance(result, dict) else result
        if prediction.shape != (1, FORECAST, 4) or not torch.isfinite(prediction).all():
            raise ValueError(f"Invalid forecast from {key}")
    print(f"Verified {len(expected)} checkpoint hashes, strict loads and single-window forecasts.")


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    verify()
