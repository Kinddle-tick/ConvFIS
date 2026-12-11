"""The paper's track split, global scaling and alpha-beta difficulty groups."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from frame.data_process.data_reader import DataReaderDataGroup
from frame.data_process.data_transform import StandardScaler


DATA = Path(__file__).resolve().parents[1] / "source" / "data_group"
OBSERVED = 60
FORECAST = 40
GROUPS = ("straight", "turn_easy", "turn_medium", "turn_hard")


@dataclass
class EvalData:
    interval_s: int
    tracks: list[np.ndarray]
    scaler: StandardScaler
    window_views: list[np.ndarray]
    limit: int | None

    def __len__(self):
        size = sum(len(windows) for windows in self.window_views)
        return size if self.limit is None else min(size, self.limit)

    def _stack(self, steps, dtype):
        remaining = len(self)
        selected = []
        for windows in self.window_views:
            selected.append(windows[:remaining, steps])
            remaining -= len(selected[-1])
            if not remaining:
                break
        return np.concatenate(selected, dtype=dtype)

    @cached_property
    def samples(self):
        return self._stack(slice(OBSERVED), np.float32)

    @property
    def targets(self):
        # Trainer retains the source precision for the labels used to compute errors.
        return self._stack(slice(OBSERVED, None), np.float64)

    def inverse(self, values):
        return self.scaler.inverse_transform(np.array(values, copy=True, order="C"))


def load_eval_data(interval_s: int, limit: int | None = None) -> EvalData:
    """Use the same trajectory order and global statistics as ConfigManager."""
    if interval_s not in (6, 10, 20):
        raise ValueError("The supported intervals are 6, 10 and 20 seconds.")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    source = DataReaderDataGroup().read(DATA / f"quin33_{interval_s}s")
    scaler = StandardScaler()
    scaled = source.transform_step.apply(scaler, ["time"], "overall")
    tracks = [track[scaled.columns].to_numpy() for track in source]
    width = OBSERVED + FORECAST
    windows = []
    for track in scaled.cut_dataset(start=0.7, with_id=False):
        if len(track) < width:
            continue
        view = np.lib.stride_tricks.sliding_window_view(track.to_numpy(), width, axis=0)
        windows.append(view.transpose(0, 2, 1))
    return EvalData(interval_s, tracks, scaler, windows, limit)


def difficulty_groups(data: EvalData) -> dict[str, np.ndarray]:
    """Score trajectory difficulty with an alpha-beta filter over the 40 forecast steps."""
    dt = data.interval_s
    # Score the original double-precision coordinates before the network's float32 cast.
    # Normalize on the full split even when --limit selects a smoke-test subset.
    scores = []
    for windows in data.window_views:
        xy = windows[:, :, :2]
        scale = np.linalg.norm(np.diff(xy, axis=1), axis=2).mean(axis=1).clip(min=1e-8)
        position = xy[:, 0]
        velocity = (xy[:, 1] - position) / dt
        errors = np.empty((len(xy), FORECAST))
        for t in range(1, xy.shape[1]):
            predicted = position + velocity * dt
            residual = xy[:, t] - predicted
            if t >= OBSERVED:
                errors[:, t - OBSERVED] = np.linalg.norm(residual, axis=1) / (scale + 1e-8)
            position = predicted + 0.85 * residual
            velocity = velocity + (0.005 / dt) * residual
        scores.append(np.quantile(errors, 0.9, axis=1) / dt)
    scores = np.concatenate(scores)
    maximum = scores.max()
    if maximum > 0:
        scores /= maximum
    bins = np.searchsorted([0.1, 0.25, 0.5], scores[:len(data)], side="right")
    return {name: np.flatnonzero(bins == i) for i, name in enumerate(GROUPS)}
