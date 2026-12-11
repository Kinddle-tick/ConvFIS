"""Task: train the DLinear trajectory forecaster."""

from typing import NamedTuple

import torch

from model import DLinear
from model.timeseries_model.wrapper import ForecastWrapper


class ModelConfig(NamedTuple):
    seq_len: int = 60
    pred_len: int = 40
    enc_in: int = 4
    moving_avg: int = 1
    task_name: str = "long_term_forecast"


def default_config() -> dict:
    return ModelConfig()._asdict()


def build_model(config: dict) -> torch.nn.Module:
    return ForecastWrapper(DLinear(ModelConfig(**config)))


if __name__ == "__main__":
    from model.training import create_trainer, parse_training_args, training_config

    options = parse_training_args()
    cfg = training_config("model_DLinear", options)
    model_config = ModelConfig(
        seq_len=cfg.getint("seq_len"),
        pred_len=cfg.getint("pred_len"),
        enc_in=cfg.getint("state_dim"),
    )
    model = build_model(model_config._asdict())
    warmup = 60 if cfg.getint("x_unit_s") in (6, 10) else None
    trainer = create_trainer(model, cfg, model_config, warmup_steps=warmup)
    trainer.train()
