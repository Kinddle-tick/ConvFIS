"""Task: train the inverted Transformer for trajectory prediction."""

from typing import NamedTuple

import torch

from model import iTransformer
from model.timeseries_model.wrapper import ForecastWrapper


class ModelConfig(NamedTuple):
    seq_len: int = 60
    pred_len: int = 40
    output_attention: bool = False
    use_norm: bool = False
    d_model: int = 512
    embed: str = "linear"
    freq: str = "h"
    dropout: float = 0.1
    class_strategy: str = "simple"
    factor: int = 5
    n_heads: int = 8
    e_layers: int = 6
    d_ff: int = 512
    activation: str = "relu"


def default_config() -> dict:
    return ModelConfig()._asdict()


def build_model(config: dict) -> torch.nn.Module:
    return ForecastWrapper(iTransformer(ModelConfig(**config)))


if __name__ == "__main__":
    from model.training import create_trainer, parse_training_args, training_config

    options = parse_training_args()
    cfg = training_config("model_iTransformer", options)
    model_config = ModelConfig(
        seq_len=cfg.getint("seq_len"),
        pred_len=cfg.getint("pred_len"),
    )
    model = build_model(model_config._asdict())
    trainer = create_trainer(model, cfg, model_config, warmup_steps=60)
    trainer.train()
