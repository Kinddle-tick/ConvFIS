"""Task: train a soft mixture of LSTM trajectory forecasters."""

from typing import NamedTuple

import torch

from model import MoELSTM
from model.timeseries_model.wrapper import ForecastWrapper


class ModelConfig(NamedTuple):
    seq_len: int = 60
    pred_len: int = 40
    enc_in: int = 4
    c_out: int = 4
    num_experts: int = 4
    hidden_dim: int = 16
    num_layers: int = 2
    dropout: float = 0.1
    task_name: str = "long_term_forecast"


def default_config() -> dict:
    return ModelConfig()._asdict()


def build_model(config: dict) -> torch.nn.Module:
    return ForecastWrapper(MoELSTM(ModelConfig(**config)))


if __name__ == "__main__":
    from model.training import create_trainer, parse_training_args, training_config

    options = parse_training_args()
    cfg = training_config("model_MoE_LSTM", options)
    model_config = ModelConfig(
        seq_len=cfg.getint("seq_len"),
        pred_len=cfg.getint("pred_len"),
        enc_in=cfg.getint("state_dim"),
        c_out=cfg.getint("state_dim"),
        num_experts=cfg.getint("num_experts"),
        hidden_dim=cfg.getint("hidden_dim"),
        num_layers=cfg.getint("num_layers"),
        dropout=cfg.getfloat("dropout"),
    )
    model = build_model(model_config._asdict())
    trainer = create_trainer(model, cfg, model_config)
    trainer.train()
