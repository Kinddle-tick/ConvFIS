"""Task: train the autoregressive GPT-2 trajectory forecaster."""

from typing import NamedTuple

import torch


class ModelConfig(NamedTuple):
    state_dim_in: int = 4
    state_dim_out: int = 4
    in_time_dim: int = 60
    out_time_dim: int = 40
    num_layers: int = 6
    n_head: int = 8
    n_embd: int = 128
    dropout: float = 0.1
    device: str = "cpu"


def default_config() -> dict:
    return ModelConfig()._asdict()


def build_model(config: dict) -> torch.nn.Module:
    from model.gpt_model.gpt2 import GPTTrack

    # Checkpoints may have been saved on a different accelerator.
    settings = ModelConfig(**{**config, "device": "cpu"})
    return GPTTrack(**settings._asdict())


if __name__ == "__main__":
    from model.training import create_trainer, parse_training_args, training_config

    options = parse_training_args()
    cfg = training_config("model_GPT2", options)
    model_config = ModelConfig(
        state_dim_in=cfg.getint("state_dim"),
        state_dim_out=cfg.getint("state_dim_out"),
        in_time_dim=cfg.getint("seq_len"),
        out_time_dim=cfg.getint("pred_len"),
    )
    model = build_model(model_config._asdict())
    trainer = create_trainer(model, cfg, model_config)
    trainer.train()
