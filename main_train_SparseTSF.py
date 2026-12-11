"""Task: train SparseTSF with residual refinement for trajectory prediction."""

from typing import NamedTuple

import torch
from torch import nn

from model.timeseries_model.model.SparseTSF import SparseTSF, SparseTSFConfig


class SparseTSFModel(nn.Module):
    """Extend the last observation to complete each period and crop the forecast."""

    name = "SparseTSF"

    def __init__(self, configs: SparseTSFConfig, refine_heads=0, refine_dim=64):
        super().__init__()
        period_len = configs.period_len
        seq_len_padded = ((configs.seq_len + period_len - 1) // period_len) * period_len
        pred_len_padded = ((configs.pred_len + period_len - 1) // period_len) * period_len

        configs_padded = SparseTSFConfig(
            seq_len=seq_len_padded,
            pred_len=pred_len_padded,
            enc_in=configs.enc_in,
            period_len=period_len,
            model_type=configs.model_type,
            d_model=configs.d_model,
        )
        self.core = SparseTSF(configs_padded)
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.loss_fn = nn.MSELoss(reduction="none")

        self.refine_heads = refine_heads
        self.refine_layers = nn.ModuleList()
        for _ in range(refine_heads):
            self.refine_layers.append(nn.Sequential(
                nn.Linear(configs.enc_in * configs.pred_len, refine_dim),
                nn.ReLU(),
                nn.Linear(refine_dim, configs.enc_in * configs.pred_len),
            ))

    def forward(self, samples, labels=None, *args_, flg_train=True, **kwargs):
        x_enc = samples
        if x_enc.size(1) < self.core.seq_len:
            pad_len = self.core.seq_len - x_enc.size(1)
            x_pad = x_enc[:, -1:, :].expand(-1, pad_len, -1)
            x_enc = torch.cat([x_enc, x_pad], dim=1)
        elif x_enc.size(1) > self.core.seq_len:
            x_enc = x_enc[:, : self.core.seq_len, :]

        pred = self.core(x_enc)
        pred = pred[:, : self.pred_len, :]

        for layer in self.refine_layers:
            B = pred.shape[0]
            flat = pred.reshape(B, -1)
            pred = pred + layer(flat).reshape(B, self.pred_len, self.enc_in)

        if labels is not None:
            loss = self.loss_fn(pred[..., 0:2], labels[..., 0:2]).mean((-1, -2))
            return pred, loss
        return pred


class ModelConfig(NamedTuple):
    seq_len: int = 60
    pred_len: int = 40
    enc_in: int = 4
    period_len: int = 40
    model_type: str = "mlp"
    d_model: int = 256
    refine_heads: int = 1
    refine_dim: int = 128


def default_config() -> dict:
    return ModelConfig()._asdict()


def build_model(config: dict) -> torch.nn.Module:
    settings = ModelConfig(**config)
    return SparseTSFModel(settings, settings.refine_heads, settings.refine_dim)


if __name__ == "__main__":
    from model.training import create_trainer, parse_training_args, training_config

    options = parse_training_args()
    cfg = training_config("model_SparseTSF", options)
    model_config = ModelConfig(
        seq_len=cfg.getint("seq_len"),
        pred_len=cfg.getint("pred_len"),
        enc_in=cfg.getint("state_dim"),
        period_len=cfg.getint("period_len"),
        model_type=cfg.section_model["model_type"],
        d_model=cfg.getint("d_model"),
        refine_heads=cfg.getint("refine_heads"),
        refine_dim=cfg.getint("refine_dim"),
    )
    model = build_model(model_config._asdict())
    trainer = create_trainer(model, cfg, model_config, warmup_steps=60)
    trainer.train()
