"""Task: train the recurrent encoder-decoder trajectory baseline."""

from typing import NamedTuple

import torch


class LSTMTrack(torch.nn.Module):
    """Forecast from the last encoder state using an autoregressive decoder."""

    def __init__(self, config):
        super().__init__()
        self.in_time_dim = config.in_time_dim
        self.out_time_dim = config.out_time_dim
        self.hidden_state_dim = config.hidden_state_dim
        self.encoder = torch.nn.LSTM(
            config.state_dim, config.hidden_state_dim, config.num_layers, batch_first=True
        )
        self.decoder = torch.nn.LSTM(
            config.hidden_state_dim, config.hidden_state_dim, config.num_layers, batch_first=True
        )
        self.projection = torch.nn.Linear(config.hidden_state_dim, config.state_dim)
        self.loss_model = torch.nn.MSELoss(reduction="none")

    def loss(self, pred, target):
        errors = self.loss_model(pred, target)
        return (errors[..., :2].sum(-1) + (errors[..., 2:4] * 1e-5).sum(-1)).sum(-1)

    def forward(self, samples, labels=None, *args, **kwargs):
        encoded, state = self.encoder(samples)
        outputs = [encoded[:, -1:]]
        for _ in range(1, self.out_time_dim):
            decoded, state = self.decoder(outputs[-1], state)
            outputs.append(decoded)
        prediction = self.projection(torch.cat(outputs, dim=1))
        if labels is None:
            return prediction
        return prediction, self.loss(prediction, labels)


class ModelConfig(NamedTuple):
    state_dim: int = 4
    in_time_dim: int = 60
    out_time_dim: int = 40
    num_layers: int = 1
    hidden_state_dim: int = 9


def default_config() -> dict:
    return ModelConfig()._asdict()


def build_model(config: dict) -> torch.nn.Module:
    return LSTMTrack(ModelConfig(**config))


if __name__ == "__main__":
    from model.training import create_trainer, parse_training_args, training_config

    options = parse_training_args()
    cfg = training_config("model_LSTM", options)
    model_config = ModelConfig(
        state_dim=cfg.getint("state_dim"),
        in_time_dim=cfg.getint("seq_len"),
        out_time_dim=cfg.getint("pred_len"),
    )
    model = build_model(model_config._asdict())
    trainer = create_trainer(model, cfg, model_config)
    trainer.train()
