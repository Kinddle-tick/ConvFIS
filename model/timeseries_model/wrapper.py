"""Adapt a time-series model to trajectory forecasting."""

import torch
from torch import nn


class ForecastWrapper(nn.Module):
    def __init__(self, tfmodel: nn.Module):
        super().__init__()
        self.tfmodel = tfmodel
        self.loss_model = nn.MSELoss(reduction="none")
        self.input_len = tfmodel.seq_len
        self.pred_len = tfmodel.pred_len

    def forward(self, samples, labels=None, *args_, flg_train=True, **kwargs):
        padding = samples.new_zeros(samples.size(0), self.pred_len, samples.size(-1))
        decoder_input = torch.cat((samples, padding), dim=1)
        differences = self.tfmodel(samples, None, decoder_input, None, mask=None)
        prediction = samples[..., -1:, :] + differences[..., -self.pred_len:, :]
        if labels is None:
            return prediction
        return prediction, self.loss(prediction, labels)

    def loss(self, pred, target):
        return self.loss_model(pred[..., :2], target[..., :2]).mean((-1, -2))

    def configure_optimizers(self):
        return torch.optim.AdamW(self.tfmodel.parameters())
