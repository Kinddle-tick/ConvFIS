# SparseTSF: Lightweight and Robust Time Series Forecasting via Sparse Modeling
# GitHub: https://github.com/lss-1138/SparseTSF
# ICML 2024 Oral | TPAMI 2026

"""
Minimal standalone SparseTSF baseline. Only depends on PyTorch.
Input:  x (B, seq_len, C) - batch, sequence length, channels
Output: y (B, pred_len, C) - batch, prediction length, channels
"""

import torch
import torch.nn as nn


class SparseTSFConfig:
    """Minimal config for SparseTSF. Pass as configs=config."""
    def __init__(self, seq_len, pred_len, enc_in, period_len, model_type='linear', d_model=128):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.period_len = period_len
        self.model_type = model_type  # 'linear' or 'mlp'
        self.d_model = d_model


class SparseTSF(nn.Module):
    """
    SparseTSF: Cross-Period Sparse Forecasting for long-term time series.
    Ultra-lightweight (<1k params for linear variant).
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.period_len = configs.period_len
        self.model_type = configs.model_type
        self.d_model = getattr(configs, 'd_model', 128)
        assert self.model_type in ['linear', 'mlp']

        self.seg_num_x = self.seq_len // self.period_len
        self.seg_num_y = self.pred_len // self.period_len

        self.conv1d = nn.Conv1d(
            in_channels=1, out_channels=1,
            kernel_size=1 + 2 * (self.period_len // 2),
            stride=1, padding=self.period_len // 2, padding_mode="zeros", bias=False
        )

        if self.model_type == 'linear':
            self.linear = nn.Linear(self.seg_num_x, self.seg_num_y, bias=False)
        else:
            self.mlp = nn.Sequential(
                nn.Linear(self.seg_num_x, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.seg_num_y)
            )

    def forward(self, x):
        # x: (B, seq_len, C)
        batch_size = x.shape[0]
        seq_mean = torch.mean(x, dim=1).unsqueeze(1)
        x = (x - seq_mean).permute(0, 2, 1)  # (B, C, seq_len)

        x = self.conv1d(x.reshape(-1, 1, self.seq_len)).reshape(-1, self.enc_in, self.seq_len) + x
        x = x.reshape(-1, self.seg_num_x, self.period_len).permute(0, 2, 1)

        if self.model_type == 'linear':
            y = self.linear(x)
        else:
            y = self.mlp(x)

        y = y.permute(0, 2, 1).reshape(batch_size, self.enc_in, self.pred_len)
        y = y.permute(0, 2, 1) + seq_mean  # (B, pred_len, C)
        return y
