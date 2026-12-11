"""Soft mixture of recurrent trajectory forecasters."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMExpert(nn.Module):
    """One recurrent encoder and autoregressive decoder."""

    def __init__(self, seq_len, pred_len, enc_in, c_out, hidden_dim=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.c_out = c_out
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Encoder LSTM
        self.encoder = nn.LSTM(
            enc_in, hidden_dim, num_layers,
            batch_first=True, bidirectional=False, dropout=dropout if num_layers > 1 else 0
        )

        # Decoder LSTM
        self.decoder = nn.LSTM(
            hidden_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=False, dropout=dropout if num_layers > 1 else 0
        )

        # Projection layer
        self.projection = nn.Linear(hidden_dim, c_out)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        encoder_output, (encoder_hidden, encoder_cell) = self.encoder(x_enc)

        decoder_input = encoder_output[:, [-1]]  # [B, 1, hidden_dim]
        decoder_hidden = encoder_hidden
        decoder_cell = encoder_cell

        decoder_outputs = []
        decoder_outputs.append(encoder_output[:, -1])

        for _ in range(1, self.pred_len):
            decoder_output, (decoder_hidden, decoder_cell) = self.decoder(
                decoder_input, (decoder_hidden, decoder_cell)
            )
            decoder_outputs.append(decoder_output[:, -1])
            decoder_input = decoder_output

        decoder_outputs = torch.stack(decoder_outputs, dim=1)

        # Projection: [B, pred_len, hidden_dim] -> [B, pred_len, c_out]
        output = self.projection(decoder_outputs)

        return output


class Model(nn.Module):
    """Combine all expert predictions using a learned softmax gate."""

    def __init__(self, configs):
        super().__init__()
        self.task_name = getattr(configs, 'task_name', 'long_term_forecast')
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        enc_in = configs.enc_in
        c_out = configs.c_out
        num_experts = getattr(configs, 'num_experts', 4)
        hidden_dim = getattr(configs, 'hidden_dim', 64)
        num_layers = getattr(configs, 'num_layers', 2)
        dropout = getattr(configs, 'dropout', 0.1)

        self.num_experts = num_experts

        self.router = nn.Sequential(
            nn.Linear(enc_in * configs.seq_len, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_experts),
        )

        self.experts = nn.ModuleList([
            LSTMExpert(
                configs.seq_len, configs.pred_len, enc_in, c_out,
                hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
            )
            for _ in range(num_experts)
        ])

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name not in ('short_term_forecast', 'long_term_forecast'):
            raise NotImplementedError

        B = x_enc.size(0)

        router_in = x_enc.reshape(B, -1)
        gate_logits = self.router(router_in)
        gate = F.softmax(gate_logits, dim=-1)  # [B, num_experts]

        out = 0.0
        for i, expert in enumerate(self.experts):
            expert_out = expert(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)

            out = out + gate[:, i : i + 1].unsqueeze(-1) * expert_out

        return out
