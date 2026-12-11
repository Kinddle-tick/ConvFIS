"""Architectures used in the MixTrack benchmark."""

from . import fuzzy_inference
from .MoE.MoE_LSTM import Model as MoELSTM
from .timeseries_model.model.DLinear import Model as DLinear
from .timeseries_model.model.SparseTSF import SparseTSF
from .timeseries_model.model.Transformer import Model as Transformer
from .timeseries_model.model.iTransformer import Model as iTransformer
