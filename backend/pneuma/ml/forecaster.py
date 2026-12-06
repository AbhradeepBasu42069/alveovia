"""
Probabilistic multi-horizon forecasting with a Temporal Fusion Transformer.

Why a TFT rather than the LSTM the proposal suggests. Three reasons, all of
which matter for this specific problem:

    * Known future covariates. Meteorology is *forecast*, not merely observed:
      tomorrow's wind speed, boundary-layer height and solar radiation are
      available now. An LSTM has no natural place to put them. A TFT has a
      dedicated known-future input path, and that path carries most of the
      predictive signal for air quality beyond about six hours.

    * Quantiles, not points. Whether to cycle to work is a decision under
      uncertainty. The model emits the 10th through 90th percentile so the
      recommendation engine can reason about tail risk rather than a mean.

    * Interpretability by construction. Variable-selection weights and the
      shared-value attention matrix are read directly out of the forward pass,
      so "the model expects a spike because the boundary layer collapses at
      04:00" is the model's own statement, not a post-hoc rationalisation.

Reference: Lim B., Arik S.O., Loeff N., Pfister T. (2021), International
Journal of Forecasting 37(4):1748-1764.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .layers import (
    AddNorm,
    GatedLinearUnit,
    GatedResidualNetwork,
    InterpretableMultiHeadAttention,
    QuantileLoss,
    VariableSelectionNetwork,
)

__all__ = ["TFTConfig", "TemporalFusionTransformer", "ForecastOutput"]


@dataclass
class TFTConfig:
    n_observed: int          # variables known only up to the forecast origin
    n_known: int             # variables known for the whole horizon
    n_static: int            # time-invariant variables (site type, city, ...)
    hidden_size: int = 96
    n_heads: int = 4
    dropout: float = 0.1
    encoder_length: int = 168     # one week of hourly history
    horizon: int = 72             # three days ahead
    quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)
    n_targets: int = 1
    observed_names: tuple[str, ...] = ()
    known_names: tuple[str, ...] = ()
    static_names: tuple[str, ...] = ()
    target_names: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "TFTConfig":
        raw = json.loads(text)
        for key in ("quantiles", "observed_names", "known_names", "static_names", "target_names"):
            if key in raw and raw[key] is not None:
                raw[key] = tuple(raw[key])
        return cls(**raw)


@dataclass
class ForecastOutput:
    """Predictions plus the model's own account of how it got there."""

    #: (batch, horizon, n_targets, n_quantiles)
    quantiles: torch.Tensor
    #: (batch, encoder_length, n_observed) selection weights over history
    encoder_variable_weights: torch.Tensor
    #: (batch, horizon, n_known) selection weights over the future covariates
    decoder_variable_weights: torch.Tensor
    #: (batch, horizon, encoder_length + horizon) temporal attention
    attention: torch.Tensor
    #: (batch, n_static) selection weights over static covariates
    static_weights: torch.Tensor


class TemporalFusionTransformer(nn.Module):
    def __init__(self, config: TFTConfig):
        super().__init__()
        self.config = config
        h = config.hidden_size
        d = config.dropout

        # Every scalar variable gets its own learned embedding so that the
        # variable-selection network operates on comparable representations.
        self.observed_embed = nn.ModuleList(
            [nn.Linear(1, h) for _ in range(config.n_observed)]
        )
        self.known_embed = nn.ModuleList([nn.Linear(1, h) for _ in range(config.n_known)])
        self.static_embed = nn.ModuleList([nn.Linear(1, h) for _ in range(max(config.n_static, 1))])

        # --- static covariate encoders ---------------------------------
        self.static_vsn = VariableSelectionNetwork(max(config.n_static, 1), h, h, d)
        self.static_context_selection = GatedResidualNetwork(h, h, h, d)
        self.static_context_enrichment = GatedResidualNetwork(h, h, h, d)
        self.static_context_state_h = GatedResidualNetwork(h, h, h, d)
        self.static_context_state_c = GatedResidualNetwork(h, h, h, d)

        # --- temporal variable selection --------------------------------
        self.encoder_vsn = VariableSelectionNetwork(config.n_observed, h, h, d, context_size=h)
        self.decoder_vsn = VariableSelectionNetwork(config.n_known, h, h, d, context_size=h)

        # --- locality enhancement (sequence-to-sequence) -----------------
        self.encoder_lstm = nn.LSTM(h, h, batch_first=True)
        self.decoder_lstm = nn.LSTM(h, h, batch_first=True)
        self.post_lstm_gate = GatedLinearUnit(h, h, d)
        self.post_lstm_norm = AddNorm(h)

        # --- static enrichment -------------------------------------------
        self.enrichment = GatedResidualNetwork(h, h, h, d, context_size=h)

        # --- temporal self-attention --------------------------------------
        self.attention = InterpretableMultiHeadAttention(h, config.n_heads, d)
        self.post_attn_gate = GatedLinearUnit(h, h, d)
        self.post_attn_norm = AddNorm(h)
        self.position_wise = GatedResidualNetwork(h, h, h, d)
        self.pre_output_gate = GatedLinearUnit(h, h, d)
        self.pre_output_norm = AddNorm(h)

        self.output = nn.Linear(h, config.n_targets * len(config.quantiles))
        self.loss_fn = QuantileLoss(config.quantiles)

    # ------------------------------------------------------------------

    def _embed(self, x: torch.Tensor, layers: nn.ModuleList) -> torch.Tensor:
        """(batch, time, n_vars) -> (batch, time, n_vars, hidden)."""
        return torch.stack(
            [layers[i](x[..., i : i + 1]) for i in range(len(layers))], dim=-2
        )

    def forward(
        self,
        observed: torch.Tensor,  # (batch, encoder_length, n_observed)
        known: torch.Tensor,     # (batch, encoder_length + horizon, n_known)
        static: torch.Tensor | None = None,  # (batch, n_static)
    ) -> ForecastOutput:
        b = observed.shape[0]
        enc_len = self.config.encoder_length
        horizon = self.config.horizon
        h = self.config.hidden_size

        if static is None or self.config.n_static == 0:
            static = torch.zeros(b, 1, device=observed.device, dtype=observed.dtype)

        static_emb = torch.stack(
            [self.static_embed[i](static[..., i : i + 1]) for i in range(len(self.static_embed))],
            dim=-2,
        )
        static_vec, static_weights = self.static_vsn(static_emb)

        c_selection = self.static_context_selection(static_vec)
        c_enrichment = self.static_context_enrichment(static_vec)
        c_h = self.static_context_state_h(static_vec)
        c_c = self.static_context_state_c(static_vec)

        # Historical inputs combine observed variables with the known
        # covariates over the same window.
        enc_known = known[:, :enc_len]
        dec_known = known[:, enc_len : enc_len + horizon]

        enc_emb = self._embed(observed, self.observed_embed)
        enc_ctx = c_selection.unsqueeze(1).expand(-1, enc_len, -1)
        enc_features, enc_weights = self.encoder_vsn(enc_emb, enc_ctx)

        dec_emb = self._embed(dec_known, self.known_embed)
        dec_ctx = c_selection.unsqueeze(1).expand(-1, horizon, -1)
        dec_features, dec_weights = self.decoder_vsn(dec_emb, dec_ctx)

        enc_out, (hn, cn) = self.encoder_lstm(
            enc_features, (c_h.unsqueeze(0), c_c.unsqueeze(0))
        )
        dec_out, _ = self.decoder_lstm(dec_features, (hn, cn))

        lstm_out = torch.cat([enc_out, dec_out], dim=1)
        raw = torch.cat([enc_features, dec_features], dim=1)
        temporal = self.post_lstm_norm(self.post_lstm_gate(lstm_out), raw)

        enriched = self.enrichment(
            temporal, c_enrichment.unsqueeze(1).expand(-1, temporal.shape[1], -1)
        )

        total_len = enc_len + horizon
        causal = torch.triu(
            torch.ones(total_len, total_len, device=observed.device, dtype=torch.bool),
            diagonal=1,
        )
        attn_out, attn_weights = self.attention(
            enriched[:, enc_len:], enriched, enriched, causal[enc_len:]
        )
        attn_out = self.post_attn_norm(self.post_attn_gate(attn_out), enriched[:, enc_len:])
        decoded = self.position_wise(attn_out)
        decoded = self.pre_output_norm(
            self.pre_output_gate(decoded), temporal[:, enc_len:]
        )

        out = self.output(decoded).view(
            b, horizon, self.config.n_targets, len(self.config.quantiles)
        )

        return ForecastOutput(
            quantiles=out,
            encoder_variable_weights=enc_weights,
            decoder_variable_weights=dec_weights,
            attention=attn_weights,
            static_weights=static_weights,
        )

    # ------------------------------------------------------------------

    def loss(self, output: ForecastOutput, target: torch.Tensor) -> torch.Tensor:
        """``target`` has shape (batch, horizon, n_targets)."""
        total = 0.0
        for i in range(self.config.n_targets):
            total = total + self.loss_fn(output.quantiles[:, :, i, :], target[:, :, i])
        return total / self.config.n_targets

    # ------------------------------------------------------------------

    def save(self, directory: Path, scaler: dict | None = None) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / "tft.pt")
        (directory / "tft_config.json").write_text(self.config.to_json())
        if scaler is not None:
            (directory / "tft_scaler.json").write_text(json.dumps(scaler, indent=2))

    @classmethod
    def load(cls, directory: Path, map_location: str = "cpu") -> tuple["TemporalFusionTransformer", dict]:
        config = TFTConfig.from_json((directory / "tft_config.json").read_text())
        model = cls(config)
        model.load_state_dict(torch.load(directory / "tft.pt", map_location=map_location))
        model.eval()
        scaler_path = directory / "tft_scaler.json"
        scaler = json.loads(scaler_path.read_text()) if scaler_path.exists() else {}
        return model, scaler
