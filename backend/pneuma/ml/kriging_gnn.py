"""
Inductive spatio-temporal kriging: estimating pollution where nobody measures.

The problem. A city has tens of reference monitors and millions of places a
person can stand. Classical interpolation (IDW, ordinary kriging) treats the
field as isotropic and stationary, which atmospheric transport emphatically is
not: a station 3 km downwind of you tells you far more than one 1 km crosswind,
and the relationship inverts when the wind turns.

The approach. A graph attention network over the monitoring network, trained
*inductively* by random node masking: at every training step a random subset of
stations is hidden, the model must reconstruct them from the rest, and the loss
is computed only on the hidden ones. A model trained this way never sees the
target node's own history, so at inference it can be pointed at an arbitrary
coordinate - a street corner, a point on a commute - and produce an estimate.
This is the IGNNK training scheme (Wu et al., AAAI 2021) with an
atmospherically informed edge featurisation.

The edges are the interesting part. Each directed edge carries

    log separation distance
    sin/cos of the bearing from source node to target node
    the cosine of the angle between that bearing and the wind vector
      (i.e. "is the source upwind of me right now?")
    the transport time at the current wind speed
    the difference in site type (background / urban / traffic / industrial)
    the elevation difference

so the attention head can learn the anisotropy explicitly rather than having to
infer it from node features alone.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .layers import GatedResidualNetwork, GraphAttentionLayer

__all__ = ["KrigingConfig", "SpatioTemporalKrigingGNN", "build_edge_features"]

#: Site-type ordinal used as a node feature. Ordering runs from cleanest to
#: most source-influenced so the scalar encoding is monotone and meaningful.
SITE_TYPE_ORDINAL: dict[str, float] = {
    "background": 0.0,
    "suburban": 0.25,
    "urban": 0.5,
    "urban_traffic": 0.85,
    "urban_industrial": 1.0,
}

EDGE_FEATURE_DIM = 7


@dataclass
class KrigingConfig:
    n_node_features: int
    n_targets: int = 4
    hidden_size: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    #: History window fed to the temporal encoder, hours.
    history: int = 24
    target_names: tuple[str, ...] = ("pm2_5", "pm10", "no2", "o3")
    feature_names: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "KrigingConfig":
        raw = json.loads(text)
        for key in ("target_names", "feature_names"):
            if key in raw and raw[key] is not None:
                raw[key] = tuple(raw[key])
        return cls(**raw)


def build_edge_features(
    coordinates: np.ndarray,          # (n_nodes, 2) lat, lon
    elevations: np.ndarray | None,    # (n_nodes,) metres
    wind_speed_m_s: float,
    wind_from_deg: float,
    site_types: np.ndarray | None = None,  # (n_nodes,) ordinal 0-1
) -> np.ndarray:
    """
    Directed edge features of shape ``(n_nodes, n_nodes, EDGE_FEATURE_DIM)``.

    Entry ``[i, j]`` describes the relationship "node j informs node i".
    """
    n = coordinates.shape[0]
    lat = np.radians(coordinates[:, 0])
    lon = np.radians(coordinates[:, 1])
    lat0 = float(lat.mean())

    # Local equirectangular projection - accurate at city scale.
    x = (lon - lon.mean()) * math.cos(lat0) * 6371008.8
    y = (lat - lat.mean()) * 6371008.8

    dx = x[None, :] - x[:, None]   # from i to j
    dy = y[None, :] - y[:, None]
    distance = np.sqrt(dx**2 + dy**2)
    np.fill_diagonal(distance, 0.0)

    # Bearing from target i towards source j.
    bearing = (np.degrees(np.arctan2(dx, dy)) + 360.0) % 360.0
    wind_to = (wind_from_deg + 180.0) % 360.0

    # Positive when j lies upwind of i, i.e. air at j is heading towards i.
    upwind_alignment = np.cos(np.radians(bearing - wind_from))

    speed = max(wind_speed_m_s, 0.2)
    transport_hours = distance / (speed * 3600.0)

    if elevations is None:
        elevations = np.zeros(n)
    d_elev = elevations[None, :] - elevations[:, None]

    if site_types is None:
        site_types = np.full(n, 0.5)
    d_site = site_types[None, :] - site_types[:, None]

    features = np.stack(
        [
            np.log1p(distance / 1000.0),
            np.sin(np.radians(bearing)),
            np.cos(np.radians(bearing)),
            upwind_alignment,
            np.tanh(transport_hours),
            np.tanh(d_elev / 200.0),
            d_site,
        ],
        axis=-1,
    )
    return features.astype(np.float32)


class TemporalEncoder(nn.Module):
    """
    Dilated causal convolutions over each node's own recent history.

    A GRU would work, but dilated convolutions over a 24-hour window capture
    the diurnal structure with a fraction of the parameters and no sequential
    dependency, so the whole graph's histories encode in one batched pass.
    """

    def __init__(self, in_channels: int, hidden: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=3, padding=2, dilation=2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=4, dilation=4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=8, dilation=8),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, n_nodes, time, channels) -> (batch, n_nodes, hidden)."""
        b, n, t, c = x.shape
        h = self.net(x.reshape(b * n, t, c).transpose(1, 2))
        return self.pool(h).squeeze(-1).reshape(b, n, -1)


class SpatioTemporalKrigingGNN(nn.Module):
    def __init__(self, config: KrigingConfig):
        super().__init__()
        self.config = config
        h = config.hidden_size

        self.temporal = TemporalEncoder(config.n_node_features, h, config.dropout)
        self.static_proj = nn.Linear(4, h)  # lat, lon, elevation, site type
        self.merge = GatedResidualNetwork(2 * h, h, h, config.dropout)

        self.gat_layers = nn.ModuleList()
        for i in range(config.n_layers):
            self.gat_layers.append(
                GraphAttentionLayer(
                    in_features=h,
                    out_features=h // config.n_heads,
                    edge_features=EDGE_FEATURE_DIM,
                    n_heads=config.n_heads,
                    dropout=config.dropout,
                    concat=True,
                )
            )
        self.layer_norms = nn.ModuleList([nn.LayerNorm(h) for _ in range(config.n_layers)])

        self.head = nn.Sequential(
            GatedResidualNetwork(h, h, h, config.dropout),
            nn.Linear(h, config.n_targets),
        )

    def forward(
        self,
        history: torch.Tensor,     # (batch, n_nodes, time, n_features)
        static: torch.Tensor,      # (batch, n_nodes, 4)
        edge_attr: torch.Tensor,   # (batch, n_nodes, n_nodes, EDGE_FEATURE_DIM)
        observed_mask: torch.Tensor,  # (batch, n_nodes) True where the node is observed
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns predictions ``(batch, n_nodes, n_targets)`` and the mean
        attention matrix, which the API surfaces as "which stations informed
        this estimate".
        """
        # A masked node contributes no history of its own - this is what makes
        # the model inductive rather than transductive.
        masked_history = history * observed_mask[..., None, None]
        h = self.temporal(masked_history)
        h = self.merge(torch.cat([h, self.static_proj(static)], dim=-1))

        # Attention may only flow *from* observed nodes.
        block = ~observed_mask.unsqueeze(1).expand(-1, observed_mask.shape[1], -1)
        # Always allow self-loops on observed nodes so they are reconstructible.
        eye = torch.eye(
            observed_mask.shape[1], device=observed_mask.device, dtype=torch.bool
        ).unsqueeze(0)
        block = block & ~(eye & observed_mask.unsqueeze(1))

        attention = None
        for layer, norm in zip(self.gat_layers, self.layer_norms):
            out, attention = layer(h, edge_attr, block)
            h = norm(h + out)

        return self.head(h), attention

    # ------------------------------------------------------------------

    def save(self, directory: Path, scaler: dict | None = None) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / "kriging_gnn.pt")
        (directory / "kriging_config.json").write_text(self.config.to_json())
        if scaler is not None:
            (directory / "kriging_scaler.json").write_text(json.dumps(scaler, indent=2))

    @classmethod
    def load(cls, directory: Path, map_location: str = "cpu"):
        config = KrigingConfig.from_json((directory / "kriging_config.json").read_text())
        model = cls(config)
        model.load_state_dict(
            torch.load(directory / "kriging_gnn.pt", map_location=map_location)
        )
        model.eval()
        scaler_path = directory / "kriging_scaler.json"
        scaler = json.loads(scaler_path.read_text()) if scaler_path.exists() else {}
        return model, scaler
