"""
Reusable neural building blocks, implemented from scratch in plain PyTorch.

Everything here could have come from a library. It is written out instead for
three reasons: the heavyweight forecasting and graph packages have brittle
Windows/CUDA build matrices that would make this project hard to reproduce; the
implementations are small enough to read and audit; and writing them out makes
the architectural choices explicit rather than hidden behind a config file.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "GatedLinearUnit",
    "AddNorm",
    "GatedResidualNetwork",
    "VariableSelectionNetwork",
    "InterpretableMultiHeadAttention",
    "QuantileLoss",
    "GraphAttentionLayer",
]


class GatedLinearUnit(nn.Module):
    """GLU: the gate that lets a TFT switch a whole pathway off."""

    def __init__(self, input_size: int, output_size: int | None = None, dropout: float = 0.1):
        super().__init__()
        output_size = output_size or input_size
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(input_size, output_size * 2)
        self.output_size = output_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout(x)
        value, gate = self.fc(x).chunk(2, dim=-1)
        return value * torch.sigmoid(gate)


class AddNorm(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.norm = nn.LayerNorm(size)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.norm(x + skip)


class GatedResidualNetwork(nn.Module):
    """
    The GRN from Lim et al. (2021), "Temporal Fusion Transformers for
    interpretable multi-horizon time series forecasting", IJF 37:1748-1764.

    Non-linear processing with a learned escape hatch: if a feature adds
    nothing, the gate closes and the block degenerates to the identity. That
    property is what lets a TFT be applied to a wide, mostly-uninformative
    covariate set without drowning.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int | None = None,
        dropout: float = 0.1,
        context_size: int | None = None,
    ):
        super().__init__()
        output_size = output_size or input_size
        self.input_size = input_size
        self.output_size = output_size

        self.fc1 = nn.Linear(input_size, hidden_size)
        self.context = (
            nn.Linear(context_size, hidden_size, bias=False) if context_size else None
        )
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.glu = GatedLinearUnit(hidden_size, output_size, dropout)
        self.add_norm = AddNorm(output_size)
        self.skip = (
            nn.Linear(input_size, output_size) if input_size != output_size else None
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        residual = self.skip(x) if self.skip is not None else x
        h = self.fc1(x)
        if self.context is not None and context is not None:
            h = h + self.context(context)
        h = F.elu(h)
        h = self.fc2(h)
        return self.add_norm(self.glu(h), residual)


class VariableSelectionNetwork(nn.Module):
    """
    Instance-wise soft feature selection.

    Produces a per-timestep probability distribution over the input variables
    and mixes their transformed representations accordingly. The weights are
    the model's own answer to "which driver mattered at this hour", and they go
    straight into the explainability panel rather than being reconstructed
    post-hoc.
    """

    def __init__(
        self,
        n_variables: int,
        input_size: int,
        hidden_size: int,
        dropout: float = 0.1,
        context_size: int | None = None,
    ):
        super().__init__()
        self.n_variables = n_variables
        self.hidden_size = hidden_size
        self.flattened_grn = GatedResidualNetwork(
            n_variables * input_size, hidden_size, n_variables, dropout, context_size
        )
        self.variable_grns = nn.ModuleList(
            [
                GatedResidualNetwork(input_size, hidden_size, hidden_size, dropout)
                for _ in range(n_variables)
            ]
        )

    def forward(
        self, x: torch.Tensor, context: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        ``x`` has shape (..., n_variables, input_size).
        Returns the mixed representation and the selection weights.
        """
        flat = x.flatten(start_dim=-2)
        weights = torch.softmax(self.flattened_grn(flat, context), dim=-1)
        transformed = torch.stack(
            [grn(x[..., i, :]) for i, grn in enumerate(self.variable_grns)], dim=-2
        )
        combined = (transformed * weights.unsqueeze(-1)).sum(dim=-2)
        return combined, weights


class InterpretableMultiHeadAttention(nn.Module):
    """
    Multi-head attention with a single shared value projection.

    Sharing V across heads means the head-averaged attention matrix is itself a
    valid explanation of which past timesteps the forecast leaned on - which
    ordinary multi-head attention, mixing different value subspaces, does not
    give you.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q = nn.ModuleList([nn.Linear(d_model, self.d_head, bias=False) for _ in range(n_heads)])
        self.k = nn.ModuleList([nn.Linear(d_model, self.d_head, bias=False) for _ in range(n_heads)])
        self.v = nn.Linear(d_model, self.d_head, bias=False)
        self.out = nn.Linear(self.d_head, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        value = self.v(v)
        heads, attentions = [], []
        for i in range(self.n_heads):
            qi, ki = self.q[i](q), self.k[i](k)
            scores = torch.matmul(qi, ki.transpose(-2, -1)) / math.sqrt(self.d_head)
            if mask is not None:
                scores = scores.masked_fill(mask, float("-inf"))
            attn = self.dropout(torch.softmax(scores, dim=-1))
            heads.append(torch.matmul(attn, value))
            attentions.append(attn)
        head_mean = torch.stack(heads, dim=0).mean(dim=0)
        attn_mean = torch.stack(attentions, dim=0).mean(dim=0)
        return self.out(self.dropout(head_mean)), attn_mean


class QuantileLoss(nn.Module):
    """
    Pinball loss over a set of quantiles.

    Point forecasts are the wrong output for this problem. "PM2.5 will be 90"
    invites a false sense of precision; "there is a 10 % chance it exceeds 180"
    is what should actually change whether someone cycles to work.
    """

    def __init__(self, quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)):
        super().__init__()
        self.quantiles = quantiles

    def forward(self, predictions: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # predictions: (batch, horizon, n_quantiles); target: (batch, horizon)
        target = target.unsqueeze(-1)
        errors = target - predictions
        q = torch.tensor(self.quantiles, device=predictions.device, dtype=predictions.dtype)
        losses = torch.maximum(q * errors, (q - 1.0) * errors)
        return losses.mean()


class GraphAttentionLayer(nn.Module):
    """
    Graph attention over a dense, edge-featured neighbourhood.

    Standard GAT scores attention from node features alone. Here the score also
    sees an edge feature vector, which carries the geometry that governs
    atmospheric transport between two sites: separation distance, the bearing
    between them, and the alignment of that bearing with the prevailing wind.
    Without those, the model cannot learn that an upwind station at 8 km is far
    more informative than a downwind one at 3 km.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        edge_features: int,
        n_heads: int = 4,
        dropout: float = 0.1,
        concat: bool = True,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.out_features = out_features
        self.concat = concat
        self.w = nn.Linear(in_features, out_features * n_heads, bias=False)
        self.edge_proj = nn.Linear(edge_features, out_features * n_heads, bias=False)
        self.attn_src = nn.Parameter(torch.empty(n_heads, out_features))
        self.attn_dst = nn.Parameter(torch.empty(n_heads, out_features))
        self.attn_edge = nn.Parameter(torch.empty(n_heads, out_features))
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)
        nn.init.xavier_uniform_(self.attn_edge)

    def forward(
        self,
        x: torch.Tensor,          # (batch, n_nodes, in_features)
        edge_attr: torch.Tensor,  # (batch, n_nodes, n_nodes, edge_features)
        mask: torch.Tensor | None = None,  # (batch, n_nodes, n_nodes) True = blocked
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = x.shape
        h = self.w(x).view(b, n, self.n_heads, self.out_features)
        e = self.edge_proj(edge_attr).view(b, n, n, self.n_heads, self.out_features)

        src = (h * self.attn_src).sum(-1)                    # (b, n, heads)
        dst = (h * self.attn_dst).sum(-1)                    # (b, n, heads)
        edge = (e * self.attn_edge).sum(-1)                  # (b, n, n, heads)

        scores = src.unsqueeze(2) + dst.unsqueeze(1) + edge  # (b, n, n, heads)
        scores = F.leaky_relu(scores, 0.2)
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(-1), float("-inf"))
        attn = self.dropout(torch.softmax(scores, dim=2))

        out = torch.einsum("bijh,bjhf->bihf", attn, h)
        if self.concat:
            out = out.reshape(b, n, self.n_heads * self.out_features)
        else:
            out = out.mean(dim=2)
        return out, attn.mean(dim=-1)
