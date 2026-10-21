"""Full-token attentive classification head."""

import torch
from torch import nn


class TokenHead(nn.Module):
    """Classifies a track from all of its pooled patch tokens.

    Tokens are projected, given a learned position embedding, mixed by one
    self-attention block, then read out by a single learned query with
    cross-attention.
    """

    def __init__(
        self,
        n_classes: int,
        n_tokens: int = 16 * 49,
        d_in: int = 768,
        d: int = 256,
    ) -> None:
        """Initialises the head.

        Args:
            n_classes: Number of output classes.
            n_tokens: Tokens per track (tubelets × pooled grid cells).
            d_in: Encoder token width.
            d: Head width.
        """
        super().__init__()
        self.inp = nn.Sequential(
            nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.Dropout(0.1)
        )
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d))
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d, 4, 2 * d, 0.1, batch_first=True, norm_first=True
            ),
            1,
            enable_nested_tensor=False,
        )
        self.q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(
            nn.LayerNorm(d), nn.Dropout(0.2), nn.Linear(d, n_classes)
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Returns class logits (batch, n_classes) for (batch, n, d_in)."""
        h = self.enc(self.inp(tokens) + self.pos)
        query = self.q.expand(len(h), -1, -1)
        return self.head(self.attn(query, h, h)[0][:, 0])
