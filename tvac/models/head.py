"""Full-token attentive classification head."""

from collections.abc import Sequence

import torch
from torch import nn

PHYSICS_DROPOUT = 0.2


class TokenHead(nn.Module):
    """Classifies a track from all of its pooled patch tokens.

    Tokens are projected, given a learned position embedding, mixed by one
    self-attention block, then read out by a single learned query with
    cross-attention. With `n_physics` > 0 the track's physics features join
    as one more token: signed-log transformed (sign(x)·log(1 + |x|), which
    tames heavy tails such as areas and speeds), robust-standardised
    (statistics set by `set_physics_norm` and saved with the weights),
    missing values zeroed with a mask, embedded by a small MLP. In training
    the token is replaced by a learned "no physics" token with probability
    `physics_dropout`, and each feature group is marked missing with
    probability `physics_group_dropout`; a track with no features at all
    always gets the "no physics" token.
    """

    def __init__(
        self,
        n_classes: int,
        n_tokens: int = 16 * 49,
        d_in: int = 768,
        d: int = 256,
        n_physics: int = 0,
        physics_dropout: float = PHYSICS_DROPOUT,
        physics_groups: Sequence[int] | None = None,
        physics_group_dropout: float = 0.0,
    ) -> None:
        """Initialises the head.

        Args:
            n_classes: Number of output classes.
            n_tokens: Tokens per track (tubelets × pooled grid cells).
            d_in: Encoder token width.
            d: Head width.
            n_physics: Physics features per track (0: no physics token).
            physics_dropout: Training probability of hiding the token.
            physics_groups: Group index of each physics feature.
            physics_group_dropout: Training probability of marking a group's
                features missing, per track and group.

        Raises:
            ValueError: If `physics_groups` does not give one group per
                feature, or group dropout is on without it.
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
        self.n_physics, self.physics_dropout = n_physics, physics_dropout
        self.physics_group_dropout = physics_group_dropout
        if physics_groups is not None and len(physics_groups) != n_physics:
            raise ValueError("physics_groups needs one group per feature")
        if physics_group_dropout > 0 and physics_groups is None:
            raise ValueError("group dropout needs one group per feature")
        groups = torch.as_tensor(
            [] if physics_groups is None else physics_groups, dtype=torch.long
        )
        self.register_buffer("physics_groups", groups, persistent=False)
        self.n_groups = int(groups.max()) + 1 if len(groups) else 0
        if n_physics:
            self.register_buffer("phys_center", torch.zeros(n_physics))
            self.register_buffer("phys_scale", torch.ones(n_physics))
            self.phys = nn.Sequential(
                nn.Linear(2 * n_physics, d), nn.GELU(), nn.Linear(d, d)
            )
            self.phys_type = nn.Parameter(torch.zeros(1, 1, d))
            self.phys_missing = nn.Parameter(torch.randn(1, 1, d) * 0.02)

    @staticmethod
    def _signed_log(x: torch.Tensor) -> torch.Tensor:
        return torch.sign(x) * torch.log1p(torch.abs(x))

    def set_physics_norm(self, features: torch.Tensor) -> None:
        """Sets the robust standardisation from training features.

        `features` is (n, n_physics), raw. After the signed log, the centre is
        the median and the scale the interquartile range / 1.349 (the
        standard deviation of a normal), ignoring missing values; a feature
        whose interquartile range is ~0 falls back to its standard deviation,
        then to 1.
        """
        x = self._signed_log(features.float())
        q = torch.nanquantile(
            x, torch.tensor([0.25, 0.5, 0.75], device=x.device), dim=0
        )
        iqr = (q[2] - q[0]) / 1.349
        mean = torch.nanmean(x, 0)
        std = torch.sqrt(torch.nanmean((x - mean) ** 2, 0))
        scale = torch.where(iqr > 1e-6, iqr, std)
        scale = torch.where(torch.nan_to_num(scale) > 1e-6, scale, 1.0)
        self.phys_center.copy_(torch.nan_to_num(q[1], nan=0.0))
        self.phys_scale.copy_(torch.nan_to_num(scale, nan=1.0))

    def _physics_token(self, physics: torch.Tensor, n: int) -> torch.Tensor:
        missing = self.phys_missing.expand(n, -1, -1)
        x = self._signed_log(physics.float().to(self.phys_center.device))
        known = torch.isfinite(x)
        if self.training and self.physics_group_dropout > 0:
            drop = torch.rand(n, self.n_groups, device=x.device)
            keep = drop >= self.physics_group_dropout
            known = known & keep[:, self.physics_groups]
        z = ((x - self.phys_center) / self.phys_scale).clamp(-5, 5)
        z = torch.where(known, z, torch.zeros_like(z))
        tok = (
            self.phys(torch.cat([z, known.float()], 1))[:, None]
            + self.phys_type
        )
        none = ~known.any(1)[:, None, None]
        if self.training and self.physics_dropout > 0:
            none = none | (
                torch.rand(n, 1, 1, device=tok.device) < self.physics_dropout
            )
        return torch.where(none, missing, tok)

    def forward(
        self, tokens: torch.Tensor, physics: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Class logits (batch, n_classes) for tokens (batch, n, d_in).

        `physics` (batch, n_physics), with NaN for missing features, is
        required by a head built with `n_physics` > 0 and refused otherwise.

        Raises:
            ValueError: If `physics` is given to a head without a physics
                token, or missing for one with it.
        """
        if bool(self.n_physics) != (physics is not None):
            raise ValueError(
                "physics features must be passed exactly when the head has a "
                f"physics token (n_physics={self.n_physics})"
            )
        h = self.inp(tokens) + self.pos
        if self.n_physics:
            h = torch.cat([h, self._physics_token(physics, len(h))], 1)
        h = self.enc(h)
        query = self.q.expand(len(h), -1, -1)
        return self.head(self.attn(query, h, h)[0][:, 0])
