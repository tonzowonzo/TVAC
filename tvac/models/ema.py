"""Exponential moving average of trained parameters."""

import contextlib
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping

import torch


class Ema:
    """Keeps an EMA shadow copy of a list of parameters.

    With `warmup` the decay warms up as (1 + step) / (10 + step), capped at
    `decay`; without it the decay is `decay` from the first step.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        decay: float = 0.999,
        warmup: bool = True,
    ) -> None:
        """Initialises the shadow as a copy of `params`."""
        self.params = list(params)
        self.decay = decay
        self.warmup = warmup
        self.shadow = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def update(self, step: int) -> None:
        """Moves the shadow towards the current parameters."""
        if not self.shadow:
            return
        d = self.decay
        if self.warmup:
            d = min(d, (1 + step) / (10 + step))
        torch._foreach_lerp_(
            self.shadow, [p.detach() for p in self.params], 1 - d
        )

    @torch.no_grad()
    def swap(self) -> None:
        """Exchanges the parameters and the shadow in place."""
        for s, p in zip(self.shadow, self.params, strict=True):
            tmp = p.detach().clone()
            p.copy_(s)
            s.copy_(tmp)

    @contextlib.contextmanager
    def swapped(self) -> Iterator[None]:
        """Puts the EMA weights in place for the block, restoring on exit."""
        self.swap()
        try:
            yield
        finally:
            self.swap()

    def state_dict(self, names: Mapping[int, str]) -> dict[str, torch.Tensor]:
        """Shadow weights on the CPU, keyed by `names[id(param)]`."""
        return {
            names[id(p)]: s.detach().cpu()
            for p, s in zip(self.params, self.shadow, strict=True)
        }

    @torch.no_grad()
    def load_state_dict(
        self, state: Mapping[str, torch.Tensor], names: Mapping[int, str]
    ) -> None:
        """Restores shadow weights written by `state_dict`."""
        for p, s in zip(self.params, self.shadow, strict=True):
            s.copy_(state[names[id(p)]])
