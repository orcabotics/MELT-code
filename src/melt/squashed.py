from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rsl_rl.modules.distribution import Distribution
from torch.distributions import Normal


def log1m_tanh2(u: torch.Tensor) -> torch.Tensor:
    return 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))


class PreSquashGaussianDistribution(Distribution):
    def __init__(
        self,
        output_dim: int,
        init_std: float | list[float] | tuple[float, ...] = 0.6,
        std_range: tuple[float, float] = (0.02, 2.0),
        std_type: str = "scalar",
        learn_std: bool = True,
        entropy_samples: int = 4,
    ) -> None:
        super().__init__(output_dim)
        self.std_type = std_type
        init = torch.as_tensor(init_std, dtype=torch.float32).reshape(-1)
        if init.numel() == 1:
            init = init.expand(output_dim).clone()
        if init.numel() != output_dim:
            raise ValueError(
                f"init_std has {init.numel()} entries for {output_dim} outputs"
            )
        if std_type == "scalar":
            self.std_param = nn.Parameter(init, requires_grad=learn_std)
        elif std_type == "log":
            self.log_std_param = nn.Parameter(torch.log(init), requires_grad=learn_std)
        else:
            raise ValueError(
                f"Unknown standard deviation type: {std_type}. Should be 'scalar' or 'log'."
            )
        lo = (
            torch.as_tensor(std_range[0], dtype=torch.float32)
            .reshape(-1)
            .clamp_min(1e-6)
        )
        if lo.numel() == 1:
            lo = lo.expand(output_dim).clone()
        if lo.numel() != output_dim:
            raise ValueError(
                f"std_range[0] has {lo.numel()} entries for {output_dim} outputs"
            )
        self.register_buffer("std_min", lo)
        self.std_min_filled_on_load = False
        self.std_range = [float(lo.min()), float(std_range[1])]
        self.log_std_range = [
            float(np.log(self.std_range[0])),
            float(np.log(self.std_range[1])),
        ]
        self.entropy_samples = int(entropy_samples)
        self._normal: Normal | None = None
        Normal.set_default_validate_args(False)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        key = prefix + "std_min"
        if key not in state_dict:
            state_dict[key] = self.std_min.detach().clone()
            self.std_min_filled_on_load = True
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _std(self) -> torch.Tensor:
        if self.std_type == "scalar":
            return torch.maximum(self.std_param, self.std_min).clamp(
                max=self.std_range[1]
            )
        return torch.maximum(
            torch.exp(self.log_std_param.clamp(max=self.log_std_range[1])), self.std_min
        )

    def update(self, mlp_output: torch.Tensor) -> None:
        self._normal = Normal(mlp_output, self._std())

    def sample(self) -> torch.Tensor:
        u = self._normal.sample()
        return u

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return mlp_output

    def as_deterministic_output_module(self) -> nn.Module:
        return nn.Identity()

    @property
    def input_dim(self) -> int:
        return self.output_dim

    @property
    def mean(self) -> torch.Tensor:
        return self._normal.mean

    @property
    def std(self) -> torch.Tensor:
        return self._normal.stddev

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        return self._normal.log_prob(outputs).sum(dim=-1)

    @property
    def entropy(self) -> torch.Tensor:
        n = self._normal
        u = n.rsample((self.entropy_samples,))
        return n.entropy().sum(dim=-1) + log1m_tanh2(u).mean(dim=0).sum(dim=-1)

    @property
    def params(self) -> tuple[torch.Tensor, ...]:
        return (self._normal.mean, self._normal.stddev)

    def kl_divergence(self, old_params, new_params) -> torch.Tensor:
        old_mean, old_std = old_params
        new_mean, new_std = new_params
        return torch.distributions.kl_divergence(
            Normal(old_mean, old_std), Normal(new_mean, new_std)
        ).sum(dim=-1)
