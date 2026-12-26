"""Recurrent visual actor with a 256-dimensional MELT observation."""

from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import RNN, HiddenState
from tensordict import TensorDict

from melt.encoder import build as build_encoder


class SetRecurrentModel(MLPModel):
    is_recurrent: bool = True

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        cnn_cfg: dict,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        rnn_type: str = "gru",
        rnn_hidden_dim: int = 256,
        rnn_num_layers: int = 1,
    ) -> None:
        self.latent_dim = int(rnn_hidden_dim)
        self.obs_groups_nd: list[str] = []
        self.obs_shapes_nd: list[tuple[int, ...]] = []
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims,
            activation,
            obs_normalization,
            distribution_cfg,
        )
        if not self.obs_groups_nd:
            raise ValueError(
                "SetRecurrentModel needs at least one point-set or image group"
            )
        self.encoder_spec = {g: dict(cnn_cfg[g]) for g in self.obs_groups_nd}
        self.encoders = nn.ModuleDict(
            {
                g: build_encoder(self.encoder_spec[g], shape)
                for g, shape in zip(self.obs_groups_nd, self.obs_shapes_nd)
            }
        )
        with torch.no_grad():
            device = next(self.mlp.parameters()).device
            self.encoders.to(device)
            rnn_input_dim = int(self._encode(obs.to(device)).shape[-1])
        self.rnn = RNN(rnn_input_dim, rnn_hidden_dim, rnn_num_layers, rnn_type)

    def _get_obs_dim(
        self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str
    ):
        groups_1d, dim_1d = [], 0
        for g in obs_groups[obs_set]:
            shape = tuple(obs[g].shape)
            if len(shape) == 2:
                groups_1d.append(g)
                dim_1d += shape[-1]
            elif len(shape) in (3, 4):
                self.obs_groups_nd.append(g)
                self.obs_shapes_nd.append(shape[1:])
            else:
                raise ValueError(f"unsupported observation shape for {g}: {shape}")
        return groups_1d, dim_1d

    def _get_latent_dim(self) -> int:
        return self.latent_dim

    def _encode(self, obs):
        latent = MLPModel.get_latent(self, obs)
        x = obs["camera"]
        flat = x.reshape(-1, 512, 7)
        enc = self.encoders["camera"]
        assert self.obs_groups[0] == "proprio" and obs["proprio"].shape[-1] == 36
        indices = self.encoder_spec["camera"]["context_indices"]
        context = latent[..., indices].reshape(-1, len(indices))
        parts = [
            enc(flat[i : i + 512], context[i : i + 512])
            for i in range(0, len(flat), 512)
        ]
        visual = torch.cat(parts).reshape(*x.shape[:-2], 256)
        return torch.cat((latent, visual), -1)

    def get_latent(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
    ) -> torch.Tensor:
        return self.rnn(self._encode(obs), masks, hidden_state).squeeze(0)

    def reset(
        self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> None:
        self.rnn.reset(dones, hidden_state)

    def get_hidden_state(self) -> HiddenState:
        return self.rnn.hidden_state

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        self.rnn.detach_hidden_state(dones)
