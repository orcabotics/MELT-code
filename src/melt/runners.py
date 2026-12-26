from __future__ import annotations

import torch
from mjlab.rl import MjlabOnPolicyRunner

from melt import action_api


class ActionApiRunnerMixin:
    def expected_action_api(self) -> dict:
        return action_api.for_env(self.env)

    def save(self, path: str, infos=None) -> None:
        infos = action_api.stamp(infos, self.expected_action_api())
        return super().save(path, infos)

    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location: str | None = None,
    ) -> dict:
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        action_api.check(loaded, self.expected_action_api(), where=path)
        return super().load(path, load_cfg, strict, map_location)


class PickPlaceOnPolicyRunner(ActionApiRunnerMixin, MjlabOnPolicyRunner):
    pass
