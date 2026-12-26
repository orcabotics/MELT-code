from __future__ import annotations

import dataclasses

import torch


@dataclasses.dataclass(frozen=True)
class TargetProcessCfg:
    visible_held: tuple[float, float] = (0.10, 0.85)
    visible_approach: tuple[float, float] = (0.15, 0.90)
    mean_gap_held: tuple[float, float] = (20.0, 120.0)
    mean_gap_approach: tuple[float, float] = (15.0, 110.0)
    confirm_frames: int = 3
    enabled: bool = True


class TargetProcess:
    def __init__(self, cfg: TargetProcessCfg, num_envs: int, device) -> None:
        self.cfg = cfg
        self.device = device
        z = torch.zeros(num_envs, device=device)
        self.visible = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.confirm = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._p_lose_held = z.clone()
        self._p_recover_held = z.clone()
        self._p_lose_appr = z.clone()
        self._p_recover_appr = z.clone()
        self.reset()

    @staticmethod
    def _rates(visible: torch.Tensor, mean_gap: torch.Tensor):
        v = visible.clamp(1e-3, 1.0 - 1e-3)
        g = mean_gap.clamp_min(1.0)
        mean_visible = (v / (1.0 - v) * g).clamp_min(1.0)
        return 1.0 / mean_visible, 1.0 / g

    def _draw(self, lo_hi, n):
        lo, hi = lo_hi
        return torch.rand(n, device=self.device) * (hi - lo) + lo

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.visible.numel(), device=self.device)
        env_ids = env_ids.to(self.device)
        n = int(env_ids.numel())
        if n == 0:
            return
        c = self.cfg
        pl, pr = self._rates(
            self._draw(c.visible_held, n), self._draw(c.mean_gap_held, n)
        )
        self._p_lose_held[env_ids], self._p_recover_held[env_ids] = pl, pr
        pl, pr = self._rates(
            self._draw(c.visible_approach, n), self._draw(c.mean_gap_approach, n)
        )
        self._p_lose_appr[env_ids], self._p_recover_appr[env_ids] = pl, pr
        self.visible[env_ids] = True
        self.confirm[env_ids] = 0

    def step(self, held: torch.Tensor) -> torch.Tensor:
        p_lose = torch.where(held, self._p_lose_held, self._p_lose_appr)
        p_recover = torch.where(held, self._p_recover_held, self._p_recover_appr)
        u = torch.rand_like(p_lose)
        n = int(self.cfg.confirm_frames)
        lost = self.visible & (u < p_lose)
        counting = (~self.visible) & (self.confirm > 0)
        self.confirm = torch.where(counting, self.confirm - 1, self.confirm)
        became = counting & (self.confirm == 0)
        idle = (~self.visible) & (self.confirm == 0) & ~became
        start = idle & (u < p_recover)
        self.confirm = torch.where(
            start, torch.full_like(self.confirm, n), self.confirm
        )
        self.visible = (self.visible & ~lost) | became | (start & (n <= 0))
        self.confirm = torch.where(lost, torch.zeros_like(self.confirm), self.confirm)
        return self.visible
