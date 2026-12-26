from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.utils.lab_api.string import resolve_matching_names_values


def apply_plant(
    commanded: torch.Tensor,
    prev_effective: torch.Tensor,
    delay_buf: list[torch.Tensor],
    response_scale: float,
    deadband: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if delay_buf:
        delay_buf.append(commanded.clone())
        commanded = delay_buf.pop(0)
    step = commanded - prev_effective
    held = torch.zeros((), device=step.device)
    if deadband > 0.0:
        mask = step.abs() < deadband
        held = mask.sum()
        step = torch.where(mask, torch.zeros_like(step), step)
    if response_scale != 1.0:
        step = step * response_scale
    return prev_effective + step, held


@dataclass(kw_only=True)
class RandomizedPlantHookCfg:
    latency_weights: tuple[float, ...] = (0.15, 0.55, 0.30)
    hold_weights: tuple[float, ...] = (0.15, 0.70, 0.15)
    response_range: tuple[float, float] = (0.70, 1.0)
    deadband_range: tuple[float, float] = (0.0, 0.004)

    def build(self, action_term) -> "RandomizedPlantHook":
        return RandomizedPlantHook(self, action_term)


class RandomizedPlantHook:
    def __init__(self, cfg: RandomizedPlantHookCfg, action_term) -> None:
        self.cfg = cfg
        self._action_term = action_term
        self.device = action_term.device
        self._shape = action_term._default.shape
        self._latency_probs = self._validate_weights(
            cfg.latency_weights, "latency_weights"
        )
        self._hold_probs = self._validate_weights(cfg.hold_weights, "hold_weights")
        self._max_latency = len(cfg.latency_weights) - 1
        self._history = torch.empty(
            self._max_latency + 1, *self._shape, device=self.device
        )
        self._cursor = 0
        n = self._shape[0]
        self.latency = torch.zeros(n, dtype=torch.long, device=self.device)
        self.hold_steps = torch.ones(n, dtype=torch.long, device=self.device)
        self._countdown = torch.zeros(n, dtype=torch.long, device=self.device)
        self.response = torch.ones(n, 1, device=self.device)
        self.deadband = torch.zeros(n, 1, device=self.device)
        self._held = action_term._default.clone()
        self._previous = action_term._default.clone()
        self.reset(None)

    @staticmethod
    def _validate_weights(values: tuple[float, ...], name: str) -> torch.Tensor:
        if not values or any(float(x) < 0.0 for x in values) or sum(values) <= 0.0:
            raise ValueError(f"{name} must be non-negative and have positive mass")
        return torch.tensor(values, dtype=torch.float32) / float(sum(values))

    def _sample_category(self, probs: torch.Tensor, n: int) -> torch.Tensor:
        return torch.multinomial(probs, n, replacement=True).to(self.device)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            ids = torch.arange(self._shape[0], device=self.device)
        elif isinstance(env_ids, slice):
            ids = torch.arange(self._shape[0], device=self.device)[env_ids]
        else:
            ids = env_ids.to(self.device, dtype=torch.long)
        n = int(ids.numel())
        if n == 0:
            return
        self.latency[ids] = self._sample_category(self._latency_probs, n)
        self.hold_steps[ids] = 1 + self._sample_category(self._hold_probs, n)
        self._countdown[ids] = 0
        lo, hi = self.cfg.response_range
        self.response[ids] = lo + (hi - lo) * torch.rand(n, 1, device=self.device)
        lo, hi = self.cfg.deadband_range
        self.deadband[ids] = lo + (hi - lo) * torch.rand(n, 1, device=self.device)
        posture = self._action_term._previous_target[ids]
        self._previous[ids] = posture
        self._held[ids] = posture
        for slot in self._history:
            slot[ids] = posture

    def __call__(self, target: torch.Tensor, action_term) -> torch.Tensor:
        fresh = self._countdown <= 0
        self._held.copy_(torch.where(fresh[:, None], target, self._held))
        self._countdown.copy_(
            torch.where(fresh, self.hold_steps - 1, self._countdown - 1)
        )
        self._history[self._cursor].copy_(self._held)
        rows = (self._cursor - self.latency) % self._history.shape[0]
        envs = torch.arange(self._shape[0], device=self.device)
        delayed = self._history[rows, envs]
        self._cursor = (self._cursor + 1) % self._history.shape[0]
        delta = delayed - self._previous
        delta = torch.where(delta.abs() < self.deadband, 0.0, delta)
        effective = self._previous + self.response * delta
        self._previous.copy_(effective)
        return effective


@dataclass(kw_only=True)
class RateLimitedJointPositionActionCfg(JointPositionActionCfg):
    velocity_limit: dict[str, float] | None = None
    bounded: bool = False
    delta: bool = False
    slew_scale: float = 1.0
    accel_limit: float | None = None
    lowpass_hz: float | None = None
    interp: str = "linear"
    latency_steps: int = 0
    response_scale: float = 1.0
    deadband: float = 0.0
    command_hooks: tuple = ()

    def build(self, env) -> "RateLimitedJointPositionAction":
        return RateLimitedJointPositionAction(self, env)


class RateLimitedJointPositionAction(JointPositionAction):
    cfg: RateLimitedJointPositionActionCfg

    def __init__(self, cfg: RateLimitedJointPositionActionCfg, env) -> None:
        super().__init__(cfg=cfg, env=env)
        self._substeps = max(int(env.cfg.decimation), 1)
        self._substep = 0
        limits = torch.full((self._num_targets,), float("inf"), device=self.device)
        if cfg.velocity_limit:
            index_list, name_list, value_list = resolve_matching_names_values(
                cfg.velocity_limit, self._target_names
            )
            if not index_list:
                raise ValueError(
                    f"velocity_limit {list(cfg.velocity_limit)} matched none of "
                    f"the controlled joints {self._target_names}."
                )
            limits[index_list] = torch.tensor(value_list, device=self.device)
        self._dt = float(env.step_dt)
        self._max_step = limits * self._dt * float(cfg.slew_scale)
        self._default = self._entity.data.default_joint_pos[:, self._target_ids].clone()
        self._previous_target = self._default.clone()
        self._bounded = bool(cfg.bounded)
        self._delta = bool(cfg.delta)
        if self._delta and not self._bounded:
            raise ValueError("delta actions need the bounded convention (a = tanh(u))")
        if self._delta and cfg.clip is None:
            raise ValueError(
                "delta actions need a clip range: the integrated target has no other bound"
            )
        self._ramp_from = self._default.clone()
        if cfg.interp not in ("linear", "cubic"):
            raise ValueError(f"interp must be 'linear' or 'cubic', got {cfg.interp!r}")
        self._cubic = cfg.interp == "cubic"
        self._prev_cmd_vel = torch.zeros_like(self._default)
        self._prev_cmd_acc = torch.zeros_like(self._default)
        self._max_accel_step = (
            None if cfg.accel_limit is None else float(cfg.accel_limit) * self._dt
        )
        if cfg.lowpass_hz is None:
            self._lp_alpha = None
        else:
            tau = 1.0 / (2.0 * torch.pi * float(cfg.lowpass_hz))
            self._lp_alpha = self._dt / (self._dt + tau)
        self._lp_state = self._default.clone()
        self.stats = {
            k: torch.zeros((), device=self.device)
            for k in (
                "steps",
                "elements",
                "clipped_slew",
                "clipped_accel",
                "moved_lowpass",
            )
        }
        self.cmd_vel = torch.zeros_like(self._default)
        self.cmd_acc = torch.zeros_like(self._default)
        self.cmd_jerk = torch.zeros_like(self._default)
        self._latency = max(int(cfg.latency_steps), 0)
        self._delay_buf = (
            [self._default.clone() for _ in range(self._latency)]
            if self._latency
            else []
        )
        self._response_scale = float(cfg.response_scale)
        self._deadband = float(cfg.deadband)
        self._prev_effective = self._default.clone()
        self._plant_active = bool(
            self._latency or self._response_scale != 1.0 or self._deadband > 0.0
        )
        self.stats["held_deadband"] = torch.zeros((), device=self.device)
        self._hooks = tuple(h.build(self) for h in (cfg.command_hooks or ()))
        self._prev_hooked = self._default.clone()

    def set_plant(
        self,
        *,
        latency_steps: int | None = None,
        response_scale: float | None = None,
        deadband: float | None = None,
        lowpass_hz: float | None = -1.0,
    ) -> None:
        if latency_steps is not None:
            n = max(int(latency_steps), 0)
            if n != self._latency:
                self._latency = n
                self._delay_buf = [self._prev_effective.clone() for _ in range(n)]
        if response_scale is not None:
            self._response_scale = float(response_scale)
        if deadband is not None:
            self._deadband = float(deadband)
        if lowpass_hz != -1.0:
            if lowpass_hz is None:
                self._lp_alpha = None
            else:
                tau = 1.0 / (2.0 * torch.pi * float(lowpass_hz))
                self._lp_alpha = self._dt / (self._dt + tau)
        self._plant_active = bool(
            self._latency or self._response_scale != 1.0 or self._deadband > 0.0
        )

    @property
    def plant(self) -> dict:
        return {
            "latency_steps": self._latency,
            "response_scale": self._response_scale,
            "deadband": self._deadband,
            "lowpass_alpha": self._lp_alpha,
        }

    @property
    def joint_pos(self) -> torch.Tensor:
        return self._entity.data.joint_pos[:, self._target_ids]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self._entity.data.joint_vel[:, self._target_ids]

    @property
    def servo_error(self) -> torch.Tensor:
        return (
            self._entity.data.joint_pos[:, self._target_ids]
            - self._entity.data.joint_pos_target[:, self._target_ids]
        )

    @property
    def max_step(self) -> torch.Tensor:
        return self._max_step

    def process_actions(self, actions: torch.Tensor) -> None:
        if self._bounded:
            if not bool(torch.isfinite(actions).all()):
                raise ValueError("non-finite pre-squash action reached the action term")
            actions = torch.tanh(actions)
        super().process_actions(actions)
        target = self._processed_actions
        if self._delta:
            target = self._previous_target + self._raw_actions * self._max_step
            target = torch.clamp(
                target, min=self._clip[:, :, 0], max=self._clip[:, :, 1]
            )
        if self._lp_alpha is not None:
            filtered = self._lp_state + self._lp_alpha * (target - self._lp_state)
            self.stats["moved_lowpass"] += ((filtered - target).abs() > 1e-9).sum()
            target = filtered
            self._lp_state.copy_(filtered)
        delta = target - self._previous_target
        if self._max_accel_step is not None:
            vel = delta / self._dt
            lo = self._prev_cmd_vel - self._max_accel_step
            hi = self._prev_cmd_vel + self._max_accel_step
            bound = vel.clamp(lo, hi)
            self.stats["clipped_accel"] += ((bound - vel).abs() > 1e-9).sum()
            delta = bound * self._dt
        clipped = delta.clamp(-self._max_step, self._max_step)
        self.stats["clipped_slew"] += ((clipped - delta).abs() > 1e-6).sum()
        delta = clipped
        self._processed_actions = self._previous_target + delta
        vel = delta / self._dt
        acc = (vel - self._prev_cmd_vel) / self._dt
        self.cmd_jerk = (acc - self._prev_cmd_acc) / self._dt
        self.cmd_vel, self.cmd_acc = vel, acc
        self._prev_cmd_vel.copy_(vel)
        self._prev_cmd_acc.copy_(acc)
        self.stats["steps"] += 1
        self.stats["elements"] += delta.numel()
        self._ramp_from.copy_(self._previous_target)
        self._previous_target.copy_(self._processed_actions)
        if self._plant_active:
            effective, held = apply_plant(
                self._processed_actions,
                self._prev_effective,
                self._delay_buf,
                self._response_scale,
                self._deadband,
            )
            self.stats["held_deadband"] += held
            self._ramp_from.copy_(self._prev_effective)
            self._prev_effective.copy_(effective)
            self._processed_actions = effective
        if self._hooks:
            hooked = self._processed_actions
            for hook in self._hooks:
                hooked = hook(hooked, self)
            self._ramp_from.copy_(self._prev_hooked)
            self._prev_hooked.copy_(hooked)
            self._processed_actions = hooked
        self._substep = 0

    def apply_actions(self) -> None:
        self._substep = min(self._substep + 1, self._substeps)
        alpha = self._substep / self._substeps
        if self._cubic:
            alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        target = self._ramp_from + (self._processed_actions - self._ramp_from) * alpha
        encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
        self._entity.set_joint_position_target(
            target - encoder_bias, joint_ids=self._target_ids
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self._previous_target[env_ids] = self._entity.data.joint_pos[env_ids][
            :, self._target_ids
        ]
        self._ramp_from[env_ids] = self._previous_target[env_ids]
        self._processed_actions[env_ids] = self._previous_target[env_ids]
        self._lp_state[env_ids] = self._previous_target[env_ids]
        self._prev_effective[env_ids] = self._previous_target[env_ids]
        for slot in self._delay_buf:
            slot[env_ids] = self._previous_target[env_ids]
        self._prev_cmd_vel[env_ids] = 0.0
        self._prev_cmd_acc[env_ids] = 0.0
        self._prev_hooked[env_ids] = self._previous_target[env_ids]
        for hook in self._hooks:
            hook.reset(env_ids)
