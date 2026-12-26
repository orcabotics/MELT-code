from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch
import torch.nn.functional as F
from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply_inverse,
    quat_conjugate,
    quat_mul,
    sample_uniform,
)

from melt import depth_noise, layout, objects, shapes
from melt import target_process as tproc

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.viewer.viewer import DebugVisualizer
FINGERTIP_DROP_M = 0.0123


def sector_sample(
    count: int,
    radius_range: tuple[float, float],
    angle_range: tuple[float, float],
    device: str | torch.device,
) -> torch.Tensor:
    lo, hi = radius_range
    u = sample_uniform(0.0, 1.0, (count,), device=device)
    radius = torch.sqrt(lo * lo + u * (hi * hi - lo * lo))
    angle = sample_uniform(angle_range[0], angle_range[1], (count,), device=device)
    return torch.stack([radius * torch.cos(angle), radius * torch.sin(angle)], dim=-1)


def sector_violation(
    xy: torch.Tensor,
    radius_range: tuple[float, float],
    angle_range: tuple[float, float],
) -> torch.Tensor:
    radius = torch.norm(xy, dim=-1)
    radial = (radius_range[0] - radius).clamp_min(0.0) + (
        radius - radius_range[1]
    ).clamp_min(0.0)
    angle = torch.atan2(xy[:, 1], xy[:, 0])
    over = (angle_range[0] - angle).clamp_min(0.0) + (angle - angle_range[1]).clamp_min(
        0.0
    )
    return radial + radius * over


@dataclass(kw_only=True)
class PickCommandCfg(CommandTermCfg):
    object_name: str = "object"
    object_names: tuple[str, ...] = ()
    pad_sensor_names: tuple[str, ...] = ()
    robot_name: str = "robot"
    pad_sensor_name: str = "pad_contact"
    grasp_site: str = "grasp_site"
    spawn_radius: tuple[float, float] = (0.24, 0.46)
    spawn_angle: tuple[float, float] = layout.rotate_angle_range((-0.14, 0.73))
    spawn_clearance_m: float = 0.09
    spawn_object_gap: float = 0.012
    stray_radius: tuple[float, float] = (0.10, 0.62)
    redraw_on_place: tuple[str, ...] = ()
    reshape_on_place: bool = False
    spawn_attempts: int = 6
    bin_center: tuple[float, float] = objects.BIN_CENTER
    bin_inner: tuple[float, float] = objects.BIN_INNER
    bin_rim_z: float = 0.060
    release_clearance_m: float = 0.055
    place_margin_m: float = 0.012
    grasp_force_n: float = 0.4
    grasp_lift_m: float = 0.018
    grasp_rel_vel: float = 0.12
    grasp_reach_m: float = 0.09
    grasp_dwell: int = 3
    place_settle_vel: float = 0.06
    place_dwell: int = 5
    drop_penalty_height: float = 0.05

    def build(self, env: "ManagerBasedRlEnv") -> "PickCommand":
        return PickCommand(self, env)


class PickCommand(CommandTerm):
    cfg: PickCommandCfg

    def __init__(self, cfg: PickCommandCfg, env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        self._robot: Entity = env.scene[cfg.robot_name]
        self._names = tuple(cfg.object_names) or (cfg.object_name,)
        self._objects: list[Entity] = [env.scene[n] for n in self._names]
        pad_names = tuple(cfg.pad_sensor_names) or (cfg.pad_sensor_name,)
        assert len(pad_names) == len(self._names), (
            f"{len(self._names)} objects but {len(pad_names)} pad sensors"
        )
        self._pads_all = [env.scene[n] for n in pad_names]
        self._site = self._robot.find_sites((cfg.grasp_site,))[0][0]
        self._geom_table = torch.tensor(
            [
                [
                    int(o.indexing.geom_ids[i])
                    for i in o.find_geoms(objects.OBJECT_GEOMS, preserve_order=True)[0]
                ]
                for o in self._objects
            ],
            dtype=torch.long,
            device=self.device,
        )
        zeros = torch.zeros(self.num_envs, device=self.device)
        self.grasped = zeros.clone().bool()
        self.placed = zeros.clone().bool()
        self.just_grasped = zeros.clone()
        self.just_placed = zeros.clone()
        self._shape_terms: dict[int, object | None] = {}
        self.objects_placed = zeros.clone()
        self._grasp_count = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._place_count = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._knock_count = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._knocked = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._grasp_paid = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.target = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._cleared = torch.zeros(
            self.num_envs, len(self._names), dtype=torch.bool, device=self.device
        )
        self._rows = torch.arange(self.num_envs, device=self.device)
        self.table_clears = torch.zeros(self.num_envs, device=self.device)
        self.objects_strayed = torch.zeros(self.num_envs, device=self.device)
        self._retarget_pending = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.grasp_attempts = torch.zeros(self.num_envs, device=self.device)
        self.knocked_in = torch.zeros(self.num_envs, device=self.device)
        self._resetting = False
        origin = env.scene.env_origins
        center = torch.tensor(cfg.bin_center, device=self.device)
        self._drop_local = torch.zeros(self.num_envs, 3, device=self.device)
        self._drop_local[:, :2] = center
        self._drop_local[:, 2] = cfg.bin_rim_z + cfg.release_clearance_m
        del origin
        self.metrics["objects_placed"] = self.objects_placed
        self.metrics["grasp_rate"] = zeros.clone()
        self.metrics["drop_error"] = zeros.clone()
        self.metrics["grasp_attempts"] = self.grasp_attempts
        self.metrics["knocked_in"] = self.knocked_in
        if self.num_objects > 1:
            self.metrics["table_clears"] = self.table_clears
            self.metrics["objects_strayed"] = self.objects_strayed

    @property
    def num_objects(self) -> int:
        return len(self._names)

    @property
    def redraw_on_place(self) -> tuple[str, ...]:
        if self.cfg.redraw_on_place:
            return tuple(self.cfg.redraw_on_place)
        return shapes.ALL_QUANTITIES if self.cfg.reshape_on_place else ()

    @property
    def target_geom_ids(self) -> torch.Tensor:
        return self._geom_table[self.target]

    def _gather(self, per_object: torch.Tensor) -> torch.Tensor:
        return per_object[self._rows, self.target]

    def _stack(self, read) -> torch.Tensor:
        return torch.stack([read(o) for o in self._objects], dim=1)

    @property
    def all_half_sizes(self) -> torch.Tensor:
        return torch.stack(
            [shapes.object_half_size(self._env, n) for n in self._names], dim=1
        )

    @property
    def object_half_size(self) -> torch.Tensor:
        return self._gather(self.all_half_sizes)

    @property
    def all_classes(self) -> torch.Tensor:
        return torch.stack(
            [shapes.object_shape_class(self._env, n) for n in self._names], dim=1
        )

    @property
    def target_class(self) -> torch.Tensor:
        return self._gather(self.all_classes)

    @property
    def target_rim_radius(self) -> torch.Tensor:
        return self._gather(
            torch.stack(
                [shapes.object_rim_radius(self._env, n) for n in self._names], dim=1
            )
        )

    def grasp_target_w(self) -> torch.Tensor:
        centre = self.target_pos_w()
        rim = self.target_rim_radius
        hollow = rim > 0.0
        if not bool(hollow.any()):
            return centre
        d = self._site_pos_w() - centre
        d = d * torch.tensor([1.0, 1.0, 0.0], device=self.device)
        n = torch.linalg.norm(d, dim=-1, keepdim=True)
        direction = torch.where(
            n > 1e-3,
            d / n.clamp_min(1e-6),
            torch.tensor([1.0, 0.0, 0.0], device=self.device).expand_as(d),
        )
        top = centre + torch.stack(
            (
                torch.zeros_like(rim),
                torch.zeros_like(rim),
                self.object_half_size[:, 2] - 0.008,
            ),
            dim=-1,
        )
        return torch.where(
            hollow.unsqueeze(-1), top + direction * rim.unsqueeze(-1), centre
        )

    @property
    def target_rolls(self) -> torch.Tensor:
        return torch.isin(
            self.target_class, torch.tensor(objects.ROLLING_CLASSES, device=self.device)
        )

    @property
    def object_grasp_half_size(self) -> torch.Tensor:
        return self._gather(
            torch.stack(
                [shapes.object_grasp_half_size(self._env, n) for n in self._names],
                dim=1,
            )
        )

    @property
    def all_pos_local(self) -> torch.Tensor:
        return self._stack(lambda o: o.data.root_link_pos_w) - (
            self._env.scene.env_origins.unsqueeze(1)
        )

    @property
    def command(self) -> torch.Tensor:
        return self._drop_local

    def _site_pos_w(self) -> torch.Tensor:
        return self._robot.data.site_pos_w[:, self._site]

    def _object_pos_local(self) -> torch.Tensor:
        return self._gather(self.all_pos_local)

    @property
    def pad_found(self) -> torch.Tensor:
        return self._gather(torch.stack([p.data.found for p in self._pads_all], dim=1))

    @property
    def target_core_geom(self) -> torch.Tensor:
        return self._geom_table[self.target, 0]

    @property
    def cleared(self) -> torch.Tensor:
        return self._cleared

    def target_pos_w(self) -> torch.Tensor:
        return self._gather(self._stack(lambda o: o.data.root_link_pos_w))

    def target_quat_w(self) -> torch.Tensor:
        return self._gather(self._stack(lambda o: o.data.root_link_quat_w))

    def target_lin_vel_w(self) -> torch.Tensor:
        return self._target_lin_vel_w()

    def _target_lin_vel_w(self) -> torch.Tensor:
        return self._gather(self._stack(lambda o: o.data.root_link_lin_vel_w))

    def _gripper_opening(self) -> torch.Tensor:
        idx = self._robot.find_joints(("gripper_joint1",))[0][0]
        return 2.0 * self._robot.data.joint_pos[:, idx]

    def _update_metrics(self) -> None:
        if bool(self._retarget_pending.any()):
            self._retarget(self._retarget_pending.nonzero().flatten())
            self._retarget_pending[:] = False
        obj = self._object_pos_local()
        site = self._site_pos_w() - self._env.scene.env_origins
        half = self.object_half_size
        found = self._gather(torch.stack([p.data.found for p in self._pads_all], dim=1))
        force = self._gather(torch.stack([p.data.force for p in self._pads_all], dim=1))
        assert found is not None and force is not None
        per_pad = torch.linalg.norm(force, dim=-1)
        both = (found > 0).all(dim=1) & (per_pad > self.cfg.grasp_force_n).all(dim=1)
        rel_v = torch.linalg.norm(
            self._target_lin_vel_w() - self._robot.data.site_lin_vel_w[:, self._site],
            dim=-1,
        )
        near = torch.linalg.norm(obj - site, dim=-1) < self.cfg.grasp_reach_m
        lifted = obj[:, 2] - half[:, 2] > self.cfg.grasp_lift_m
        secure = both & near & (rel_v < self.cfg.grasp_rel_vel) & lifted
        self._grasp_count = torch.where(
            secure, self._grasp_count + 1, torch.zeros_like(self._grasp_count)
        )
        grasped_now = self._grasp_count >= self.cfg.grasp_dwell
        fresh = grasped_now & ~self.grasped
        self.just_grasped = (fresh & ~self._grasp_paid).float()
        if not self._resetting:
            self.grasp_attempts += fresh.float()
        self._grasp_paid |= grasped_now
        self.grasped = grasped_now
        delta = (obj[:, :2] - self._drop_local[:, :2]).abs()
        inner = torch.tensor(self.cfg.bin_inner, device=self.device)
        inside = (delta < (inner - self.cfg.place_margin_m)).all(dim=-1)
        below_rim = obj[:, 2] - half[:, 2] < self.cfg.bin_rim_z - 0.005
        released = ~(found > 0).any(dim=1)
        settled = (
            torch.linalg.norm(self._target_lin_vel_w(), dim=-1)
            < self.cfg.place_settle_vel
        ) | self.target_rolls
        in_bin_now = inside & below_rim & released & settled
        placed_now = in_bin_now & self._grasp_paid
        self._place_count = torch.where(
            placed_now, self._place_count + 1, torch.zeros_like(self._place_count)
        )
        done = self._place_count >= self.cfg.place_dwell
        self.just_placed = (done & ~self.placed).float()
        self.placed = done
        self._knock_count = torch.where(
            in_bin_now & ~self._grasp_paid,
            self._knock_count + 1,
            torch.zeros_like(self._knock_count),
        )
        knocked_now = self._knock_count >= self.cfg.place_dwell
        just_knocked = (knocked_now & ~self._knocked).float()
        self._knocked = knocked_now
        if not self._resetting:
            self.objects_placed += self.just_placed
            self.knocked_in += just_knocked
            self.metrics["grasp_rate"] = self.grasped.float()
            self.metrics["drop_error"] = torch.linalg.norm(
                obj - self._drop_local, dim=-1
            )
            respawn = (self.just_placed + just_knocked).nonzero().flatten()
            if len(respawn) > 0:
                self._place_count[respawn] = 0
                self._knock_count[respawn] = 0
                self.placed[respawn] = False
                self._knocked[respawn] = False
                self._grasp_paid[respawn] = False
                if self.num_objects == 1:
                    self._place_object(respawn)
                else:
                    self._cleared[respawn, self.target[respawn]] = True
                    empty = self._cleared[respawn].all(dim=-1)
                    if (~empty).any():
                        self._retarget(respawn[~empty])
                    if empty.any():
                        self.table_clears[respawn[empty]] += 1.0
                        self._place_all(respawn[empty])
            self._recover_strays()

    def _recover_strays(self) -> None:
        if self.num_objects == 1:
            return
        r = torch.linalg.norm(self.all_pos_local[:, :, :2], dim=-1)
        lo, hi = self.cfg.stray_radius
        astray = ((r < lo) | (r > hi)) & ~self._cleared
        if not bool(astray.any()):
            return
        self.objects_strayed += astray.sum(dim=-1).float()
        for idx in range(self.num_objects):
            rows = astray[:, idx].nonzero().flatten()
            if rows.numel():
                self._place_one(idx, rows)

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        del env_ids

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if self.num_objects == 1:
            self._place_object(env_ids)
        else:
            self._place_all(env_ids)
            self.table_clears[env_ids] = 0.0
            self.objects_strayed[env_ids] = 0.0
        self._grasp_count[env_ids] = 0
        self._place_count[env_ids] = 0
        self._knock_count[env_ids] = 0
        self._grasp_paid[env_ids] = False
        self.grasp_attempts[env_ids] = 0.0
        self.knocked_in[env_ids] = 0.0
        self.grasped[env_ids] = False
        self.placed[env_ids] = False
        self._knocked[env_ids] = False

    def reset(self, env_ids) -> dict[str, float]:
        self._resetting = True
        try:
            extras = super().reset(env_ids)
        finally:
            self._resetting = False
        return extras

    def _reshape(self, idx: int, env_ids: torch.Tensor) -> None:
        from mjlab.managers.event_manager import RecomputeLevel

        if idx not in self._shape_terms:
            name = "object_shape" if self.num_objects == 1 else f"object_shape_{idx}"
            try:
                self._shape_terms[idx] = self._env.event_manager.get_term_cfg(name)
            except (KeyError, ValueError):
                self._shape_terms[idx] = None
        term = self._shape_terms[idx]
        if term is None:
            return
        params = dict(term.params)
        params["redraw"] = self.redraw_on_place
        term.func(self._env, env_ids, **params)
        self._env.sim.recompute_constants(RecomputeLevel.set_const)

    def _place_object(self, env_ids: torch.Tensor) -> None:
        if self.num_objects == 1:
            self._place_one(0, env_ids)
            return
        target = self.target[env_ids]
        for idx in range(self.num_objects):
            rows = env_ids[target == idx]
            if rows.numel():
                self._place_one(idx, rows)

    def _place_all(self, env_ids: torch.Tensor) -> None:
        for idx in range(self.num_objects):
            self._place_one(idx, env_ids)
        self._cleared[env_ids] = False
        self.target[env_ids] = 0
        self._retarget_pending[env_ids] = True

    def _place_one(self, idx: int, env_ids: torch.Tensor) -> None:
        if self.redraw_on_place and not self._resetting:
            self._reshape(idx, env_ids)
        count = len(env_ids)
        half = self.all_half_sizes[env_ids, idx]
        site = self._site_pos_w()[env_ids] - self._env.scene.env_origins[env_ids]
        tip_z = site[:, 2] - FINGERTIP_DROP_M
        others = None
        if self.num_objects > 1:
            pos = self.all_pos_local[env_ids]
            keep = [j for j in range(self.num_objects) if j != idx]
            others = pos[:, keep, :2]
            mine = half[:, :2].amax(dim=-1, keepdim=True)
            theirs = self.all_half_sizes[env_ids][:, keep, :2].amax(dim=-1)
            self._min_sep = mine + theirs + self.cfg.spawn_object_gap
        xy = sector_sample(
            count, self.cfg.spawn_radius, self.cfg.spawn_angle, self.device
        )
        for _ in range(self.cfg.spawn_attempts):
            planar = torch.linalg.norm(xy - site[:, :2], dim=-1)
            clear = (planar > self.cfg.spawn_clearance_m) | (
                tip_z > 2.0 * half[:, 2] + self.cfg.spawn_clearance_m
            )
            if others is not None:
                gap = torch.linalg.norm(xy.unsqueeze(1) - others, dim=-1)
                clear = clear & (gap > self._min_sep).all(dim=-1)
            if bool(clear.all()):
                break
            fresh = sector_sample(
                count, self.cfg.spawn_radius, self.cfg.spawn_angle, self.device
            )
            xy = torch.where(clear.unsqueeze(-1), xy, fresh)
        yaw = sample_uniform(-3.14159, 3.14159, (count,), device=self.device)
        pose = torch.zeros(count, 7, device=self.device)
        pose[:, :2] = xy
        pose[:, 2] = half[:, 2]
        pose[:, 3] = torch.cos(yaw / 2)
        pose[:, 6] = torch.sin(yaw / 2)
        pose[:, :3] += self._env.scene.env_origins[env_ids]
        obj = self._objects[idx]
        obj.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        cls = self.all_classes[env_ids, idx]
        vel = roll_kick(
            cls, pose[:, 3:7], half, kick_speed(self._env, count, self.device)
        )
        obj.write_root_link_velocity_to_sim(vel, env_ids=env_ids)

    def _retarget(self, env_ids: torch.Tensor) -> None:
        if self.num_objects == 1:
            return
        pos = self.all_pos_local[env_ids]
        site = self._site_pos_w()[env_ids] - self._env.scene.env_origins[env_ids]
        dist = torch.linalg.norm(pos - site.unsqueeze(1), dim=-1)
        dist = dist.masked_fill(self._cleared[env_ids], float("inf"))
        self.target[env_ids] = dist.argmin(dim=-1)

    def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
        target = self._drop_local + self._env.scene.env_origins
        for batch in visualizer.get_env_indices(self.num_envs):
            visualizer.add_sphere(
                center=target[batch].cpu().numpy(),
                radius=0.02,
                color=(0.2, 0.9, 0.4, 1.0),
                label=f"drop_target_{batch}",
            )


def _rotation_6d(parent_quat_inv: torch.Tensor, child_quat_w: torch.Tensor):
    rel = quat_mul(parent_quat_inv, child_quat_w)
    mat = matrix_from_quat(rel)
    return torch.cat([mat[:, :, 0], mat[:, :, 1]], dim=-1)


def ee_pose_b(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    site = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
    inv = quat_conjugate(robot.data.root_link_quat_w)
    pos = quat_apply_inverse(
        robot.data.root_link_quat_w, site - robot.data.root_link_pos_w
    )
    rot = _rotation_6d(inv, robot.data.site_quat_w[:, asset_cfg.site_ids].squeeze(1))
    return torch.cat([pos, rot], dim=-1)


def object_pose_b(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    cmd: PickCommand = env.command_manager.get_term(command_name)
    inv = quat_conjugate(robot.data.root_link_quat_w)
    pos = quat_apply_inverse(
        robot.data.root_link_quat_w, cmd.target_pos_w() - robot.data.root_link_pos_w
    )
    rot = _rotation_6d(inv, cmd.target_quat_w())
    return torch.cat([pos, rot], dim=-1)


def object_lin_vel_b(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    cmd: PickCommand = env.command_manager.get_term(command_name)
    return quat_apply_inverse(robot.data.root_link_quat_w, cmd.target_lin_vel_w())


def ee_to_object(
    env: "ManagerBasedRlEnv", command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    cmd: PickCommand = env.command_manager.get_term(command_name)
    site = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
    return quat_apply_inverse(robot.data.root_link_quat_w, cmd.target_pos_w() - site)


def clutter_state(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    robot: Entity = env.scene["robot"]
    site = robot.data.site_pos_w[:, cmd._site]
    rel = cmd.all_pos_local + env.scene.env_origins.unsqueeze(1) - site.unsqueeze(1)
    rel = quat_apply_inverse(
        robot.data.root_link_quat_w.unsqueeze(1).expand(-1, cmd.num_objects, -1), rel
    )
    return torch.cat([rel, cmd.cleared.float().unsqueeze(-1)], dim=-1).flatten(1)


def object_to_drop(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    return cmd.command - cmd._object_pos_local()


def gripper_opening(env: "ManagerBasedRlEnv") -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    idx = robot.find_joints(("gripper_joint1",))[0][0]
    return 2.0 * robot.data.joint_pos[:, idx].unsqueeze(-1)


def gripper_squeeze(env: "ManagerBasedRlEnv") -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    idx = robot.find_joints(("gripper_joint1",))[0][0]
    target = robot.data.joint_pos_target[:, idx]
    actual = robot.data.joint_pos[:, idx]
    return (actual - target).unsqueeze(-1)


class CameraScene:
    def __init__(self, cfg, env) -> None:
        del cfg
        self._env = env
        self._corr: depth_noise.DepthCorruption | None = None
        self._noise_cfg: depth_noise.DepthNoiseCfg | None = None
        self._mask_jitter = 0
        self._min_px = None
        self._keep = None
        self._dropout_spec = None
        self._pixel_radius = None
        self._protected = None
        self._table_edge = None
        self._scenery = None
        self._scenery_depth = None
        self._cutoff = 1.5
        self._target_proc: tproc.TargetProcess | None = None
        self._rays = None

    def _build(self, sensor_name: str, shape, device, noise_cfg, mask_jitter):
        from melt import camera as camera_mod

        self._noise_cfg = noise_cfg
        self._mask_jitter = int(mask_jitter)
        height, width = int(shape[-2]), int(shape[-1])
        self._corr = depth_noise.DepthCorruption(
            num_envs=self._env.num_envs,
            height=height,
            width=width,
            f_px_per_rad=camera_mod.f_px_per_rad(height=height),
            device=device,
            cfg=noise_cfg,
        )
        self._pixel_radius, self._protected = self._workspace_image_mask(
            height, width, device
        )
        del sensor_name

    @staticmethod
    def _workspace_image_mask(height: int, width: int, device) -> torch.Tensor:
        from melt import camera as camera_mod
        from melt.tasks.pick_place import env_cfg as task

        fovy = math.radians(camera_mod.FOVY_DEG)
        fy = 0.5 * height / math.tan(0.5 * fovy)
        u, v = np.meshgrid(
            np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64)
        )
        rays = np.stack(
            [
                (u.ravel() - (width - 1) / 2) / fy,
                (v.ravel() - (height - 1) / 2) / fy,
                np.ones(width * height),
            ],
            axis=1,
        )
        R = camera_mod.quat_matrix() @ np.diag([1.0, -1.0, -1.0])
        origin = np.asarray(camera_mod.CAMERA_POS, dtype=np.float64)
        dirs = rays @ R.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(np.abs(dirs[:, 2]) > 1e-9, -origin[2] / dirs[:, 2], np.inf)
        t = np.where(t > 0, t, np.inf)
        hit = origin[None, :] + t[:, None] * dirs
        r = np.hypot(hit[:, 0], hit[:, 1])
        a = np.arctan2(hit[:, 1], hit[:, 0])
        (rlo, rhi) = task.OBJECT_LOST_RADIUS
        (alo, ahi) = task.OBJECT_LOST_ANGLE
        r = np.where(np.isfinite(t), r, np.inf)
        protected = np.isfinite(t) & (r > rlo) & (r < rhi) & (a > alo) & (a < ahi)
        del rhi
        return (
            torch.as_tensor(
                r.reshape(height, width), dtype=torch.float32, device=device
            ),
            torch.as_tensor(protected.reshape(height, width), device=device),
        )

    def _held_proxy(self, env, cmd, depth, mask, radius):
        from melt import camera as camera_mod

        sensor = env.scene[camera_mod.CAMERA_NAME]
        cam_idx = sensor.camera_idx
        d = depth[:, 0]
        if self._rays is None or self._rays.shape[-3:-1] != d.shape[-2:]:
            h, w = d.shape[-2:]
            f = 0.5 * h / math.tan(math.radians(camera_mod.FOVY_DEG) / 2.0)
            vv, uu = torch.meshgrid(
                torch.arange(h, device=d.device),
                torch.arange(w, device=d.device),
                indexing="ij",
            )
            self._rays = torch.stack(
                [
                    (uu - w / 2.0) / f,
                    -(vv - h / 2.0) / f,
                    -torch.ones_like(uu, dtype=torch.float32),
                ],
                dim=-1,
            )
        cpos = env.sim.model.cam_pos[:, cam_idx].to(torch.float32)
        cq = env.sim.model.cam_quat[:, cam_idx].to(torch.float32)
        w_, xyz = cq[:, :1], cq[:, 1:]

        def rot(v):
            t = 2.0 * torch.cross(xyz.view(-1, 1, 1, 3).expand_as(v), v, dim=-1)
            return (
                v
                + w_.view(-1, 1, 1, 1) * t
                + torch.cross(xyz.view(-1, 1, 1, 3).expand_as(v), t, dim=-1)
            )

        pts = cpos.view(-1, 1, 1, 3) + rot(
            self._rays.unsqueeze(0).expand(d.shape[0], -1, -1, -1)
        ) * d.unsqueeze(-1)
        site = (cmd._site_pos_w() - env.scene.env_origins).view(-1, 1, 1, 3)
        near = ((pts - site).norm(dim=-1) < radius) & (d > 0)
        return torch.where(
            cmd.grasped.view(-1, 1, 1, 1), near.unsqueeze(1).float(), mask
        )

    def reset(self, env_ids=None) -> None:
        if self._corr is not None:
            self._corr.reset(env_ids)
        if self._target_proc is not None:
            self._target_proc.reset(env_ids)
        self._draw_scenery(env_ids)
        if self._min_px is not None and self._dropout_spec is not None:
            self._draw_dropout(self._dropout_spec, env_ids)

    def _draw_scenery(self, env_ids=None) -> None:
        n = self._env.num_envs
        dev = self._pixel_radius.device if self._pixel_radius is not None else None
        if self._scenery is None:
            self._scenery = torch.zeros(n, dtype=torch.long, device=dev)
            self._scenery_depth = torch.zeros(n, device=dev)
            self._table_edge = torch.full((n,), 99.0, device=dev)
        ids = (
            torch.arange(n, device=dev)
            if env_ids is None
            else torch.as_tensor(env_ids, device=dev).reshape(-1)
        )
        if ids.numel() == 0:
            return
        self._scenery[ids] = torch.randint(0, 4, (ids.numel(),), device=dev)
        self._scenery_depth[ids] = 0.6 + 1.4 * torch.rand(ids.numel(), device=dev)
        self._table_edge[ids] = 0.55 + 1.45 * torch.rand(ids.numel(), device=dev)

    def _apply_scenery(self, depth: torch.Tensor) -> torch.Tensor:
        if self._pixel_radius is None or self._scenery is None:
            return depth
        beyond = self._pixel_radius[None, None] > self._table_edge.view(-1, 1, 1, 1)
        out = beyond & ~self._protected[None, None]
        kind = self._scenery.view(-1, 1, 1, 1)
        far = torch.full_like(depth, float(self._cutoff))
        wall = self._scenery_depth.view(-1, 1, 1, 1).expand_as(depth)
        rough = wall * (0.6 + 0.8 * torch.rand_like(depth))
        new = torch.where(
            kind == 1,
            far,
            torch.where(kind == 2, wall, torch.where(kind == 3, rough, depth)),
        )
        return torch.where(out, new, depth)

    def _drop_mask(self, mask: torch.Tensor, spec) -> torch.Tensor:
        if self._min_px is None or self._min_px.shape[0] != mask.shape[0]:
            self._draw_dropout(spec, None, mask.shape[0], mask.device)
        px = (mask > 0.5).flatten(1).sum(dim=1)
        seen = px >= self._min_px
        if self._keep is not None:
            seen = seen & (torch.rand_like(self._keep) < self._keep)
        return mask * seen.to(mask.dtype).view(-1, 1, 1, 1)

    def _draw_dropout(self, spec, env_ids, n=None, dev=None) -> None:
        vals = [float(x) for x in spec]
        lo, hi = vals[0], vals[1]
        k_lo, k_hi = (vals[2], vals[3]) if len(vals) >= 4 else (1.0, 1.0)
        if n is None:
            if self._min_px is None:
                return
            n, dev = self._min_px.shape[0], self._min_px.device
        if self._min_px is None or self._min_px.shape[0] != n:
            self._min_px = torch.zeros(n, device=dev)
            self._keep = torch.ones(n, device=dev)
            env_ids = None
        idx = slice(None) if env_ids is None else env_ids
        k = n if env_ids is None else len(env_ids)
        self._min_px[idx] = lo + (hi - lo) * torch.rand(k, device=dev)
        self._keep[idx] = k_lo + (k_hi - k_lo) * torch.rand(k, device=dev)

    def _jitter_mask(self, mask: torch.Tensor) -> torch.Tensor:
        k = 2 * self._mask_jitter + 1
        grown = F.max_pool2d(mask, k, 1, self._mask_jitter)
        shrunk = -F.max_pool2d(-mask, k, 1, self._mask_jitter)
        pick = torch.randint(0, 3, (mask.shape[0], 1, 1, 1), device=mask.device)
        return torch.where(pick == 0, shrunk, torch.where(pick == 1, mask, grown))

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        sensor_name: str,
        command_name: str,
        cutoff_distance: float = 1.5,
        min_depth: float = 0.05,
        noise_cfg: "depth_noise.DepthNoiseCfg | None" = None,
        mask_jitter_px: int = 1,
        featureless_objects_only: bool = True,
        scenery_dr: bool = False,
        mask_dropout: "tuple[float, float, float, float] | None" = None,
        target_process: dict | None = None,
        held_proxy_radius: float | None = None,
    ) -> torch.Tensor:
        sensor = env.scene[sensor_name]
        depth = sensor.data.depth
        seg = sensor.data.segmentation
        assert depth is not None and seg is not None
        depth = depth.permute(0, 3, 1, 2)
        cmd: PickCommand = env.command_manager.get_term(command_name)
        ids = seg[..., 0]
        types = seg[..., 1]
        target = cmd.target_geom_ids.to(ids.device)
        is_geom = types == int(mujoco.mjtObj.mjOBJ_GEOM)
        mask = (ids.unsqueeze(-1) == target[:, None, None, :]).any(-1) & is_geom
        mask = mask.float().unsqueeze(1)
        if target_process is not None:
            pcfg = (
                target_process
                if isinstance(target_process, tproc.TargetProcessCfg)
                else tproc.TargetProcessCfg(**dict(target_process))
            )
            if pcfg.enabled:
                if self._target_proc is None:
                    self._target_proc = tproc.TargetProcess(
                        pcfg, mask.shape[0], mask.device
                    )
                visible = self._target_proc.step(cmd.grasped)
                mask = mask * visible.float().view(-1, 1, 1, 1)
        if held_proxy_radius and float(held_proxy_radius) > 0.0:
            mask = self._held_proxy(env, cmd, depth, mask, float(held_proxy_radius))
        cfg = noise_cfg if noise_cfg is not None else depth_noise.DepthNoiseCfg()
        if cfg.strength > 0.0:
            if self._corr is None:
                self._build(sensor_name, depth.shape, depth.device, cfg, mask_jitter_px)
                self._cutoff = float(cutoff_distance)
                self._draw_scenery(None)
            if scenery_dr:
                depth = self._apply_scenery(depth)
            featureless = mask if featureless_objects_only else torch.ones_like(mask)
            featureless = F.avg_pool2d(featureless, 3, 1, 1)
            clean = depth.clamp(min=min_depth, max=cutoff_distance)
            depth, valid = self._corr(clean, featureless=featureless)
            depth = torch.where(valid, depth, torch.full_like(depth, cutoff_distance))
            if mask_dropout is not None:
                self._dropout_spec = mask_dropout
                mask = self._drop_mask(mask, mask_dropout)
            if self._mask_jitter > 0:
                mask = self._jitter_mask(mask)
            mask = mask * valid.to(mask.dtype)
        norm = torch.clamp(
            torch.clamp(depth, min=min_depth, max=cutoff_distance) / cutoff_distance,
            0.0,
            1.0,
        )
        return torch.cat([norm, mask, norm * mask], dim=1)


def grasp_state(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    return cmd.grasped.float().unsqueeze(-1)


def pad_contact(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    return (cmd.pad_found > 0).float()


def object_shape(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    half = cmd.object_grasp_half_size
    if objects.HAS_HOLLOW:
        return torch.cat((half, cmd.target_rim_radius.unsqueeze(-1)), dim=-1)
    return half


def object_physics(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    bodies = torch.tensor(
        [o.indexing.body_ids[0] for o in cmd._objects], device=cmd.device
    )
    body = bodies[cmd.target]
    rows0 = torch.arange(cmd.num_envs, device=cmd.device)
    mass = torch.as_tensor(env.sim.model.body_mass[:])[rows0, body].unsqueeze(-1)
    fric = torch.as_tensor(env.sim.model.geom_friction[:])[
        rows0, cmd.target_core_geom, 0:1
    ]
    ipos = torch.as_tensor(env.sim.model.body_ipos[:])[rows0, body]
    return torch.cat([mass, fric, ipos], dim=-1)


def kick_speed(env, count: int, device) -> torch.Tensor:
    top = objects.ROLL_SPEED_MAX
    if top <= 0.0:
        return torch.zeros(count, device=device)
    if objects.ROLL_RAMP_STEPS > 0:
        top = top * min(
            1.0, float(getattr(env, "common_step_counter", 0)) / objects.ROLL_RAMP_STEPS
        )
    return top * torch.rand(count, device=device)


def roll_kick(
    cls: torch.Tensor, quat: torch.Tensor, half: torch.Tensor, speed: torch.Tensor
) -> torch.Tensor:
    n = cls.shape[0]
    vel = torch.zeros(n, 6, device=cls.device)
    rolls = torch.isin(cls, torch.tensor(objects.ROLLING_CLASSES, device=cls.device))
    if not bool(rolls.any()) or float(speed.max()) <= 0.0:
        return vel
    angle = sample_uniform(-3.14159, 3.14159, (n,), device=cls.device)
    free = torch.stack(
        (torch.cos(angle), torch.sin(angle), torch.zeros_like(angle)), dim=-1
    )
    R = matrix_from_quat(quat)
    along_x = R[:, :, 0] * torch.tensor([1.0, 1.0, 0.0], device=cls.device)
    along_x = along_x / torch.linalg.norm(along_x, dim=-1, keepdim=True).clamp_min(1e-6)
    sign = torch.where(torch.rand(n, device=cls.device) < 0.5, -1.0, 1.0).unsqueeze(-1)
    lying = torch.isin(
        cls, torch.tensor(objects.LYING_CYLINDER_CLASSES, device=cls.device)
    )
    direction = torch.where(lying.unsqueeze(-1), along_x * sign, free)
    v = direction * speed.unsqueeze(-1)
    r = half[:, 2].clamp_min(1e-3)
    up = torch.tensor([0.0, 0.0, 1.0], device=cls.device).expand(n, 3)
    omega = torch.linalg.cross(up, v) / r.unsqueeze(-1)
    vel[:, :3] = torch.where(rolls.unsqueeze(-1), v, 0.0)
    vel[:, 3:] = torch.where(rolls.unsqueeze(-1), omega, 0.0)
    return vel


def roll_drag(
    env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str
) -> None:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    tau = objects.ROLL_DRAG_TAU_S
    if tau <= 0.0:
        return
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device)
    if env_ids.numel() == 0:
        return
    rolls = cmd.target_rolls[env_ids]
    if not bool(rolls.any()):
        return
    loose = rolls & ~cmd.grasped[env_ids] & ~(cmd.pad_found[env_ids] > 0).any(dim=1)
    ids = env_ids[loose]
    if ids.numel() == 0:
        return
    keep = 1.0 - float(env.step_dt) / tau
    for i, obj in enumerate(cmd._objects):
        mine = cmd.target[ids] == i
        if bool(mine.any()):
            sel = ids[mine]
            vel = torch.cat(
                (obj.data.root_link_lin_vel_w[sel], obj.data.root_link_ang_vel_w[sel]),
                dim=-1,
            )
            obj.write_root_link_velocity_to_sim(vel * keep, env_ids=sel)


def kick_rolling_objects(
    env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str
) -> None:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    if objects.ROLL_SPEED_MAX <= 0.0:
        return
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device)
    if env_ids.numel() == 0:
        return
    loose = ~cmd.grasped[env_ids] & ~(cmd.pad_found[env_ids] > 0).any(dim=1)
    cls = cmd.target_class[env_ids]
    quat = cmd.target_quat_w()[env_ids]
    half = cmd.object_half_size[env_ids]
    vel = roll_kick(cls, quat, half, kick_speed(env, env_ids.numel(), env.device))
    vel = torch.where(loose.unsqueeze(-1), vel, 0.0)
    hit = loose & torch.isin(
        cls, torch.tensor(objects.ROLLING_CLASSES, device=env.device)
    )
    if not bool(hit.any()):
        return
    ids = env_ids[hit]
    for i, obj in enumerate(cmd._objects):
        mine = cmd.target[ids] == i
        if bool(mine.any()):
            obj.write_root_link_velocity_to_sim(vel[hit][mine], env_ids=ids[mine])


def reach_object(
    env: "ManagerBasedRlEnv",
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    robot: Entity = env.scene[asset_cfg.name]
    site = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
    d = torch.linalg.norm(cmd.grasp_target_w() - site, dim=-1)
    return (1.0 - torch.tanh(d / std)) * (~cmd.grasped).float()


def pads_touching(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    found = cmd.pad_found
    assert found is not None
    return ((found > 0).all(dim=1) & ~cmd.grasped).float()


def palm_pushing(
    env: "ManagerBasedRlEnv", sensor_names: tuple[str, ...]
) -> torch.Tensor:
    hit = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    for name in sensor_names:
        found = env.scene[name].data.found
        assert found is not None
        hit |= (found > 0).any(dim=1)
    return hit.float()


def _sight_axis(env: "ManagerBasedRlEnv", cmd: "PickCommand"):
    from melt import camera as sim_camera

    cam = torch.tensor(sim_camera.CAMERA_POS, device=env.device, dtype=torch.float32)
    obj = cmd._object_pos_local()
    d = obj - cam
    length = torch.linalg.norm(d, dim=-1, keepdim=True).clamp_min(1e-6)
    return cam, obj, d / length, length.squeeze(-1)


def sight_cylinder(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    radius: float = 0.07,
) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    cam, _obj, u, length = _sight_axis(env, cmd)
    robot: Entity = env.scene[asset_cfg.name]
    p = robot.data.body_link_pos_w[
        :, asset_cfg.body_ids
    ] - env.scene.env_origins.unsqueeze(1)
    rel = p - cam.view(1, 1, 3)
    t = (rel * u.unsqueeze(1)).sum(dim=-1)
    inside = (t > 0.0) & (t < length.unsqueeze(1))
    radial = torch.linalg.norm(rel - t.unsqueeze(-1) * u.unsqueeze(1), dim=-1)
    return ((radius - radial).clamp_min(0.0) * inside).sum(dim=-1)


def wrist_side_on(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    near_m: float = 0.20,
) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    _cam, obj, u, _l = _sight_axis(env, cmd)
    robot: Entity = env.scene[asset_cfg.name]
    p = robot.data.body_link_pos_w[
        :, asset_cfg.body_ids
    ] - env.scene.env_origins.unsqueeze(1)
    jaw = p[:, 0] - p[:, 1]
    jaw = jaw / torch.linalg.norm(jaw, dim=-1, keepdim=True).clamp_min(1e-6)
    along = (jaw * u).sum(dim=-1).abs()
    site = cmd._site_pos_w() - env.scene.env_origins
    near = torch.linalg.norm(site - obj, dim=-1) < near_m
    return (1.0 - along) * (near | cmd.grasped).float()


def premature_touch(
    env: "ManagerBasedRlEnv",
    command_name: str,
    palm_sensors: tuple[str, ...],
    clearance_m: float = 0.015,
) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    hit = (cmd.pad_found > 0).any(dim=1)
    for name in palm_sensors:
        found = env.scene[name].data.found
        assert found is not None
        hit |= (found > 0).any(dim=1)
    need = 2.0 * cmd.object_grasp_half_size[:, :2].amax(dim=-1) + clearance_m
    narrow = cmd._gripper_opening() < need
    return (hit & narrow & ~cmd.grasped).float()


def jaws_ready(
    env: "ManagerBasedRlEnv",
    command_name: str,
    near_m: float = 0.10,
    clearance_m: float = 0.015,
) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    site = cmd._site_pos_w() - env.scene.env_origins
    near = torch.linalg.norm(site - cmd._object_pos_local(), dim=-1) < near_m
    need = 2.0 * cmd.object_grasp_half_size[:, :2].amax(dim=-1) + clearance_m
    return (near & (cmd._gripper_opening() >= need) & ~cmd.grasped).float()


def table_touch(
    env: "ManagerBasedRlEnv",
    impact_sensor: str,
    force_threshold_n: float = 1.0,
) -> torch.Tensor:
    sensor = env.scene.sensors[impact_sensor]
    src = sensor.data.force_history
    if src is None:
        src = sensor.data.force
    assert src is not None
    peak = src.norm(dim=-1).view(env.num_envs, -1).amax(dim=1)
    return (peak > force_threshold_n).float()


def holding(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    return cmd.grasped.float()


class transport_progress:
    def __init__(self, cfg: RewardTermCfg, env: "ManagerBasedRlEnv"):
        del cfg
        self._env = env
        self._previous = torch.zeros(env.num_envs, device=env.device)
        self._valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(
        self, env: "ManagerBasedRlEnv", command_name: str, clip: float = 0.05
    ) -> torch.Tensor:
        cmd: PickCommand = env.command_manager.get_term(command_name)
        dist = torch.linalg.norm(cmd.command - cmd._object_pos_local(), dim=-1)
        delta = (self._previous - dist).clamp(-clip, clip)
        out = delta * (self._valid & cmd.grasped).float()
        self._previous = dist
        self._valid = cmd.grasped.clone()
        return out

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._valid[env_ids] = False


def grasp_bonus(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    return cmd.just_grasped


def place_bonus(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    return cmd.just_placed


def transport(env: "ManagerBasedRlEnv", command_name: str, std: float) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    d = torch.linalg.norm(cmd.command - cmd._object_pos_local(), dim=-1)
    return (1.0 - torch.tanh(d / std)) * cmd.grasped.float()


def lift_height(
    env: "ManagerBasedRlEnv", command_name: str, target: float
) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    z = cmd._object_pos_local()[:, 2] - cmd.object_half_size[:, 2]
    return (z.clamp(0.0, target) / target) * cmd.grasped.float()


def object_in_bin(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    pos = cmd._object_pos_local()
    inside = (
        (pos[:, :2] - torch.tensor(cmd.cfg.bin_center, device=pos.device)).abs()
        < torch.tensor(cmd.cfg.bin_inner, device=pos.device)
    ).all(dim=-1)
    below_rim = pos[:, 2] - cmd.object_half_size[:, 2] < cmd.cfg.bin_rim_z
    return (inside & below_rim & ~cmd.grasped & cmd._grasp_paid).float()


def object_thrown(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    pos = cmd._object_pos_local()
    z = pos[:, 2] - cmd.object_half_size[:, 2]
    over_bin = (
        (pos[:, :2] - torch.tensor(cmd.cfg.bin_center, device=pos.device)).abs()
        < torch.tensor(cmd.cfg.bin_inner, device=pos.device)
    ).all(dim=-1)
    loose = (~cmd.grasped) & (~over_bin)
    return (z - cmd.cfg.drop_penalty_height).clamp_min(0.0) * loose.float()


def object_outside_spawn(
    env: "ManagerBasedRlEnv",
    command_name: str,
    radius_range: tuple[float, float],
    angle_range: tuple[float, float],
) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    xy = cmd._object_pos_local()[:, :2]
    in_bin = (
        (xy - torch.tensor(cmd.cfg.bin_center, device=xy.device)).abs()
        < torch.tensor(cmd.cfg.bin_inner, device=xy.device)
    ).all(dim=-1)
    return sector_violation(xy, radius_range, angle_range) * (~in_bin).float()


def ee_outside_envelope(
    env: "ManagerBasedRlEnv",
    radius_range: tuple[float, float],
    angle_range: tuple[float, float],
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    xy = (
        robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)[:, :2]
        - env.scene.env_origins[:, :2]
    )
    return sector_violation(xy, radius_range, angle_range)


def ee_above_height(
    env: "ManagerBasedRlEnv", max_height: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    z = (
        robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)[:, 2]
        - env.scene.env_origins[:, 2]
    )
    return (z - max_height).clamp_min(0.0)


def link_below_height(
    env: "ManagerBasedRlEnv", min_height: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    z = robot.data.body_link_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[
        :, 2
    ].unsqueeze(-1)
    return (min_height - z).clamp_min(0.0).sum(dim=-1)


def joint_speed_over_trip(
    env: "ManagerBasedRlEnv",
    limits: dict[str, float],
    asset_cfg: SceneEntityCfg,
    headroom: float = 1.0,
) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    vel = robot.data.joint_vel[:, asset_cfg.joint_ids].abs()
    names = [robot.joint_names[i] for i in asset_cfg.joint_ids]
    cap = (
        torch.tensor([limits.get(n, float("inf")) for n in names], device=vel.device)
        * headroom
    )
    return (vel - cap).clamp_min(0.0).sum(dim=-1)


def object_lost(
    env: "ManagerBasedRlEnv",
    command_name: str,
    radius_range: tuple[float, float],
    angle_range: tuple[float, float],
    z_max: float,
) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    pos = cmd._object_pos_local()
    xy = pos[:, :2]
    in_bin = (
        (xy - torch.tensor(cmd.cfg.bin_center, device=xy.device)).abs()
        < torch.tensor(cmd.cfg.bin_inner, device=xy.device)
    ).all(dim=-1)
    out = sector_violation(xy, radius_range, angle_range) > 0.0
    return (out & ~in_bin) | (pos[:, 2] > z_max)


def astray_step(
    counter: torch.Tensor, violating: torch.Tensor, dwell_steps: int
) -> tuple[torch.Tensor, torch.Tensor]:
    counter = torch.where(violating, counter + 1, torch.zeros_like(counter))
    return counter, counter >= dwell_steps


class ObjectAstray:
    def __init__(self, cfg, env) -> None:
        del cfg
        self._count: torch.Tensor | None = None

    def reset(self, env_ids=None) -> None:
        if self._count is None:
            return
        if env_ids is None:
            self._count.zero_()
        else:
            self._count[env_ids] = 0

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        command_name: str,
        radius_range: tuple[float, float],
        angle_range: tuple[float, float],
        margin_m: float = 0.03,
        dwell_s: float = 1.0,
    ) -> torch.Tensor:
        cmd: PickCommand = env.command_manager.get_term(command_name)
        xy = cmd._object_pos_local()[:, :2]
        if self._count is None or self._count.shape[0] != xy.shape[0]:
            self._count = torch.zeros(xy.shape[0], dtype=torch.long, device=xy.device)
        in_bin = (
            (xy - torch.tensor(cmd.cfg.bin_center, device=xy.device)).abs()
            < torch.tensor(cmd.cfg.bin_inner, device=xy.device)
        ).all(dim=-1)
        violating = (
            (sector_violation(xy, radius_range, angle_range) > float(margin_m))
            & ~cmd.grasped
            & ~in_bin
        )
        dwell_steps = max(1, int(round(float(dwell_s) / env.step_dt)))
        self._count, done = astray_step(self._count, violating, dwell_steps)
        return done


def joint_velocity_trip(
    env: "ManagerBasedRlEnv", limits: dict[str, float], asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    vel = robot.data.joint_vel[:, asset_cfg.joint_ids].abs()
    names = [robot.joint_names[i] for i in asset_cfg.joint_ids]
    cap = torch.tensor([limits.get(n, float("inf")) for n in names], device=vel.device)
    return (vel > cap).any(dim=-1)


def robot_table_violation(
    env: "ManagerBasedRlEnv",
    guard_sensor: str,
    impact_sensor: str,
    force_threshold_n: float = 1.0e-5,
    activate_after_steps: int = 0,
) -> torch.Tensor:
    if env.common_step_counter < activate_after_steps:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    guard = env.scene.sensors[guard_sensor].data.found
    near = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if guard is not None:
        near = guard.view(env.num_envs, -1).any(dim=1)
    history = env.scene.sensors[impact_sensor].data.force_history
    if history is None:
        force = env.scene.sensors[impact_sensor].data.force
        hit = force.norm(dim=-1).view(env.num_envs, -1).amax(dim=1) > force_threshold_n
    else:
        hit = (
            history.norm(dim=-1).view(env.num_envs, -1).amax(dim=1) > force_threshold_n
        )
    return near | hit


def reset_arm_valid_posture(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    position_range: tuple[float, float],
    asset_cfg: SceneEntityCfg,
    ee_cfg: SceneEntityCfg,
    link_cfg: SceneEntityCfg,
    min_ee_height: float = 0.05,
    min_link_height: float = 0.03,
    attempts: int = 6,
    full_range: bool = False,
) -> None:
    robot: Entity = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    default = robot.data.default_joint_pos[env_ids][:, joint_ids]
    limits = robot.data.soft_joint_pos_limits[env_ids][:, joint_ids]
    zero = torch.zeros_like(default)
    accepted = torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
    chosen = default.clone()
    origins = env.scene.env_origins[env_ids]
    for _ in range(attempts):
        if full_range:
            u = sample_uniform(0.0, 1.0, default.shape, device=env.device)
            candidate = limits[..., 0] + u * (limits[..., 1] - limits[..., 0])
        else:
            candidate = default + sample_uniform(
                *position_range, default.shape, device=env.device
            )
            candidate = torch.max(torch.min(candidate, limits[..., 1]), limits[..., 0])
        chosen = torch.where(accepted.unsqueeze(-1), chosen, candidate)
        robot.write_joint_state_to_sim(
            chosen, zero, joint_ids=joint_ids, env_ids=env_ids
        )
        env.sim.forward()
        ee_z = (
            robot.data.site_pos_w[env_ids][:, ee_cfg.site_ids].squeeze(1)[:, 2]
            - origins[:, 2]
        )
        link_z = (
            robot.data.body_link_pos_w[env_ids][:, link_cfg.body_ids, 2]
            - origins[:, 2:3]
        )
        accepted |= (ee_z > min_ee_height) & (
            link_z.min(dim=1).values > min_link_height
        )
        if bool(accepted.all()):
            break
    final = torch.where(accepted.unsqueeze(-1), chosen, default)
    robot.write_joint_state_to_sim(final, zero, joint_ids=joint_ids, env_ids=env_ids)


def bounded_last_action(env: "ManagerBasedRlEnv") -> torch.Tensor:
    return torch.tanh(env.action_manager.action)


def action_rate_l2_bounded(env: "ManagerBasedRlEnv") -> torch.Tensor:
    am = env.action_manager
    return torch.sum(
        torch.square(torch.tanh(am.action) - torch.tanh(am.prev_action)), dim=1
    )


def action_acc_l2_bounded(env: "ManagerBasedRlEnv") -> torch.Tensor:
    am = env.action_manager
    a, p, pp = (
        torch.tanh(am.action),
        torch.tanh(am.prev_action),
        torch.tanh(am.prev_prev_action),
    )
    return torch.sum(torch.square(a - 2.0 * p + pp), dim=1)


def approach_speed(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    near_m: float = 0.15,
    stop_m: float = 0.03,
    v_near_m_s: float = 0.10,
    v_far_m_s: float = 0.60,
) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    robot: Entity = env.scene[asset_cfg.name]
    site = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
    speed = torch.linalg.norm(
        robot.data.site_lin_vel_w[:, asset_cfg.site_ids].squeeze(1), dim=-1
    )
    d = torch.linalg.norm(cmd.target_pos_w() - site, dim=-1)
    frac = ((d - stop_m) / max(near_m - stop_m, 1e-6)).clamp(0.0, 1.0)
    allow = v_near_m_s + (v_far_m_s - v_near_m_s) * frac
    return (speed - allow).clamp_min(0.0) * (~cmd.grasped).float()


def object_disturbed(
    env: "ManagerBasedRlEnv",
    command_name: str,
    v_floor_m_s: float = 0.02,
) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    speed = torch.linalg.norm(cmd.target_lin_vel_w(), dim=-1)
    near = torch.linalg.norm(cmd.target_pos_w() - cmd._site_pos_w(), dim=-1) < 0.12
    return (speed - v_floor_m_s).clamp_min(0.0) * (~cmd.grasped & near).float()


def top_down_grasp(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    near_m: float = 0.20,
) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    robot: Entity = env.scene[asset_cfg.name]
    q = robot.data.site_quat_w[:, asset_cfg.site_ids].squeeze(1)
    w, x, y, z = q.unbind(-1)
    down = -(2.0 * (w * w + z * z) - 1.0)
    site = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
    near = torch.linalg.norm(cmd.target_pos_w() - site, dim=-1) < near_m
    return down.clamp(0.0, 1.0) * (near | cmd.grasped).float()


def _jaw_axis_xy(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    p = robot.data.body_link_pos_w[:, asset_cfg.body_ids, :2]
    jaw = p[:, 0] - p[:, 1]
    return jaw / torch.linalg.norm(jaw, dim=-1, keepdim=True).clamp_min(1e-6)


def jaw_aligned(
    env: "ManagerBasedRlEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    near_m: float = 0.15,
    elongation: float = 1.6,
) -> torch.Tensor:
    cmd: PickCommand = env.command_manager.get_term(command_name)
    half = cmd.object_half_size
    hx, hy = half[:, 0], half[:, 1]
    long_x = hx >= hy
    elongated = torch.maximum(hx, hy) >= elongation * torch.minimum(hx, hy)
    R = matrix_from_quat(cmd.target_quat_w())
    short = torch.where(long_x.unsqueeze(-1), R[:, :2, 1], R[:, :2, 0])
    short = short / torch.linalg.norm(short, dim=-1, keepdim=True).clamp_min(1e-6)
    aligned = (_jaw_axis_xy(env, asset_cfg) * short).sum(dim=-1).abs()
    site = cmd._site_pos_w() - env.scene.env_origins
    near = torch.linalg.norm(site - cmd._object_pos_local(), dim=-1) < near_m
    return aligned * (near & elongated & ~cmd.grasped).float()


class command_acc:
    def __init__(self, cfg, env) -> None:
        self._prev = None
        self._prev_d = None

    def __call__(
        self, env: "ManagerBasedRlEnv", action_name: str = "arm"
    ) -> torch.Tensor:
        term = env.action_manager.get_term(action_name)
        tgt = term._previous_target
        if self._prev is None or self._prev.shape != tgt.shape:
            self._prev = tgt.clone()
            self._prev_d = torch.zeros_like(tgt)
            return torch.zeros(tgt.shape[0], device=tgt.device)
        d = (tgt - self._prev) / env.step_dt
        acc = (d - self._prev_d) / env.step_dt
        self._prev = tgt.clone()
        self._prev_d = d
        return torch.sum(torch.square(acc), dim=1)


class command_reversal:
    def __init__(self, cfg, env) -> None:
        self._prev = None
        self._prev_d = None

    def __call__(
        self, env: "ManagerBasedRlEnv", action_name: str = "arm", dead_rad: float = 1e-4
    ) -> torch.Tensor:
        term = env.action_manager.get_term(action_name)
        tgt = term._previous_target
        if self._prev is None or self._prev.shape != tgt.shape:
            self._prev = tgt.clone()
            self._prev_d = torch.zeros_like(tgt)
            return torch.zeros(tgt.shape[0], device=tgt.device)
        d = tgt - self._prev
        flipped = (
            (d * self._prev_d < 0)
            & (d.abs() > dead_rad)
            & (self._prev_d.abs() > dead_rad)
        )
        self._prev = tgt.clone()
        self._prev_d = d
        return flipped.float().mean(dim=1)
