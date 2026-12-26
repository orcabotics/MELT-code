from __future__ import annotations

import dataclasses
import math

import torch

from melt import camera as camera_mod
from melt.tasks.pick_place import env_cfg as task
from melt.tasks.pick_place import mdp as pick_mdp

CAMERA_HZ = 30.0
CONTROL_HZ = 50.0
CADENCE = (3, 5)
MAX_LAG = 4
DEFAULT_LATENCY_PROBS = (0.05, 0.15, 0.45, 0.30, 0.05)
META_DIM = 3
AGE_NORM = 10.0
MIN_POINTS = 16
POINT_DIM = 4
TARGET_CHANNELS = ("none", "zero", "oracle")


@dataclasses.dataclass(frozen=True)
class WorkspaceCfg:
    r_min: float = 0.10
    r_max: float = 0.62
    angle_lo: float = task.EE_ENVELOPE_ANGLE[0] - 0.25
    angle_hi: float = task.EE_ENVELOPE_ANGLE[1] + 0.25
    z_min: float = 0.010
    z_max: float = 0.45


WORKSPACE = WorkspaceCfg()


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    shape = [q.shape[0]] + [1] * (v.dim() - 2) + [3]
    xyz = q[:, 1:].reshape(shape).expand_as(v)
    w = q[:, :1].reshape(shape[:-1] + [1])
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def camera_rays(height: int, width: int, fovy_deg: float, device) -> torch.Tensor:
    f = 0.5 * height / math.tan(math.radians(fovy_deg) / 2.0)
    vv, uu = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.stack(
        [
            (uu - (width - 1) / 2.0) / f,
            -(vv - (height - 1) / 2.0) / f,
            -torch.ones_like(uu),
        ],
        dim=-1,
    )


def unproject(
    depth: torch.Tensor,
    rays: torch.Tensor,
    cam_pos: torch.Tensor,
    cam_quat: torch.Tensor,
) -> torch.Tensor:
    local = rays.unsqueeze(0) * depth.unsqueeze(-1)
    return cam_pos.view(-1, 1, 1, 3) + quat_rotate(cam_quat, local)


def in_workspace(pts: torch.Tensor, ws: WorkspaceCfg = WORKSPACE) -> torch.Tensor:
    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
    r = torch.hypot(x, y)
    a = torch.atan2(y, x)
    return (
        (r > ws.r_min)
        & (r < ws.r_max)
        & (a > ws.angle_lo)
        & (a < ws.angle_hi)
        & (z > ws.z_min)
        & (z < ws.z_max)
    )


def fresh_at(t: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    n, d = CADENCE
    k = torch.div((t + phase) * n, d, rounding_mode="floor")
    kp = torch.div((t - 1 + phase) * n, d, rounding_mode="floor")
    return (k != kp) | (t == 0)


def draw_indices(
    inside: torch.Tensor, num_points: int
) -> tuple[torch.Tensor, torch.Tensor]:
    b = inside.shape[0]
    m = inside.reshape(b, -1)
    count = m.sum(dim=1)
    weights = torch.where(
        count.view(-1, 1) > 0, m.float(), torch.ones_like(m, dtype=torch.float32)
    )
    idx = torch.multinomial(weights, num_points, replacement=True)
    return idx, count


@dataclasses.dataclass(frozen=True)
class CloudDrCfg:
    plane_offset_m: float = 0.005
    dropout_max: float = 0.5
    frame_offset_m: float = 0.010
    jitter_m: float = 0.003
    fixed: bool = False


def sample_points(
    pts: torch.Tensor,
    inside: torch.Tensor,
    num_points: int,
    augment: bool,
    idx: torch.Tensor | None = None,
    jitter_m: float | None = None,
    frame_offset_m: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    b = pts.shape[0]
    flat = pts.reshape(b, -1, 3)
    if idx is None:
        idx, count = draw_indices(inside, num_points)
    else:
        count = inside.reshape(b, -1).sum(dim=1)
    sel = torch.gather(flat, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
    ok = (count >= MIN_POINTS).view(b, 1, 1)
    if augment:
        j = float(jitter_m) if jitter_m is not None else 0.002
        o = float(frame_offset_m) if frame_offset_m is not None else 0.005
        sel = (
            sel
            + j * torch.randn_like(sel)
            + (2.0 * o * torch.rand(b, 1, 3, device=sel.device) - o)
        )
    sel = torch.where(ok, sel, torch.zeros_like(sel))
    flag = ok.float().expand(b, num_points, 1)
    return torch.cat([sel, flag], dim=-1), count


def draw_lags(probs, n: int, device) -> torch.Tensor:
    p = torch.as_tensor(probs, dtype=torch.float32, device=device)
    p = p / p.sum()
    return torch.multinomial(p.expand(n, -1), 1).squeeze(-1)


def ring_step(
    history: torch.Tensor,
    meta_hist: torch.Tensor,
    write: int,
    out_new: torch.Tensor,
    meta_new: torch.Tensor,
    fresh: torch.Tensor,
    lag: torch.Tensor,
    first: bool,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    length = history.shape[0]
    prev = torch.zeros_like(out_new) if first else history[write]
    write = (write + 1) % length
    keep = fresh.view(-1, *([1] * (out_new.dim() - 1)))
    history[write] = torch.where(keep, out_new, prev)
    meta_hist[write] = meta_new
    read = (write - lag) % length
    ar = torch.arange(out_new.shape[0], device=out_new.device)
    return write, history[read, ar], meta_hist[read, ar]


class WorkspaceCloud:
    def __init__(self, cfg, env) -> None:
        self._env = env
        self._scene = pick_mdp.CameraScene(cfg, env)
        self._rays = None
        self._phase = None
        self._lag = None
        self._t_last = None
        self._history = None
        self._meta_hist = None
        self._dr_plane = None
        self._dr_drop = None
        self._write = 0
        self._stamp = None
        self._epoch = 0
        self._out = None
        self.meta = None
        self.params: dict = {}
        self.full_points = None
        self.full_inside = None
        self.fresh = None
        self.lags = None
        self.target_full_mask = None
        self.target_full_count = None
        self.target_sampled_count = None
        env._pc_cloud_owner = self

    def _init_state(self, n: int, dev, shape, latency_probs) -> None:
        length = MAX_LAG + 1
        self._phase = torch.randint(0, CADENCE[1], (n,), device=dev)
        self._lag = draw_lags(latency_probs, n, dev)
        self._dr_plane = torch.zeros(n, device=dev)
        self._dr_drop = torch.zeros(n, device=dev)
        self._draw_dr(torch.arange(n, device=dev))
        self._t_last = torch.zeros(n, dtype=torch.long, device=dev)
        self._history = torch.zeros((length, n, *shape), device=dev)
        self._meta_hist = torch.zeros((length, n, META_DIM), device=dev)
        self._write = 0
        self.lags = self._lag

    def _draw_dr(self, ids: torch.Tensor) -> None:
        dr = self.params.get("dr")
        if dr is None or ids.numel() == 0:
            return
        dev = ids.device
        if dr.fixed:
            self._dr_plane[ids] = float(dr.plane_offset_m)
            self._dr_drop[ids] = float(dr.dropout_max)
        else:
            self._dr_plane[ids] = (
                2.0 * torch.rand(ids.numel(), device=dev) - 1.0
            ) * float(dr.plane_offset_m)
            self._dr_drop[ids] = torch.rand(ids.numel(), device=dev) * float(
                dr.dropout_max
            )

    def reset(self, env_ids=None) -> None:
        self._scene.reset(env_ids)
        self._epoch += 1
        if self._phase is None:
            return
        dev = self._phase.device
        ids = (
            torch.arange(self._phase.shape[0], device=dev)
            if env_ids is None
            else torch.as_tensor(env_ids, device=dev).reshape(-1)
        )
        if ids.numel() == 0:
            return
        self._phase[ids] = torch.randint(0, CADENCE[1], (ids.numel(),), device=dev)
        self._lag[ids] = draw_lags(
            self.params.get("latency_probs", DEFAULT_LATENCY_PROBS), ids.numel(), dev
        )
        self._draw_dr(ids)
        self._t_last[ids] = 0
        self._history[:, ids] = 0.0
        self._meta_hist[:, ids] = 0.0

    def _capture(
        self,
        env,
        sensor_name,
        command_name,
        num_points,
        cutoff_distance,
        min_depth,
        noise_cfg,
        mask_jitter_px,
        scenery_dr,
        augment,
        mode,
        workspace,
        target_channel,
    ):
        img = self._scene(
            env,
            sensor_name,
            command_name,
            cutoff_distance,
            min_depth,
            noise_cfg,
            mask_jitter_px,
            True,
            scenery_dr,
            None,
            None,
            None,
        )
        depth = img[:, 0] * float(cutoff_distance)
        valid = depth < float(cutoff_distance) - 1e-3
        target_px = img[:, 1] > 0.5
        b, h, w = depth.shape
        if self._rays is None or self._rays.shape[:2] != (h, w):
            self._rays = camera_rays(h, w, camera_mod.FOVY_DEG, depth.device)
        sensor = env.scene[sensor_name]
        ci = sensor.camera_idx
        cam_pos = env.sim.model.cam_pos[:, ci].to(torch.float32)
        cam_quat = env.sim.model.cam_quat[:, ci].to(torch.float32)
        pts = unproject(depth, self._rays, cam_pos, cam_quat)
        inside = valid & in_workspace(pts, workspace)
        dr = self.params.get("dr")
        if (
            dr is not None
            and self._dr_plane is not None
            and self._dr_plane.shape[0] == b
        ):
            inside = inside & (
                pts[..., 2] > (workspace.z_min + self._dr_plane).view(b, 1, 1)
            )
            inside = inside & (torch.rand_like(depth) >= self._dr_drop.view(b, 1, 1))
        self.full_points, self.full_inside = pts, inside
        self.last_depth = depth
        tmask = target_px & inside
        self.target_full_mask = tmask
        self.target_full_count = tmask.reshape(b, -1).sum(dim=1)
        if mode == "depth":
            if target_channel != "none":
                raise ValueError(
                    "the target channel is defined for the cloud routes only"
                )
            out = torch.stack(
                [torch.where(inside, depth, torch.zeros_like(depth)), inside.float()],
                dim=1,
            )
            count = inside.reshape(b, -1).sum(dim=1)
            self.target_sampled_count = self.target_full_count
        else:
            idx, count = draw_indices(inside, int(num_points))
            if dr is not None and dr.fixed:
                out, _ = sample_points(
                    pts,
                    inside,
                    int(num_points),
                    bool(augment),
                    idx=idx,
                    jitter_m=dr.jitter_m,
                    frame_offset_m=0.0,
                )
                bias = float(dr.frame_offset_m) / math.sqrt(2.0)
                out = (
                    torch.cat(
                        [out[..., :2] + bias * out[..., 3:4], out[..., 2:]], dim=-1
                    )
                    if bias
                    else out
                )
            else:
                out, _ = sample_points(
                    pts,
                    inside,
                    int(num_points),
                    bool(augment),
                    idx=idx,
                    jitter_m=(dr.jitter_m if dr is not None else None),
                    frame_offset_m=(dr.frame_offset_m if dr is not None else None),
                )
            tflag = torch.gather(tmask.reshape(b, -1).float(), 1, idx) * out[..., 3]
            self.target_sampled_count = tflag.sum(dim=1)
            if target_channel == "oracle":
                out = torch.cat([out, tflag.unsqueeze(-1)], dim=-1)
            elif target_channel == "zero":
                out = torch.cat([out, torch.zeros_like(tflag).unsqueeze(-1)], dim=-1)
        return out, count

    def __call__(
        self,
        env,
        sensor_name: str,
        command_name: str,
        num_points: int = 512,
        cutoff_distance: float = 1.5,
        min_depth: float = 0.05,
        noise_cfg=None,
        mask_jitter_px: int = 0,
        scenery_dr: bool = False,
        latency_probs=DEFAULT_LATENCY_PROBS,
        augment: bool = False,
        mode: str = "cloud",
        workspace: WorkspaceCfg = WORKSPACE,
        target_channel: str = "none",
        dr: CloudDrCfg | None = None,
    ) -> torch.Tensor:
        stamp = (int(env.common_step_counter), self._epoch)
        if stamp == self._stamp and self._out is not None:
            return self._out
        if target_channel not in TARGET_CHANNELS:
            raise ValueError(
                f"target_channel must be one of {TARGET_CHANNELS}, not {target_channel!r}"
            )
        self.params = {
            "latency_probs": tuple(float(x) for x in latency_probs),
            "mode": mode,
            "num_points": int(num_points),
            "target_channel": target_channel,
            "dr": dr,
        }
        out_new, count = self._capture(
            env,
            sensor_name,
            command_name,
            num_points,
            cutoff_distance,
            min_depth,
            noise_cfg,
            mask_jitter_px,
            scenery_dr,
            augment,
            mode,
            workspace,
            target_channel,
        )
        b = out_new.shape[0]
        dev = out_new.device
        if (
            self._phase is None
            or self._history.shape[1] != b
            or self._history.shape[2:] != out_new.shape[1:]
        ):
            self._init_state(b, dev, out_new.shape[1:], latency_probs)
        t = env.episode_length_buf.to(dev).long()
        fresh = fresh_at(t, self._phase)
        self.fresh = fresh
        self._t_last = torch.where(fresh, t, self._t_last)
        age = (t - self._t_last) + self._lag
        valid_frame = count >= MIN_POINTS
        meta_new = torch.stack(
            [
                (age.float() / AGE_NORM).clamp(0.0, 1.0),
                fresh.float(),
                valid_frame.float(),
            ],
            dim=-1,
        )
        self._write, self._out, self.meta = ring_step(
            self._history,
            self._meta_hist,
            self._write,
            out_new,
            meta_new,
            fresh,
            self._lag,
            first=self._stamp is None,
        )
        self._stamp = stamp
        return self._out


def vision_meta(env) -> torch.Tensor:
    owner = getattr(env, "_pc_cloud_owner", None)
    if owner is None or owner.meta is None:
        return torch.zeros(env.num_envs, META_DIM, device=env.device)
    return owner.meta
