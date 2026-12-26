from __future__ import annotations

import math

import numpy as np
import torch
from mjlab.managers.event_manager import requires_model_fields
from mjlab.sensor import CameraSensorCfg

from melt import d455_noise, depth_noise

CAMERA_NAME = "scene_cam"
PARENT_BODY = "robot/base_link"
CAMERA_POS = (-0.45412298521619643, 0.7674826404014604, 0.4887319349211286)
CAMERA_AIM = (0.01973900232618861, 0.4720208499413744, -0.01103385281335817)
CAMERA_QUAT = (
    0.45621114674051794,
    0.1920645871413448,
    -0.36009682378417324,
    -0.7907672612447207,
)
FOVY_DEG = 52.0
WIDTH, HEIGHT = 224, 168
CUTOFF_M = 1.5
POS_JITTER_M = 0.020
ROT_JITTER_RAD = math.radians(2.0)
DEPTH_NOISE = d455_noise.DEPTH_NOISE
MASK_JITTER_PX = 1


def look_at_quat(pos, target=CAMERA_AIM) -> tuple[float, float, float, float]:
    pos = np.asarray(pos, dtype=float)
    fwd = np.asarray(target, dtype=float) - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    R = np.stack([right, up, -fwd], axis=1)
    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    q = np.array(
        [
            w,
            (R[2, 1] - R[1, 2]) / (4 * w),
            (R[0, 2] - R[2, 0]) / (4 * w),
            (R[1, 0] - R[0, 1]) / (4 * w),
        ]
    )
    q /= np.linalg.norm(q)
    return tuple(float(x) for x in q)


def quat_matrix(quat=CAMERA_QUAT) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def fovx_deg(fovy: float = FOVY_DEG, width: int = WIDTH, height: int = HEIGHT) -> float:
    return 2 * math.degrees(
        math.atan(math.tan(math.radians(fovy / 2)) * width / height)
    )


def f_px_per_rad(fovy: float = FOVY_DEG, height: int = HEIGHT) -> float:
    return 0.5 * height / math.tan(math.radians(fovy) / 2)


def camera_cfg(width: int = WIDTH, height: int = HEIGHT) -> CameraSensorCfg:
    return CameraSensorCfg(
        name=CAMERA_NAME,
        parent_body=PARENT_BODY,
        pos=CAMERA_POS,
        quat=CAMERA_QUAT,
        fovy=FOVY_DEG,
        width=width,
        height=height,
        data_types=("depth", "segmentation"),
        use_textures=False,
        use_shadows=False,
        enabled_geom_groups=(0, 2),
    )


WRIST_CAMERA_NAME = "wrist_cam"
WRIST_PARENT_BODY = "robot/gripper_base"
WRIST_CAMERA_POS = (0.0, 0.0, 0.0065)
WRIST_CAMERA_QUAT = (0.0, 0.7071067811865476, 0.7071067811865476, 0.0)
WRIST_FOVY_DEG = 70.0
WRIST_CUTOFF_M = 0.8
WRIST_POS_JITTER_M = 0.004
WRIST_ROT_JITTER_RAD = math.radians(1.5)
WRIST_DEPTH_NOISE = depth_noise.DepthNoiseCfg()


def wrist_camera_cfg(width: int = WIDTH, height: int = HEIGHT) -> CameraSensorCfg:
    return CameraSensorCfg(
        name=WRIST_CAMERA_NAME,
        parent_body=WRIST_PARENT_BODY,
        pos=WRIST_CAMERA_POS,
        quat=WRIST_CAMERA_QUAT,
        fovy=WRIST_FOVY_DEG,
        width=width,
        height=height,
        data_types=("depth", "segmentation"),
        use_textures=False,
        use_shadows=False,
        enabled_geom_groups=(0, 2),
    )


@requires_model_fields("cam_pos", "cam_quat")
def randomize_camera_pose(
    env,
    env_ids: torch.Tensor | None,
    pos_jitter: float = POS_JITTER_M,
    rot_jitter: float = ROT_JITTER_RAD,
    sensor_name: str = CAMERA_NAME,
    nominal_pos: tuple[float, float, float] = CAMERA_POS,
    nominal_quat: tuple[float, float, float, float] = CAMERA_QUAT,
) -> None:
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device)
    n = int(env_ids.numel())
    if n == 0:
        return
    cam_idx = env.scene.sensors[sensor_name].camera_idx
    base = torch.tensor(nominal_pos, device=env.device)
    pos = base + (2 * torch.rand(n, 3, device=env.device) - 1) * pos_jitter
    axis = torch.nn.functional.normalize(torch.randn(n, 3, device=env.device), dim=-1)
    ang = (2 * torch.rand(n, 1, device=env.device) - 1) * rot_jitter
    k = torch.sin(ang / 2) * axis
    dq = torch.cat([torch.cos(ang / 2), k], dim=-1)
    q = torch.tensor(nominal_quat, device=env.device).expand(n, 4)
    w0, v0 = dq[:, :1], dq[:, 1:]
    w1, v1 = q[:, :1], q[:, 1:]
    quat = torch.cat(
        [
            w0 * w1 - (v0 * v1).sum(-1, keepdim=True),
            w0 * v1 + w1 * v0 + torch.cross(v0, v1, dim=-1),
        ],
        dim=-1,
    )
    quat = torch.nn.functional.normalize(quat, dim=-1)
    env.sim.model.cam_pos[env_ids, cam_idx] = pos
    env.sim.model.cam_quat[env_ids, cam_idx] = quat
