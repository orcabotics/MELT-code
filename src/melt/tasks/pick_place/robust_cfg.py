from __future__ import annotations

import dataclasses
import math
import os

from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from melt import camera
from melt.actions import RandomizedPlantHookCfg
from melt.latency import LatencyPrior, apply_latency_prior

from .env_cfg import COMMAND_DERATE as _COMMAND_DERATE_KNOB
from .env_cfg import make_pick_place_env_cfg

_VIS_FLOOR = float(os.environ.get("TARGET_VISIBLE_FLOOR", 0.0))
_VIS_CEIL = os.environ.get("TARGET_VISIBLE_CEIL")
_VIS_CEIL = float(_VIS_CEIL) if _VIS_CEIL is not None else None


def _vis_range(lo: float, hi: float) -> tuple[float, float]:
    lo = max(lo, _VIS_FLOOR)
    hi = hi if _VIS_CEIL is None else _VIS_CEIL
    return (min(lo, hi), max(lo, hi))


_GAP_SCALE = float(os.environ.get("TARGET_GAP_SCALE", 1.0))
_OBS_LATENCY = os.environ.get("OBS_LATENCY_PROBS")
_SMOOTH = float(os.environ.get("SMOOTH_SCALE", 1.0))
_GRIPPER_KP = float(os.environ.get("GRIPPER_KP_SCALE", 1.0))
_SIGHT_RAMP = os.environ.get("SIGHT_RAMP", "1") not in ("0", "false", "False")
HEAVY_DR_PROFILE = {
    "name": "d455_v7_visible",
    "timing": {
        "arm_latency_weights": (0.15, 0.55, 0.30),
        "arm_hold_weights": (0.15, 0.70, 0.15),
        "arm_response": (0.70, 1.00),
        "arm_deadband_rad": (0.0, 0.004),
        "gripper_latency_weights": (0.15, 0.55, 0.30),
        "gripper_hold_weights": (0.10, 0.70, 0.20),
        "gripper_response": (0.55, 1.00),
        "gripper_deadband_m": (0.0, 0.0005),
        "observation_latency_probs": (0.05, 0.15, 0.45, 0.30, 0.05),
    },
    "task": {
        "command_derate": 0.50,
        "transport_progress_weight": 40.0,
        "joint_vel_weight": -6.0e-3,
        "sight_arm_weight": float(os.environ.get("SIGHT_ARM_W", -2.0)),
        "sight_hand_weight": float(os.environ.get("SIGHT_HAND_W", -4.0)),
        "wrist_weight": float(os.environ.get("WRIST_W", 0.8)),
    },
    "robot": {
        "kp_scale": (0.75, 1.25),
        "kd_scale": (0.60, 1.60),
        "joint_friction_scale": (0.50, 1.80),
        "link_mass_scale": (0.80, 1.25),
        "com_shift_m": (-0.002, 0.002),
        "gripper_kp_scale": (0.60, 1.40),
        "gripper_kd_scale": (0.50, 1.80),
    },
    "scene": {
        "table_z_m": (-0.007, 0.007),
        "table_tilt_deg": (-0.5, 0.5),
        "object_mass_kg": (0.03, 0.50),
        "object_friction": (0.25, 1.20),
        "pad_friction": (0.40, 1.30),
    },
    "vision": {
        "camera_position_m": 0.030,
        "camera_rotation_deg": 3.0,
        "depth_strength": 1.35,
        "surface_fill": (0.78, 0.995),
        "texture_penalty": (1.0, 2.8),
        "mask_jitter_px": 2,
        "scenery_dr": True,
        "target_process": {
            "visible_held": _vis_range(0.10, 0.85),
            "visible_approach": _vis_range(0.15, 0.90),
            "mean_gap_held": (20.0 * _GAP_SCALE, 120.0 * _GAP_SCALE),
            "mean_gap_approach": (15.0 * _GAP_SCALE, 110.0 * _GAP_SCALE),
            "confirm_frames": 3,
            "enabled": True,
        },
        "held_proxy_radius": float(os.environ.get("HELD_PROXY_M", 0.0)),
        "wrist": {
            "camera_position_m": 0.006,
            "camera_rotation_deg": 2.5,
            "depth_strength": 1.35,
            "surface_fill": (0.78, 0.995),
            "texture_penalty": (1.0, 2.8),
            "mask_jitter_px": 2,
            "scenery_dr": True,
            "mask_dropout": (10.0, 60.0, 0.28, 0.50),
        },
    },
}


def _plant_cfg(*, gripper: bool = False) -> RandomizedPlantHookCfg:
    t = HEAVY_DR_PROFILE["timing"]
    prefix = "gripper" if gripper else "arm"
    return RandomizedPlantHookCfg(
        latency_weights=t[f"{prefix}_latency_weights"],
        hold_weights=t[f"{prefix}_hold_weights"],
        response_range=t[f"{prefix}_response"],
        deadband_range=t[f"{prefix}_deadband_m" if gripper else "arm_deadband_rad"],
    )


def _scaled_dropout(spec, scale: float):
    if spec is None or scale <= 0.0:
        return None
    lo, hi, k_lo, k_hi = (float(x) for x in spec)
    s = min(float(scale), 1.0)
    return (lo * s, hi * s, 1.0 + (k_lo - 1.0) * s, 1.0 + (k_hi - 1.0) * s)


def apply_heavy_dr(
    cfg, *, vision: bool, wrist: bool = False, mask_dropout_scale: float = 1.0
) -> dict:
    robot = HEAVY_DR_PROFILE["robot"]
    scene = HEAVY_DR_PROFILE["scene"]
    task = HEAVY_DR_PROFILE.get("task", {})
    if "command_derate" in task:
        from melt import robot as piper

        derate = (
            task["command_derate"]
            if _COMMAND_DERATE_KNOB is None
            else _COMMAND_DERATE_KNOB
        )
        cfg.actions["arm"].velocity_limit = piper.command_rate_limit(derate)
    if "transport_progress_weight" in task and "transport_progress" in cfg.rewards:
        cfg.rewards["transport_progress"].weight = float(
            task["transport_progress_weight"]
        )
    if "joint_vel_weight" in task and "joint_vel" in cfg.rewards:
        cfg.rewards["joint_vel"].weight = float(task["joint_vel_weight"])
    for key, reward, curr, ref in (
        ("sight_arm_weight", "sight_arm", "sight_arm_weight", -1),
        ("sight_hand_weight", "sight_hand", "sight_hand_weight", -1),
        ("wrist_weight", "wrist_side_on", "wrist_decay", 0),
    ):
        if key not in task or reward not in cfg.rewards:
            continue
        w = float(task[key])
        if curr in cfg.curriculum and _SIGHT_RAMP:
            stages = cfg.curriculum[curr].params["stages"]
            base = float(stages[ref]["weight"])
            scale = w / base if base else 0.0
            for stage in stages:
                stage["weight"] = float(stage["weight"]) * scale
            cfg.rewards[reward].weight = float(stages[0]["weight"])
        else:
            cfg.rewards[reward].weight = w
            if curr in cfg.curriculum:
                for stage in cfg.curriculum[curr].params["stages"]:
                    stage["weight"] = w
    if _SMOOTH != 1.0:
        for reward, curr in (
            ("action_rate", "action_rate_weight"),
            ("action_acc", "action_acc_weight"),
        ):
            if reward in cfg.rewards:
                cfg.rewards[reward].weight = float(cfg.rewards[reward].weight) * _SMOOTH
            if curr in cfg.curriculum:
                for stage in cfg.curriculum[curr].params["stages"]:
                    stage["weight"] = float(stage["weight"]) * _SMOOTH
        for reward in ("joint_vel", "joint_acc", "joint_torques", "mech_power"):
            if reward in cfg.rewards:
                cfg.rewards[reward].weight = float(cfg.rewards[reward].weight) * _SMOOTH
    cfg.actions["arm"].command_hooks = (_plant_cfg(),)
    cfg.actions["gripper"].command_hooks = (_plant_cfg(gripper=True),)
    base_pose = cfg.events["reset_base"].params["pose_range"]
    base_pose.update(
        {
            "z": scene["table_z_m"],
            "roll": tuple(math.radians(x) for x in scene["table_tilt_deg"]),
            "pitch": tuple(math.radians(x) for x in scene["table_tilt_deg"]),
        }
    )
    for name, event in cfg.events.items():
        if name.startswith("object_shape"):
            event.params["mass_range"] = scene["object_mass_kg"]
            event.params["friction_range"] = scene["object_friction"]
    cfg.events["pad_friction"].params["ranges"] = scene["pad_friction"]
    cfg.events["robust_pd_gains"] = EventTermCfg(
        func=dr.pd_gains,
        mode="reset",
        params={
            "kp_range": robot["kp_scale"],
            "kd_range": robot["kd_scale"],
            "operation": "scale",
            "asset_cfg": SceneEntityCfg("robot", actuator_ids=[0, 1, 2, 3]),
        },
    )
    cfg.events["robust_joint_friction"] = EventTermCfg(
        func=dr.joint_friction,
        mode="reset",
        params={
            "ranges": robot["joint_friction_scale"],
            "operation": "scale",
            "asset_cfg": SceneEntityCfg("robot", joint_names=("joint[1-6]",)),
        },
    )
    cfg.events["robust_gripper_gains"] = EventTermCfg(
        func=dr.pd_gains,
        mode="reset",
        params={
            "kp_range": tuple(x * _GRIPPER_KP for x in robot["gripper_kp_scale"]),
            "kd_range": robot["gripper_kd_scale"],
            "operation": "scale",
            "asset_cfg": SceneEntityCfg("robot", actuator_ids=[4]),
        },
    )
    mass_lo, mass_hi = robot["link_mass_scale"]
    cfg.events["robust_link_inertia"] = EventTermCfg(
        func=dr.pseudo_inertia,
        mode="startup",
        params={
            "alpha_range": (0.5 * math.log(mass_lo), 0.5 * math.log(mass_hi)),
            "t_range": robot["com_shift_m"],
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=("link[1-6]", "gripper_base", "gripper_link[12]"),
            ),
        },
    )
    if vision:
        v = HEAVY_DR_PROFILE["vision"]
        event = cfg.events["camera_pose"]
        event.mode = "reset"
        event.params.update(
            {
                "pos_jitter": v["camera_position_m"],
                "rot_jitter": math.radians(v["camera_rotation_deg"]),
            }
        )
        term = cfg.observations["camera"].terms["scene"]
        base_noise = term.params["noise_cfg"]
        term.params["noise_cfg"] = dataclasses.replace(
            camera.DEPTH_NOISE,
            strength=v["depth_strength"],
            surface_fill=v["surface_fill"],
            texture_penalty=v["texture_penalty"],
        )
        del base_noise
        term.params["mask_jitter_px"] = v["mask_jitter_px"]
        term.params["scenery_dr"] = bool(v.get("scenery_dr", False))
        term.params["mask_dropout"] = _scaled_dropout(
            v.get("mask_dropout"), mask_dropout_scale
        )
        term.params["target_process"] = v.get("target_process")
        term.params["held_proxy_radius"] = v.get("held_proxy_radius")
        if wrist:
            w = v["wrist"]
            wevent = cfg.events["wrist_camera_pose"]
            wevent.mode = "reset"
            wevent.params.update(
                {
                    "pos_jitter": w["camera_position_m"],
                    "rot_jitter": math.radians(w["camera_rotation_deg"]),
                }
            )
            wterm = cfg.observations["wrist"].terms["scene"]
            wterm.params["noise_cfg"] = dataclasses.replace(
                camera.WRIST_DEPTH_NOISE,
                strength=w["depth_strength"],
                surface_fill=w["surface_fill"],
                texture_penalty=w["texture_penalty"],
            )
            wterm.params["mask_jitter_px"] = w["mask_jitter_px"]
            wterm.params["scenery_dr"] = bool(w.get("scenery_dr", False))
            wterm.params["mask_dropout"] = _scaled_dropout(
                w.get("mask_dropout"), mask_dropout_scale
            )
        probs = HEAVY_DR_PROFILE["timing"]["observation_latency_probs"]
        if _OBS_LATENCY:
            probs = tuple(float(x) for x in _OBS_LATENCY.split(","))
            total = sum(probs)
            if total <= 0:
                raise ValueError(f"OBS_LATENCY_PROBS sums to {total}")
            probs = tuple(x / total for x in probs)
            HEAVY_DR_PROFILE["timing"]["observation_latency_probs"] = probs
        apply_latency_prior(cfg, LatencyPrior(probs), seed=20260827)
    return HEAVY_DR_PROFILE


def make_robust_env_cfg(
    *,
    play: bool = False,
    vision: bool = False,
    wrist: bool = False,
    mask_dropout_scale: float = 1.0,
    bounded_actions: bool = True,
):
    cfg = make_pick_place_env_cfg(
        play=play, vision=vision, wrist=wrist, bounded_actions=bounded_actions
    )
    apply_heavy_dr(
        cfg, vision=vision, wrist=wrist, mask_dropout_scale=mask_dropout_scale
    )
    return cfg
