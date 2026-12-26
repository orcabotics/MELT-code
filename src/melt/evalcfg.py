from __future__ import annotations

import dataclasses
from typing import Any

import torch

from melt import action_api

SENSOR_CHOICES: tuple[str, ...] = ("clean", "measured", "task")
WEIGHT_KEYS: tuple[str, ...] = ("student_state_dict", "actor_state_dict")


def weights_in(checkpoint: dict[str, Any]) -> tuple[str, dict[str, torch.Tensor]]:
    for key in WEIGHT_KEYS:
        if key in checkpoint:
            return key, checkpoint[key]
    raise ValueError(
        f"checkpoint holds none of {WEIGHT_KEYS}; keys are {sorted(checkpoint)}"
    )


def evaluated_network(runner) -> torch.nn.Module:
    alg = getattr(runner, "alg", None)
    for name in ("_raw_student", "_raw_actor", "student", "actor"):
        net = getattr(alg, name, None)
        if isinstance(net, torch.nn.Module):
            return net
    raise TypeError(
        f"{type(runner).__name__}.alg ({type(alg).__name__}) has neither a "
        "student nor an actor to load into"
    )


def load_weights(
    runner, checkpoint_path: str, device: str | None = None
) -> dict[str, Any]:
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    key, weights = weights_in(raw)
    env = getattr(runner, "env", None)
    api_record = (
        action_api.check(raw, action_api.for_env(env), where=checkpoint_path)
        if env is not None
        else {"status": "unchecked-no-env"}
    )
    net = evaluated_network(runner)
    net.load_state_dict(weights, strict=True)
    after = net.state_dict()
    missing = [k for k in weights if k not in after]
    if missing:
        raise RuntimeError(f"{missing[:3]} not in the network after loading")
    unequal = [
        k
        for k, v in weights.items()
        if not torch.equal(after[k].detach().cpu(), v.detach().cpu())
    ]
    if unequal:
        raise RuntimeError(
            f"{len(unequal)} of {len(weights)} tensors did not arrive "
            f"(first: {unequal[0]}); the runner's network is not the one loaded"
        )
    filled = [
        n for n, m in net.named_modules() if getattr(m, "std_min_filled_on_load", False)
    ]
    return {
        "key": key,
        "n_tensors": len(weights),
        "iter": raw.get("iter"),
        "action_api": api_record,
        "config_buffers_filled": filled,
    }


def load_policy(runner, checkpoint_path: str, device: str | None = None):
    load_weights(runner, checkpoint_path, device)
    return runner.get_inference_policy(device=device)


def _camera_term(env_cfg):
    obs = env_cfg.observations
    group = obs.get("camera") if isinstance(obs, dict) else getattr(obs, "camera", None)
    if group is None:
        return None
    return group.terms["scene"]


def sensor_provenance(env_cfg, setting: str | None = None) -> dict[str, Any]:
    term = _camera_term(env_cfg)
    if term is None:
        return {"setting": setting, "camera": None}
    noise = term.params.get("noise_cfg")
    out: dict[str, Any] = {
        "setting": setting,
        "camera": {
            "noise_model": type(noise).__name__ if noise is not None else None,
            "mask_jitter_px": term.params.get("mask_jitter_px"),
        },
    }
    for f in ("strength", "surface_fill", "texture_penalty"):
        if noise is not None and hasattr(noise, f):
            v = getattr(noise, f)
            out["camera"][f] = list(v) if isinstance(v, (tuple, list)) else v
    pose = (
        (env_cfg.events or {}).get("camera_pose")
        if hasattr(env_cfg, "events")
        else None
    )
    if pose is not None:
        out["camera_pose"] = {
            "mode": getattr(pose, "mode", None),
            **{k: pose.params.get(k) for k in ("pos_jitter", "rot_jitter")},
        }
    return out


def apply_sensor(env_cfg, task: str, setting: str) -> dict[str, Any]:
    if setting not in SENSOR_CHOICES:
        raise ValueError(f"sensor must be one of {SENSOR_CHOICES}, not {setting!r}")
    term = _camera_term(env_cfg)
    if term is None:
        return sensor_provenance(env_cfg, setting)
    if setting == "clean":
        term.params["noise_cfg"] = dataclasses.replace(
            term.params["noise_cfg"], strength=0.0
        )
        term.params["mask_jitter_px"] = 0
    elif setting == "measured":
        from mjlab.tasks.registry import load_env_cfg

        train_term = _camera_term(load_env_cfg(task, play=False))
        if train_term is None:
            raise ValueError(f"{task} has no camera term in its training config")
        term.params["noise_cfg"] = train_term.params["noise_cfg"]
        term.params["mask_jitter_px"] = train_term.params["mask_jitter_px"]
    return sensor_provenance(env_cfg, setting)
