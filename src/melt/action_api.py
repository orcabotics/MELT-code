from __future__ import annotations

import hashlib
import json
from typing import Any

VERSION = {"v1": 1, "bounded": 2, "bounded_delta": 3}


class ActionApiError(RuntimeError):
    pass


def _rounded(x):
    if isinstance(x, float):
        return round(x, 6)
    if isinstance(x, dict):
        return {k: _rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_rounded(v) for v in x]
    return x


def spec_hash(spec: dict) -> str:
    return hashlib.sha256(
        json.dumps(_rounded(spec), sort_keys=True).encode()
    ).hexdigest()[:16]


def for_convention(
    convention: str,
    default_joint_pos: dict[str, float] | None = None,
    *,
    command_derate: float | None = None,
    accel_limit: float | None = None,
) -> dict[str, Any]:
    from melt import robot as piper

    return api_of(
        piper.action_spec(
            convention,
            default_joint_pos,
            command_derate=command_derate,
            accel_limit=accel_limit,
        )
    )


def api_of(spec: dict) -> dict[str, Any]:
    return {
        "version": VERSION[spec["convention"]],
        "convention": spec["convention"],
        "spec_hash": spec_hash(spec),
    }


def _convention_of(arm_cfg) -> str:
    if not bool(getattr(arm_cfg, "bounded", False)):
        return "v1"
    return "bounded_delta" if bool(getattr(arm_cfg, "delta", False)) else "bounded"


def spec_for_env_cfg(
    env_cfg, default_joint_pos: dict[str, float] | None = None
) -> dict:
    from melt import robot as piper

    arm = env_cfg.actions["arm"]
    limits = getattr(arm, "velocity_limit", None) or {}
    derate = (
        float(limits["joint1"]) / piper.JOINT_TRIP_RAD_S["joint1"]
        if "joint1" in limits
        else None
    )
    accel = getattr(arm, "accel_limit", None)
    sim, decimation = (
        getattr(env_cfg, "sim", None),
        getattr(env_cfg, "decimation", None),
    )
    dt = (
        float(sim.mujoco.timestep) * int(decimation)
        if sim is not None and decimation is not None
        else 0.02
    )
    return piper.action_spec(
        _convention_of(arm),
        default_joint_pos,
        command_derate=derate,
        accel_limit=None if accel is None else float(accel),
        control_dt=dt,
    )


def for_env_cfg(env_cfg, default_joint_pos: dict[str, float]) -> dict[str, Any]:
    return api_of(spec_for_env_cfg(env_cfg, default_joint_pos))


def for_env(env) -> dict[str, Any]:
    env = getattr(env, "unwrapped", env)
    robot = env.scene["robot"]
    return for_env_cfg(
        env.cfg, dict(zip(robot.joint_names, robot.data.default_joint_pos[0].tolist()))
    )


def stamp(infos: dict | None, api: dict[str, Any]) -> dict:
    return {**(infos or {}), "action_api": dict(api)}


def read(loaded: dict) -> dict | None:
    infos = loaded.get("infos") if isinstance(loaded, dict) else None
    api = infos.get("action_api") if isinstance(infos, dict) else None
    return dict(api) if isinstance(api, dict) else None


def check(loaded, expected, *, where="checkpoint"):
    api = read(loaded)
    if api is None:
        raise ActionApiError(f"{where} lacks action metadata")
    if (
        api.get("version") != expected["version"]
        or api.get("spec_hash") != expected["spec_hash"]
    ):
        raise ActionApiError(
            f"{where} was trained under action convention {api.get('convention')!r} "
            f"(version {api.get('version')}, spec {api.get('spec_hash')}); this task runs "
            f"{expected['convention']!r} (version {expected['version']}, spec "
            f"{expected['spec_hash']}).  Refusing: the same number would move a different joint."
        )
    return {"status": "ok", "api": api}
