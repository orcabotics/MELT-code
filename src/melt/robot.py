from __future__ import annotations

import dataclasses
import functools
import os
from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from melt import layout

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_URDF = _REPO_ROOT / "assets/robot/piper_x.urdf"
PIPER_X_URDF = Path(os.environ.get("PIPER_X_URDF", _DEFAULT_URDF))
if not PIPER_X_URDF.exists():
    raise FileNotFoundError(
        f"PiPER-X URDF not found at {PIPER_X_URDF}. "
        "Check assets/robot or set PIPER_X_URDF."
    )
GRASP_SITE_POS = (0.0, 0.0, 0.1265)
_PAD_POS = (0.0, -0.0115, 0.003)
_PAD_SIZE = (0.0148, 0.0115, 0.003)
TABLE_GUARD_MARGIN_M = 0.005
ARM_JOINT_EXPR = ("joint[1-6]",)
GRASP_SITE = ("grasp_site",)
FINGER_PADS = ("[lr]f_pad",)
PALM_GEOMS = ("gripper_base_collision",)
EE_BODY = "link6"
VIEWER_BODY = "base_link"
GHOST_LINKS = ("link[2-5]",)


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(PIPER_X_URDF))
    for body in spec.bodies:
        if not body.name or body.name == "world":
            continue
        for geom in body.geoms:
            if geom.contype == 0 and geom.conaffinity == 0:
                geom.name = f"{body.name}_visual"
                geom.group = 2
            else:
                geom.name = f"{body.name}_collision"
                geom.group = 3
    for body_name, pad_name in (
        ("gripper_link1", "lf_pad"),
        ("gripper_link2", "rf_pad"),
    ):
        spec.body(body_name).add_geom(
            name=pad_name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=_PAD_POS,
            size=_PAD_SIZE,
            group=3,
        )
        spec.body(body_name).add_geom(
            name=pad_name.replace("_pad", "_table_guard"),
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=_PAD_POS,
            size=_PAD_SIZE,
            group=5,
        )
    spec.body("gripper_base").add_site(
        name="grasp_site", pos=GRASP_SITE_POS, size=[0.005, 0.005, 0.005], group=5
    )
    eq = spec.add_equality()
    eq.type = mujoco.mjtEq.mjEQ_JOINT
    eq.objtype = mujoco.mjtObj.mjOBJ_JOINT
    eq.name1 = "gripper_joint2"
    eq.name2 = "gripper_joint1"
    eq.data[:5] = [0.0, -1.0, 0.0, 0.0, 0.0]
    eq.solref = [0.005, 1.0]
    ex = spec.add_exclude()
    ex.bodyname1 = "gripper_link1"
    ex.bodyname2 = "gripper_link2"
    for joint in spec.joints:
        if joint.name.startswith("joint"):
            joint.frictionloss = 0.3
            joint.armature = 0.005
        elif joint.name.startswith("gripper_joint"):
            joint.armature = 0.005
            joint.damping[:] = 1.0
            joint.solref_limit = [0.005, 1.0]
    return spec


SYSID_GAINS: dict[str, tuple[float, float]] = {
    "joint[1-3]": (125.0, 6.5),
    "joint4": (60.0, 4.0),
    "joint5": (60.0, 3.0),
    "joint6": (40.0, 2.0),
}
SYSID_COULOMB_NM: dict[str, float] = {
    "joint1": 0.25,
    "joint2": 1.13,
    "joint3": 0.54,
    "joint4": 0.08,
    "joint5": 0.03,
    "joint6": 0.05,
}
JOINT_TRIP_RAD_S: dict[str, float] = {
    "joint1": 3.1415927,
    "joint2": 3.3510322,
    "joint3": 3.1415927,
    "joint4": 3.9269908,
    "joint5": 3.9269908,
    "joint6": 3.9269908,
}
COMMAND_DERATE = 0.62


def command_rate_limit(derate: float) -> dict[str, float]:
    return {j: float(derate) * v for j, v in JOINT_TRIP_RAD_S.items()}


COMMAND_RATE_LIMIT_RAD_S: dict[str, float] = command_rate_limit(COMMAND_DERATE)
GRIPPER_RATE_LIMIT_M_S = 0.10
GRIPPER_FORCE_N = 10.0
GRIPPER_STIFFNESS = 1000.0
GRIPPER_DAMPING = 20.0
SAFE_TARGET_CLIP: dict[str, tuple[float, float]] = {
    "joint1": (-2.6179938, 2.6179938),
    "joint2": (0.0, 3.1415926),
    "joint3": (-2.9670597, 0.0),
    "joint4": (-1.5533430, 1.5533430),
    "joint5": (-1.3089969, 1.3089969),
    "joint6": (-2.0943951, 2.0943951),
}
GRIPPER_JOINT_EXPR = ("gripper_joint1",)
GRIPPER_OPEN_M = 0.05
PAD_PRIORITY = 3


@dataclasses.dataclass(frozen=True)
class RobotProfile:
    name: str
    wrist_payload_kg: float = 0.0
    wrist_payload_pos: tuple[float, float, float] = (0.0, 0.0, 0.08)
    payload_gravcomp: float = 0.0
    arm_gravcomp: float = 1.0


BARE_GRIPPER = RobotProfile(name="bare_gripper")
WRIST_SENSOR_PAYLOAD_4P1N = RobotProfile(
    name="wrist_sensor_payload_4p1N",
    wrist_payload_kg=4.1 / 9.81,
    wrist_payload_pos=(0.0, 0.0, 0.08),
    payload_gravcomp=0.0,
)
PROFILES: dict[str, RobotProfile] = {
    p.name: p for p in (BARE_GRIPPER, WRIST_SENSOR_PAYLOAD_4P1N)
}
PICK_HOME_KEYFRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.0037840020355038384),
    rot=(0.9999703224374927, 0.007694792341192091, 0.0003800198450988439, 0.0),
    joint_pos={
        "joint1": 0.06 + layout.WORKSPACE_YAW_RAD,
        "joint2": 1.72,
        "joint3": -1.25,
        "joint4": 1.13,
        "gripper_joint1": GRIPPER_OPEN_M,
        "gripper_joint2": -GRIPPER_OPEN_M,
    },
    joint_vel={".*": 0.0},
)
PICK_COLLISION = CollisionCfg(
    geom_names_expr=(".*_collision", "[lr]f_pad", "[lr]f_table_guard"),
    contype={
        "[lr]f_table_guard": 2,
        "(link6|gripper_base)_collision": 1,
        "[lr]f_pad": 1,
        ".*_collision": 0,
    },
    conaffinity={
        "[lr]f_table_guard": 0,
        "(link6|gripper_base)_collision": 1,
        "[lr]f_pad": 1,
        ".*_collision": 0,
    },
    condim={
        "[lr]f_table_guard": 1,
        "[lr]f_pad": 6,
        ".*_collision": 3,
    },
    friction={
        "[lr]f_pad": (1.0, 5e-3, 5e-4),
        ".*_collision": (0.6,),
    },
    solref={
        "[lr]f_pad": (0.008, 1.0),
    },
    solimp={
        "[lr]f_pad": (0.95, 0.99, 0.001),
    },
    priority={
        "[lr]f_table_guard": 0,
        "[lr]f_pad": PAD_PRIORITY,
        ".*_collision": 0,
    },
    margin={"[lr]f_table_guard": TABLE_GUARD_MARGIN_M},
    gap={"[lr]f_table_guard": TABLE_GUARD_MARGIN_M},
)


def get_pick_spec(profile: RobotProfile = BARE_GRIPPER) -> mujoco.MjSpec:
    spec = get_spec()
    for joint in spec.joints:
        coulomb = SYSID_COULOMB_NM.get(joint.name)
        if coulomb is not None:
            joint.frictionloss = coulomb
    for body in spec.bodies:
        if body.name and body.name != "world":
            body.gravcomp = profile.arm_gravcomp
    if profile.wrist_payload_kg > 0.0:
        payload = spec.body("gripper_base").add_body(
            name="wrist_payload", pos=profile.wrist_payload_pos
        )
        payload.gravcomp = profile.payload_gravcomp
        payload.add_geom(
            name="wrist_payload_mass",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=(0.02, 0.0, 0.0),
            contype=0,
            conaffinity=0,
            mass=profile.wrist_payload_kg,
            rgba=(0.30, 0.30, 0.35, 0.7),
            group=2,
        )
    return spec


def _sysid_actuators() -> tuple[BuiltinPositionActuatorCfg, ...]:
    arm = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(expr,), stiffness=kp, damping=kd, effort_limit=100
        )
        for expr, (kp, kd) in SYSID_GAINS.items()
    )
    gripper = BuiltinPositionActuatorCfg(
        target_names_expr=GRIPPER_JOINT_EXPR,
        stiffness=GRIPPER_STIFFNESS,
        damping=GRIPPER_DAMPING,
        effort_limit=GRIPPER_FORCE_N,
    )
    return arm + (gripper,)


def get_pick_robot_cfg(profile: RobotProfile | str = BARE_GRIPPER) -> EntityCfg:
    if isinstance(profile, str):
        profile = PROFILES[profile]
    return EntityCfg(
        init_state=PICK_HOME_KEYFRAME,
        collisions=(PICK_COLLISION,),
        spec_fn=functools.partial(get_pick_spec, profile),
        articulation=EntityArticulationInfoCfg(
            actuators=_sysid_actuators(), soft_joint_pos_limit_factor=0.9
        ),
    )


PICK_ARM_SCALE: dict[str, float] = {
    "joint1": 0.90,
    "joint2": 0.60,
    "joint3": 0.75,
    "joint4": 0.40,
    "joint5": 0.30,
    "joint6": 1.60,
}
GRIPPER_SCALE = GRIPPER_OPEN_M / 2.0
GRIPPER_OFFSET = GRIPPER_OPEN_M / 2.0
GRIPPER_CLIP: dict[str, tuple[float, float]] = {"gripper_joint1": (0.0, GRIPPER_OPEN_M)}
BOUNDED_ARM_SCALE: dict[str, float] = {
    j: (hi - lo) / 2.0 for j, (lo, hi) in SAFE_TARGET_CLIP.items()
}
BOUNDED_ARM_OFFSET: dict[str, float] = {
    j: (hi + lo) / 2.0 for j, (lo, hi) in SAFE_TARGET_CLIP.items()
}
ARM_JOINT_ORDER = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")


def action_spec(
    convention: str,
    default_joint_pos: dict[str, float] | None = None,
    *,
    command_derate: float | None = None,
    control_dt: float = 0.02,
    accel_limit: float | None = None,
) -> dict:
    if convention == "bounded":
        scale = [BOUNDED_ARM_SCALE[j] for j in ARM_JOINT_ORDER]
        offset = [BOUNDED_ARM_OFFSET[j] for j in ARM_JOINT_ORDER]
    elif convention == "bounded_delta":
        if command_derate is None:
            command_derate = COMMAND_DERATE
        scale = [
            float(command_derate) * JOINT_TRIP_RAD_S[j] * control_dt
            for j in ARM_JOINT_ORDER
        ]
        offset = [0.0 for _ in ARM_JOINT_ORDER]
    elif convention == "v1":
        if default_joint_pos is None:
            raise ValueError("the v1 convention's offset is the default joint position")
        scale = [PICK_ARM_SCALE[j] for j in ARM_JOINT_ORDER]
        offset = [float(default_joint_pos[j]) for j in ARM_JOINT_ORDER]
    else:
        raise ValueError(f"unknown action convention {convention!r}")
    spec = {
        "convention": convention,
        "squashed": convention in ("bounded", "bounded_delta"),
        "joints": list(ARM_JOINT_ORDER) + ["gripper_joint1"],
        "scale": scale + [GRIPPER_SCALE],
        "offset": offset + [GRIPPER_OFFSET],
        "clip_lo": [SAFE_TARGET_CLIP[j][0] for j in ARM_JOINT_ORDER]
        + [GRIPPER_CLIP["gripper_joint1"][0]],
        "clip_hi": [SAFE_TARGET_CLIP[j][1] for j in ARM_JOINT_ORDER]
        + [GRIPPER_CLIP["gripper_joint1"][1]],
    }
    if convention == "bounded_delta":
        spec["delta"] = [True] * len(ARM_JOINT_ORDER) + [False]
        if accel_limit is not None:
            spec["accel_limit"] = float(accel_limit)
    return spec
