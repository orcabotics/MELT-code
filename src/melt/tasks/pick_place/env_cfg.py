from __future__ import annotations

import copy
import dataclasses
import math
import os

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.envs.mdp import dr
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.utils.spec_config import GeomCfg
from mjlab.viewer import ViewerConfig

from melt import camera, layout, objects, shapes
from melt import robot as piper
from melt.actions import RateLimitedJointPositionActionCfg
from melt.tasks.pick_place import mdp as pick_mdp

OBJECT = "object"
BIN = "bin"
TASK = "pick"
PAD_SENSOR = "pad_contact"
PALM_SENSOR = "palm_contact"
TABLE_GUARD_SENSOR = "table_clearance_guard"
TABLE_IMPACT_SENSOR = "robot_table_impact"
CONTROL_DECIMATION = 10
SPAWN_RADIUS = (0.24, 0.46)
SPAWN_ANGLE = layout.rotate_angle_range((-0.14, 0.73))
EE_ENVELOPE_RADIUS = (0.14, 0.54)
EE_ENVELOPE_ANGLE = layout.rotate_angle_range((-1.05, 1.05))
OBJECT_LOST_RADIUS = (0.10, 0.58)
OBJECT_LOST_ANGLE = layout.rotate_angle_range((-1.22, 1.22))
OBJECT_ALLOWED_RADIUS = (0.15, 0.55)
OBJECT_ALLOWED_ANGLE = layout.rotate_angle_range((-0.95, 0.90))
PUSH_PENALTY_W = float(os.environ.get("PUSH_PENALTY_W", "0"))
APPROACH_SPEED_W = float(os.environ.get("APPROACH_SPEED_W", "0"))


def _knob(name: str, default: str = "0") -> float:
    return float(os.environ.get(name, default))


def _optional_knob(name: str) -> float | None:
    v = os.environ.get(name, "")
    return None if v in ("", "none", "None") else float(v)


JAW_ALIGN_W = _knob("JAW_ALIGN_W")
TOP_DOWN_W = _knob("TOP_DOWN_W")
COMMAND_ACC_W = _knob("COMMAND_ACC_W")
COMMAND_REVERSAL_W = _knob("COMMAND_REVERSAL_W")
COMMAND_DERATE = _optional_knob("PIPER_COMMAND_DERATE")
ACTION_DELTA = os.environ.get("PIPER_ACTION_DELTA", "0") not in (
    "",
    "0",
    "false",
    "False",
)
ACCEL_LIMIT = _optional_knob("PIPER_ACCEL_LIMIT")
OBJECT_ASTRAY_MARGIN_M = 0.03
OBJECT_ASTRAY_DWELL_S = 1.0
OBJECT_ASTRAY_TERMINATE = os.environ.get("OBJECT_ASTRAY_TERMINATE", "1") not in (
    "0",
    "false",
    "False",
)
EE_CEILING = 0.30
STEPS_PER_ITERATION = 32


def arm() -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=piper.ARM_JOINT_EXPR)


def arm_actuators() -> SceneEntityCfg:
    return SceneEntityCfg("robot", actuator_names=piper.ARM_JOINT_EXPR)


def ee() -> SceneEntityCfg:
    return SceneEntityCfg("robot", site_names=piper.GRASP_SITE)


def ghost_links() -> SceneEntityCfg:
    return SceneEntityCfg("robot", body_names=piper.GHOST_LINKS)


def sight_arm() -> SceneEntityCfg:
    return SceneEntityCfg("robot", body_names=("link[2-6]",))


def sight_hand() -> SceneEntityCfg:
    return SceneEntityCfg("robot", body_names=("gripper_base", "gripper_link[12]"))


def fingers() -> SceneEntityCfg:
    return SceneEntityCfg("robot", body_names=("gripper_link[12]",))


def _ramp(
    name: str, a: float, b: float, c: float, at_b: int = 200, at_c: int = 500
) -> CurriculumTermCfg:
    return CurriculumTermCfg(
        func=mdp.reward_curriculum,
        params={
            "reward_name": name,
            "stages": [
                {"step": 0, "weight": a},
                {"step": at_b * STEPS_PER_ITERATION, "weight": b},
                {"step": at_c * STEPS_PER_ITERATION, "weight": c},
            ],
        },
    )


def make_pick_place_env_cfg(
    play: bool = False,
    profile: str = "bare_gripper",
    shape_variety: float = 1.0,
    vision: bool = False,
    wrist: bool = False,
    num_objects: int = 1,
    bounded_actions: bool = True,
) -> ManagerBasedRlEnvCfg:
    multi = num_objects > 1
    obj_names = (
        tuple(f"{OBJECT}_{i}" for i in range(num_objects)) if multi else (OBJECT,)
    )
    pad_names = (
        tuple(f"{PAD_SENSOR}_{i}" for i in range(num_objects))
        if multi
        else (PAD_SENSOR,)
    )
    palm_names = (
        tuple(f"{PALM_SENSOR}_{i}" for i in range(num_objects))
        if multi
        else (PALM_SENSOR,)
    )

    def blend(rng: tuple[float, float]) -> tuple[float, float]:
        mid = 0.5 * (rng[0] + rng[1])
        return (
            mid + (rng[0] - mid) * shape_variety,
            mid + (rng[1] - mid) * shape_variety,
        )

    proprio = {
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01)
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5)
        ),
        "ee_pose": ObservationTermCfg(
            func=pick_mdp.ee_pose_b,
            params={"asset_cfg": ee()},
            noise=Unoise(n_min=-0.005, n_max=0.005),
        ),
        "gripper": ObservationTermCfg(
            func=pick_mdp.gripper_opening, noise=Unoise(n_min=-0.001, n_max=0.001)
        ),
        "pad_contact": ObservationTermCfg(
            func=pick_mdp.pad_contact, params={"command_name": TASK}
        ),
        "grasped": ObservationTermCfg(
            func=pick_mdp.grasp_state, params={"command_name": TASK}
        ),
        "actions": ObservationTermCfg(
            func=pick_mdp.bounded_last_action if bounded_actions else mdp.last_action
        ),
    }
    object_state = {
        "object_pose": ObservationTermCfg(
            func=pick_mdp.object_pose_b,
            params={"command_name": TASK},
            noise=Unoise(n_min=-0.005, n_max=0.005),
        ),
        "object_vel": ObservationTermCfg(
            func=pick_mdp.object_lin_vel_b,
            params={"command_name": TASK},
            noise=Unoise(n_min=-0.02, n_max=0.02),
        ),
        "ee_to_object": ObservationTermCfg(
            func=pick_mdp.ee_to_object,
            params={"command_name": TASK, "asset_cfg": ee()},
            noise=Unoise(n_min=-0.005, n_max=0.005),
        ),
        "object_to_drop": ObservationTermCfg(
            func=pick_mdp.object_to_drop,
            params={"command_name": TASK},
            noise=Unoise(n_min=-0.005, n_max=0.005),
        ),
        "object_shape": ObservationTermCfg(
            func=pick_mdp.object_shape, params={"command_name": TASK}
        ),
    }
    privileged = {
        "object_physics": ObservationTermCfg(
            func=pick_mdp.object_physics, params={"command_name": TASK}
        ),
    }
    if multi:
        privileged["clutter"] = ObservationTermCfg(
            func=pick_mdp.clutter_state, params={"command_name": TASK}
        )
    observations = {
        "proprio": ObservationGroupCfg(dict(proprio), enable_corruption=not play),
        "object": ObservationGroupCfg(dict(object_state), enable_corruption=not play),
        "privileged": ObservationGroupCfg(dict(privileged), enable_corruption=False),
    }
    command_derate = piper.COMMAND_DERATE if COMMAND_DERATE is None else COMMAND_DERATE
    actions: dict[str, ActionTermCfg] = {
        "arm": RateLimitedJointPositionActionCfg(
            entity_name="robot",
            actuator_names=piper.ARM_JOINT_EXPR,
            scale=piper.BOUNDED_ARM_SCALE if bounded_actions else piper.PICK_ARM_SCALE,
            offset=piper.BOUNDED_ARM_OFFSET if bounded_actions else 0.0,
            clip=piper.SAFE_TARGET_CLIP,
            use_default_offset=not bounded_actions,
            bounded=bounded_actions,
            delta=bounded_actions and ACTION_DELTA,
            accel_limit=ACCEL_LIMIT,
            velocity_limit=piper.command_rate_limit(command_derate),
        ),
        "gripper": RateLimitedJointPositionActionCfg(
            entity_name="robot",
            actuator_names=piper.GRIPPER_JOINT_EXPR,
            scale=piper.GRIPPER_SCALE,
            offset=piper.GRIPPER_OFFSET,
            clip=piper.GRIPPER_CLIP,
            use_default_offset=False,
            bounded=bounded_actions,
            velocity_limit={"gripper_joint1": piper.GRIPPER_RATE_LIMIT_M_S},
        ),
    }
    commands: dict[str, CommandTermCfg] = {
        TASK: pick_mdp.PickCommandCfg(
            resampling_time_range=(1.0e6, 1.0e6),
            debug_vis=True,
            reshape_on_place=shape_variety > 0.0,
            object_name=OBJECT,
            object_names=obj_names if multi else (),
            pad_sensor_names=pad_names if multi else (),
            pad_sensor_name=PAD_SENSOR,
            spawn_radius=SPAWN_RADIUS,
            spawn_angle=SPAWN_ANGLE,
            bin_center=objects.BIN_CENTER,
            bin_inner=objects.BIN_INNER,
            bin_rim_z=objects.BIN_WALL_HEIGHT,
        )
    }
    events = {
        "reset_base": EventTermCfg(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {}
                if play
                else {
                    "z": (-0.004, 0.004),
                    "roll": (-math.radians(0.25), math.radians(0.25)),
                    "pitch": (-math.radians(0.25), math.radians(0.25)),
                },
                "velocity_range": {},
            },
        ),
        "reset_bin": EventTermCfg(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg(BIN),
            },
        ),
        "reset_arm": EventTermCfg(
            func=pick_mdp.reset_arm_valid_posture,
            mode="reset",
            params={
                "position_range": (-0.7, 0.7),
                "full_range": os.environ.get("RESET_FULL_RANGE", "0")
                not in ("0", "false", "False"),
                "asset_cfg": arm(),
                "ee_cfg": ee(),
                "link_cfg": ghost_links(),
            },
        ),
        **{
            ("object_shape" if not multi else f"object_shape_{i}"): EventTermCfg(
                func=shapes.randomize_object_shape,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg(name),
                    "mass_range": objects.OBJECT_MASS_RANGE,
                    "friction_range": objects.OBJECT_FRICTION_RANGE,
                    "variety": shape_variety,
                },
            )
            for i, name in enumerate(obj_names)
        },
        "kick": EventTermCfg(
            func=pick_mdp.kick_rolling_objects,
            mode="interval",
            interval_range_s=(1.5, 4.0),
            params={"command_name": TASK},
        ),
        "roll_drag": EventTermCfg(
            func=pick_mdp.roll_drag,
            mode="step",
            params={"command_name": TASK},
        ),
        "pad_friction": EventTermCfg(
            func=dr.geom_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=piper.FINGER_PADS),
                "operation": "abs",
                "distribution": "uniform",
                "axes": [0],
                "ranges": blend((0.55, 1.15)),
            },
        ),
    }
    rewards = {
        "reach": RewardTermCfg(
            func=pick_mdp.reach_object,
            weight=1.0,
            params={
                "command_name": TASK,
                "std": 0.12,
                "asset_cfg": ee(),
            },
        ),
        "pads_touching": RewardTermCfg(
            func=pick_mdp.pads_touching, weight=0.5, params={"command_name": TASK}
        ),
        "holding": RewardTermCfg(
            func=pick_mdp.holding, weight=0.8, params={"command_name": TASK}
        ),
        "lift": RewardTermCfg(
            func=pick_mdp.lift_height,
            weight=0.8,
            params={"command_name": TASK, "target": 0.12},
        ),
        "transport": RewardTermCfg(
            func=pick_mdp.transport,
            weight=1.5,
            params={"command_name": TASK, "std": 0.30},
        ),
        "object_in_bin": RewardTermCfg(
            func=pick_mdp.object_in_bin, weight=3.0, params={"command_name": TASK}
        ),
        "transport_progress": RewardTermCfg(
            func=pick_mdp.transport_progress,
            weight=120.0,
            params={"command_name": TASK, "clip": 0.05},
        ),
        "grasp": RewardTermCfg(
            func=pick_mdp.grasp_bonus, weight=40.0, params={"command_name": TASK}
        ),
        "place": RewardTermCfg(
            func=pick_mdp.place_bonus, weight=250.0, params={"command_name": TASK}
        ),
        "thrown": RewardTermCfg(
            func=pick_mdp.object_thrown, weight=-20.0, params={"command_name": TASK}
        ),
        "object_astray": RewardTermCfg(
            func=pick_mdp.object_outside_spawn,
            weight=-10.0,
            params={
                "command_name": TASK,
                "radius_range": OBJECT_ALLOWED_RADIUS,
                "angle_range": OBJECT_ALLOWED_ANGLE,
            },
        ),
        "ee_out_of_reach": RewardTermCfg(
            func=pick_mdp.ee_outside_envelope,
            weight=-20.0,
            params={
                "radius_range": EE_ENVELOPE_RADIUS,
                "angle_range": EE_ENVELOPE_ANGLE,
                "asset_cfg": ee(),
            },
        ),
        "ee_too_high": RewardTermCfg(
            func=pick_mdp.ee_above_height,
            weight=-30.0,
            params={"max_height": EE_CEILING, "asset_cfg": ee()},
        ),
        "arm_below_table": RewardTermCfg(
            func=pick_mdp.link_below_height,
            weight=-20.0,
            params={"min_height": 0.02, "asset_cfg": ghost_links()},
        ),
        "joint_pos_limits": RewardTermCfg(
            func=mdp.joint_pos_limits, weight=-20.0, params={"asset_cfg": arm()}
        ),
        "over_trip": RewardTermCfg(
            func=pick_mdp.joint_speed_over_trip,
            weight=-20.0,
            params={
                "limits": piper.JOINT_TRIP_RAD_S,
                "asset_cfg": arm(),
                "headroom": 0.85,
            },
        ),
        "palm_push": RewardTermCfg(
            func=pick_mdp.palm_pushing,
            weight=-4.0,
            params={"sensor_names": palm_names},
        ),
        "premature_touch": RewardTermCfg(
            func=pick_mdp.premature_touch,
            weight=-6.0,
            params={
                "command_name": TASK,
                "palm_sensors": palm_names,
                "clearance_m": 0.015,
            },
        ),
        "jaws_ready": RewardTermCfg(
            func=pick_mdp.jaws_ready,
            weight=0.4,
            params={"command_name": TASK, "near_m": 0.10, "clearance_m": 0.015},
        ),
        "sight_arm": RewardTermCfg(
            func=pick_mdp.sight_cylinder,
            weight=-2.0,
            params={"command_name": TASK, "asset_cfg": sight_arm(), "radius": 0.07},
        ),
        "sight_hand": RewardTermCfg(
            func=pick_mdp.sight_cylinder,
            weight=-4.0,
            params={"command_name": TASK, "asset_cfg": sight_hand(), "radius": 0.07},
        ),
        "wrist_side_on": RewardTermCfg(
            func=pick_mdp.wrist_side_on,
            weight=0.8,
            params={"command_name": TASK, "asset_cfg": fingers(), "near_m": 0.20},
        ),
        "table_touch": RewardTermCfg(
            func=pick_mdp.table_touch,
            weight=-2.0,
            params={"impact_sensor": TABLE_IMPACT_SENSOR, "force_threshold_n": 1.0},
        ),
        "action_rate": RewardTermCfg(
            func=pick_mdp.action_rate_l2_bounded
            if bounded_actions
            else mdp.action_rate_l2,
            weight=-0.15,
        ),
        "action_acc": RewardTermCfg(
            func=pick_mdp.action_acc_l2_bounded
            if bounded_actions
            else mdp.action_acc_l2,
            weight=-0.08,
        ),
        "joint_vel": RewardTermCfg(
            func=mdp.joint_vel_l2, weight=-1.0e-3, params={"asset_cfg": arm()}
        ),
        "joint_acc": RewardTermCfg(
            func=mdp.joint_acc_l2, weight=-2.0e-7, params={"asset_cfg": arm()}
        ),
        "joint_torques": RewardTermCfg(
            func=mdp.joint_torques_l2,
            weight=-1.0e-5,
            params={"asset_cfg": arm_actuators()},
        ),
        "mech_power": RewardTermCfg(
            func=mdp.electrical_power_cost, weight=-3.0e-3, params={"asset_cfg": arm()}
        ),
        "jaw_aligned": RewardTermCfg(
            func=pick_mdp.jaw_aligned,
            weight=JAW_ALIGN_W,
            params={
                "command_name": TASK,
                "asset_cfg": fingers(),
                "near_m": 0.15,
                "elongation": 1.3,
            },
        ),
        "top_down_grasp": RewardTermCfg(
            func=pick_mdp.top_down_grasp,
            weight=TOP_DOWN_W,
            params={
                "command_name": TASK,
                "asset_cfg": SceneEntityCfg("robot", site_names=("grasp_site",)),
                "near_m": 0.20,
            },
        ),
        "command_acc": RewardTermCfg(
            func=pick_mdp.command_acc,
            weight=-COMMAND_ACC_W,
            params={"action_name": "arm"},
        ),
        "command_reversal": RewardTermCfg(
            func=pick_mdp.command_reversal,
            weight=-COMMAND_REVERSAL_W,
            params={"action_name": "arm", "dead_rad": 1e-4},
        ),
        "terminated": RewardTermCfg(func=mdp.is_terminated, weight=-300.0),
    }
    if PUSH_PENALTY_W > 0:
        rewards["object_disturbed"] = RewardTermCfg(
            func=pick_mdp.object_disturbed,
            weight=-PUSH_PENALTY_W,
            params={"command_name": TASK, "v_floor_m_s": 0.02},
        )
    if APPROACH_SPEED_W > 0:
        rewards["approach_speed"] = RewardTermCfg(
            func=pick_mdp.approach_speed,
            weight=-APPROACH_SPEED_W,
            params={
                "command_name": TASK,
                "asset_cfg": ee(),
                "near_m": 0.15,
                "stop_m": 0.03,
                "v_near_m_s": 0.10,
                "v_far_m_s": 0.60,
            },
        )
    terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "object_lost": TerminationTermCfg(
            func=pick_mdp.object_lost,
            params={
                "command_name": TASK,
                "radius_range": OBJECT_LOST_RADIUS,
                "angle_range": OBJECT_LOST_ANGLE,
                "z_max": 0.45,
            },
        ),
        "over_speed": TerminationTermCfg(
            func=pick_mdp.joint_velocity_trip,
            params={"limits": piper.JOINT_TRIP_RAD_S, "asset_cfg": arm()},
        ),
        "nan": TerminationTermCfg(func=mdp.nan_detection),
    }
    if OBJECT_ASTRAY_TERMINATE:
        terminations["object_astray"] = TerminationTermCfg(
            func=pick_mdp.ObjectAstray,
            params={
                "command_name": TASK,
                "radius_range": SPAWN_RADIUS,
                "angle_range": SPAWN_ANGLE,
                "margin_m": OBJECT_ASTRAY_MARGIN_M,
                "dwell_s": OBJECT_ASTRAY_DWELL_S,
            },
        )
    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(
                terrain_type="plane",
                geoms=(GeomCfg(geom_names_expr=("terrain",), conaffinity=3),),
            ),
            num_envs=1,
            env_spacing=1.6,
            entities={
                "robot": piper.get_pick_robot_cfg(profile),
                **{n: EntityCfg(spec_fn=objects.get_object_spec) for n in obj_names},
                BIN: EntityCfg(
                    spec_fn=objects.get_bin_spec,
                    init_state=EntityCfg.InitialStateCfg(
                        pos=(objects.BIN_CENTER[0], objects.BIN_CENTER[1], 0.0)
                    ),
                ),
            },
            sensors=(
                ContactSensorCfg(
                    name=TABLE_GUARD_SENSOR,
                    primary=ContactMatch(
                        mode="geom", pattern="[lr]f_table_guard", entity="robot"
                    ),
                    secondary=ContactMatch(mode="geom", pattern="terrain"),
                    fields=("found", "dist"),
                    reduce="mindist",
                ),
                ContactSensorCfg(
                    name=TABLE_IMPACT_SENSOR,
                    primary=ContactMatch(
                        mode="geom",
                        pattern=(".*_collision", "[lr]f_pad"),
                        entity="robot",
                        exclude=("base_link_collision",),
                    ),
                    secondary=ContactMatch(mode="geom", pattern="terrain"),
                    fields=("force",),
                    reduce="maxforce",
                    history_length=CONTROL_DECIMATION,
                ),
                *(
                    ContactSensorCfg(
                        name=pad,
                        primary=ContactMatch(
                            mode="geom", pattern=piper.FINGER_PADS, entity="robot"
                        ),
                        secondary=ContactMatch(
                            mode="body", pattern="object", entity=obj
                        ),
                        fields=("found", "force"),
                        reduce="netforce",
                    )
                    for pad, obj in zip(pad_names, obj_names, strict=True)
                ),
                *(
                    ContactSensorCfg(
                        name=palm,
                        primary=ContactMatch(
                            mode="geom", pattern=piper.PALM_GEOMS, entity="robot"
                        ),
                        secondary=ContactMatch(
                            mode="body", pattern="object", entity=obj
                        ),
                        fields=("found",),
                    )
                    for palm, obj in zip(palm_names, obj_names, strict=True)
                ),
            ),
        ),
        observations=observations,
        actions=actions,
        commands=commands,
        events=events,
        rewards=rewards,
        terminations=terminations,
        curriculum={
            "action_rate_weight": _ramp("action_rate", -0.02, -0.06, -0.15),
            "action_acc_weight": _ramp("action_acc", -0.01, -0.03, -0.08),
            "reach_decay": _ramp("reach", 1.0, 0.5, 0.25, 600, 1400),
            "pads_decay": _ramp("pads_touching", 0.5, 0.25, 0.10, 600, 1400),
            "holding_decay": _ramp("holding", 0.8, 0.4, 0.20, 600, 1400),
            "lift_decay": _ramp("lift", 0.8, 0.4, 0.20, 600, 1400),
            "transport_decay": _ramp("transport", 1.5, 1.0, 0.60, 600, 1400),
            "in_bin_decay": _ramp("object_in_bin", 3.0, 2.0, 1.0, 600, 1400),
            "sight_arm_weight": _ramp("sight_arm", -0.3, -1.0, -2.0, 200, 600),
            "sight_hand_weight": _ramp("sight_hand", -0.6, -2.0, -4.0, 200, 600),
            "table_touch_weight": _ramp("table_touch", -0.3, -1.0, -2.0, 200, 600),
            "jaws_ready_decay": _ramp("jaws_ready", 0.4, 0.2, 0.10, 600, 1400),
            "wrist_decay": _ramp("wrist_side_on", 0.8, 0.5, 0.30, 600, 1400),
        },
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name=piper.VIEWER_BODY,
            distance=1.3,
            elevation=-30.0,
            azimuth=150.0,
        ),
        sim=SimulationCfg(
            nconmax=128 * (2 if num_objects > 1 else 1),
            njmax=800 * (2 if num_objects > 1 else 1),
            mujoco=MujocoCfg(
                timestep=0.002,
                iterations=10,
                ls_iterations=20,
                impratio=10,
                cone="elliptic",
            ),
        ),
        decimation=CONTROL_DECIMATION,
        episode_length_s=12.0,
    )
    if vision:
        cfg.scene.sensors = (cfg.scene.sensors or ()) + (camera.camera_cfg(),)
        cfg.observations["camera"] = ObservationGroupCfg(
            terms={
                "scene": ObservationTermCfg(
                    func=pick_mdp.CameraScene,
                    params={
                        "sensor_name": camera.CAMERA_NAME,
                        "command_name": TASK,
                        "cutoff_distance": camera.CUTOFF_M,
                        "noise_cfg": dataclasses.replace(
                            camera.DEPTH_NOISE, strength=0.0 if play else 1.0
                        ),
                        "mask_jitter_px": 0 if play else camera.MASK_JITTER_PX,
                    },
                )
            },
            enable_corruption=False,
            concatenate_terms=True,
        )
        cfg.events["camera_pose"] = EventTermCfg(
            func=camera.randomize_camera_pose,
            mode="startup" if play else "reset",
            params={
                "pos_jitter": 0.0 if play else camera.POS_JITTER_M,
                "rot_jitter": 0.0 if play else camera.ROT_JITTER_RAD,
            },
        )
        cfg.observations["full_proprio"] = ObservationGroupCfg(
            copy.deepcopy(proprio), enable_corruption=False
        )
        cfg.observations["object"].enable_corruption = False
        del cfg.observations["proprio"].terms["grasped"]
        cfg.observations["proprio"].terms["squeeze"] = ObservationTermCfg(
            func=pick_mdp.gripper_squeeze,
            noise=None if play else Unoise(n_min=-0.0005, n_max=0.0005),
        )
    if wrist:
        assert vision, "the wrist camera supplements the scene camera, not replaces it"
        cfg.scene.sensors = (cfg.scene.sensors or ()) + (camera.wrist_camera_cfg(),)
        cfg.observations["wrist"] = ObservationGroupCfg(
            terms={
                "scene": ObservationTermCfg(
                    func=pick_mdp.CameraScene,
                    params={
                        "sensor_name": camera.WRIST_CAMERA_NAME,
                        "command_name": TASK,
                        "cutoff_distance": camera.WRIST_CUTOFF_M,
                        "noise_cfg": dataclasses.replace(
                            camera.WRIST_DEPTH_NOISE, strength=0.0 if play else 1.0
                        ),
                        "mask_jitter_px": 0 if play else camera.MASK_JITTER_PX,
                    },
                )
            },
            enable_corruption=False,
            concatenate_terms=True,
        )
        cfg.events["wrist_camera_pose"] = EventTermCfg(
            func=camera.randomize_camera_pose,
            mode="startup" if play else "reset",
            params={
                "pos_jitter": 0.0 if play else camera.WRIST_POS_JITTER_M,
                "rot_jitter": 0.0 if play else camera.WRIST_ROT_JITTER_RAD,
                "sensor_name": camera.WRIST_CAMERA_NAME,
                "nominal_pos": camera.WRIST_CAMERA_POS,
                "nominal_quat": camera.WRIST_CAMERA_QUAT,
            },
        )
    if play:
        cfg.episode_length_s = 40.0
        cfg.curriculum = {}
        cfg.observations["proprio"].enable_corruption = False
        cfg.observations["object"].enable_corruption = False
    return cfg
