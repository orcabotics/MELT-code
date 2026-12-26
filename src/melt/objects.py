from __future__ import annotations

import os

import mujoco

from melt import layout

OBJECT_WIDTH_RANGE = (0.025, 0.045)
OBJECT_ASPECT_RANGE = (0.55, 2.2)
OBJECT_ANISOTROPY_RANGE = (0.7, 1.4)
OBJECT_MAX_HALF_WIDTH = 0.025
OBJECT_MAX_HALF_HEIGHT = 0.045
OBJECT_HEIGHT_FLOOR = 0.024
OBJECT_MASS_RANGE = (0.05, 0.40)
OBJECT_FRICTION_RANGE = (0.4, 1.0)
OBJECT_PRIORITY = 2
OBJECT_SOLREF = (0.008, 1.0)
OBJECT_SOLIMP = (0.95, 0.99, 0.001)
CORE_GEOM = "object_core"
BARREL_GEOM = "object_barrel"
STUB_GEOM = "object_stub"
BALL_GEOM = "object_ball"
WALL_SEGMENTS = 12
WALL_GEOMS = tuple(f"object_wall_{i:02d}" for i in range(WALL_SEGMENTS))
OBJECT_GEOMS = (CORE_GEOM, BARREL_GEOM, STUB_GEOM, BALL_GEOM) + WALL_GEOMS
WALL_PART0 = 4
COLLAPSED_HALF = 0.001
ALL_SHAPE_CLASSES = (
    "box",
    "cylinder",
    "stepped",
    "l_shape",
    "capped",
    "bar",
    "knob",
    "ball",
    "roller",
    "ring",
    "cup",
    "stick",
)
BAR_CLASS, KNOB_CLASS, BALL_CLASS, ROLLER_CLASS, RING_CLASS, CUP_CLASS, STICK_CLASS = (
    5,
    6,
    7,
    8,
    9,
    10,
    11,
)
ROLLING_CLASSES = (BALL_CLASS, ROLLER_CLASS, STICK_CLASS)
LYING_CYLINDER_CLASSES = (ROLLER_CLASS, STICK_CLASS)
HOLLOW_CLASSES = (RING_CLASS, CUP_CLASS)
SHAPE_SETS: dict[str, tuple[float, ...]] = {
    "v1": (0.34, 0.22, 0.16, 0.16, 0.12),
    "v2": (0.24, 0.16, 0.12, 0.12, 0.08, 0.16, 0.12),
    "roll": (0.26, 0.17, 0.12, 0.12, 0.09, 0.00, 0.00, 0.12, 0.12),
    "hollow": (0.22, 0.14, 0.10, 0.10, 0.06, 0.00, 0.08, 0.00, 0.00, 0.15, 0.15),
    "all": (0.20, 0.12, 0.08, 0.08, 0.05, 0.05, 0.08, 0.08, 0.08, 0.09, 0.09),
    "all2": (0.17, 0.10, 0.07, 0.07, 0.04, 0.10, 0.07, 0.07, 0.15, 0.08, 0.08),
    "rollonly": (0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.50, 0.50),
    "all3": (0.17, 0.10, 0.07, 0.07, 0.04, 0.05, 0.07, 0.07, 0.07, 0.07, 0.07, 0.15),
    "all3s": (0.14, 0.08, 0.06, 0.06, 0.03, 0.04, 0.06, 0.06, 0.06, 0.05, 0.06, 0.30),
    "stickonly": (
        0.00,
        0.00,
        0.00,
        0.00,
        0.00,
        0.00,
        0.00,
        0.00,
        0.00,
        0.00,
        0.00,
        1.00,
    ),
}
SHAPE_SET = os.environ.get("PIPER_SHAPE_SET", "v1")
if SHAPE_SET not in SHAPE_SETS:
    raise ValueError(
        f"PIPER_SHAPE_SET must be one of {sorted(SHAPE_SETS)}, not {SHAPE_SET!r}"
    )
SHAPE_WEIGHTS = SHAPE_SETS[SHAPE_SET]
SHAPE_CLASSES = ALL_SHAPE_CLASSES[: len(SHAPE_WEIGHTS)]
HAS_HOLLOW = len(SHAPE_WEIGHTS) > RING_CLASS
BAR_LONG_HALF_RANGE = (0.0525, 0.060)
BAR_SHORT_HALF_RANGE = (0.012, 0.0175)
KNOB_STEM_RADIUS_RANGE = (0.004, 0.008)
KNOB_STEM_HALF_HEIGHT_RANGE = (0.020, 0.024)
KNOB_BASE_HALF_RANGE = (0.018, 0.025)
KNOB_BASE_HALF_HEIGHT = 0.005
BALL_RADIUS_RANGE = (0.015, 0.025)
ROLLER_RADIUS_RANGE = (0.0125, 0.022)
ROLLER_HALF_LENGTH_RANGE = (0.020, 0.045)
RING_OUTER_RADIUS_RANGE = (0.030, 0.055)
RING_WALL_RANGE = (0.005, 0.020)
RING_HALF_HEIGHT_RANGE = (0.0125, 0.025)
CUP_OUTER_RADIUS_RANGE = (0.030, 0.045)
CUP_WALL_RANGE = (0.0025, 0.004)
CUP_HALF_HEIGHT_RANGE = (0.030, 0.045)
CUP_BOTTOM_HALF = 0.0015
STICK_RADIUS_RANGE = (0.004, 0.008)
STICK_HALF_LENGTH_RANGE = (0.0525, 0.060)
ROLL_DRAG_TAU_S = float(os.environ.get("ROLL_DRAG_TAU_S", "2.5"))
ROLL_SPEED_MAX = float(os.environ.get("ROLL_SPEED_MAX", "0"))
ROLL_RAMP_STEPS = int(float(os.environ.get("ROLL_RAMP_STEPS", "0")))
DEFAULT_HALF_SIZE = (0.020, 0.020, 0.025)
DEFAULT_MASS = 0.15
DEFAULT_FRICTION = 0.6


def get_object_spec(
    half_size: tuple[float, float, float] = DEFAULT_HALF_SIZE,
    mass: float = DEFAULT_MASS,
    slide_friction: float = DEFAULT_FRICTION,
    rgba: tuple[float, float, float, float] = (0.85, 0.30, 0.22, 1.0),
) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="object")
    body.add_freejoint(name="object_joint")
    parts = (
        (CORE_GEOM, mujoco.mjtGeom.mjGEOM_BOX, half_size),
        (
            BARREL_GEOM,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            (half_size[0], half_size[2], 0.0),
        ),
        (STUB_GEOM, mujoco.mjtGeom.mjGEOM_BOX, (COLLAPSED_HALF,) * 3),
        (BALL_GEOM, mujoco.mjtGeom.mjGEOM_SPHERE, (COLLAPSED_HALF, 0.0, 0.0)),
    ) + tuple(
        (name, mujoco.mjtGeom.mjGEOM_BOX, (COLLAPSED_HALF,) * 3) for name in WALL_GEOMS
    )
    for name, geom_type, size in parts:
        geom = body.add_geom(
            name=name,
            type=geom_type,
            size=size,
            rgba=rgba,
            group=0,
        )
        geom.condim = 3
        geom.friction[0] = slide_friction
        geom.priority = OBJECT_PRIORITY
        geom.solref[:2] = OBJECT_SOLREF
        geom.solimp[:3] = OBJECT_SOLIMP
    body.mass = mass
    return spec


BIN_CENTER = layout.rotate_xy((0.30, -0.22))
BIN_INNER = layout.rotate_half_extents((0.080, 0.070))
BIN_WALL_HEIGHT = 0.060
BIN_WALL_THICKNESS = 0.008


def get_bin_spec(
    inner: tuple[float, float] = BIN_INNER,
    height: float = BIN_WALL_HEIGHT,
    thickness: float = BIN_WALL_THICKNESS,
    rgba: tuple[float, float, float, float] = (0.35, 0.45, 0.62, 1.0),
) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="bin")
    body.mocap = True
    ix, iy = inner
    half_h = height / 2.0
    walls = (
        (
            "bin_x_pos",
            (ix + thickness, 0.0, half_h),
            (thickness, iy + 2 * thickness, half_h),
        ),
        (
            "bin_x_neg",
            (-ix - thickness, 0.0, half_h),
            (thickness, iy + 2 * thickness, half_h),
        ),
        ("bin_y_pos", (0.0, iy + thickness, half_h), (ix, thickness, half_h)),
        ("bin_y_neg", (0.0, -iy - thickness, half_h), (ix, thickness, half_h)),
    )
    for name, pos, size in walls:
        geom = body.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            rgba=rgba,
            group=0,
        )
        geom.condim = 3
        geom.friction[0] = 0.6
        geom.solref[:2] = OBJECT_SOLREF
        geom.solimp[:3] = OBJECT_SOLIMP
    return spec
