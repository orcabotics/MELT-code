from __future__ import annotations

import math

import mujoco
import torch
from mjlab.envs.mdp.dr.geom import _recompute_geom_bounds
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from melt import objects


def _quat_from_matrix(R: torch.Tensor) -> torch.Tensor:
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    trace = m00 + m11 + m22
    q = torch.zeros(R.shape[0], 4, device=R.device, dtype=R.dtype)
    big = trace > 0
    s = torch.sqrt(torch.clamp(trace + 1.0, min=1e-12)) * 2.0
    q[big, 0] = 0.25 * s[big]
    q[big, 1] = (R[big, 2, 1] - R[big, 1, 2]) / s[big]
    q[big, 2] = (R[big, 0, 2] - R[big, 2, 0]) / s[big]
    q[big, 3] = (R[big, 1, 0] - R[big, 0, 1]) / s[big]
    rest = ~big
    for axis in range(3):
        j, k = (axis + 1) % 3, (axis + 2) % 3
        diag = R[:, axis, axis]
        other = torch.maximum(R[:, j, j], R[:, k, k])
        sel = rest & (diag >= other)
        if not bool(sel.any()):
            continue
        s = (
            torch.sqrt(
                torch.clamp(
                    1.0 + R[sel, axis, axis] - R[sel, j, j] - R[sel, k, k], min=1e-12
                )
            )
            * 2.0
        )
        q[sel, 0] = (R[sel, k, j] - R[sel, j, k]) / s
        q[sel, 1 + axis] = 0.25 * s
        q[sel, 1 + j] = (R[sel, j, axis] + R[sel, axis, j]) / s
        q[sel, 1 + k] = (R[sel, k, axis] + R[sel, axis, k]) / s
        rest = rest & ~sel
    return q / q.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def _compose(
    n: int,
    device: torch.device,
    generator: torch.Generator | None,
    variety: float,
    weights: tuple[float, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    def u(lo, hi, shape=(n,)):
        r = torch.rand(shape, device=device, generator=generator)
        return lo + (hi - lo) * r

    lo_w, hi_w = objects.OBJECT_WIDTH_RANGE
    mid_w = 0.5 * (lo_w + hi_w)
    width = u(mid_w + (lo_w - mid_w) * variety, mid_w + (hi_w - mid_w) * variety)
    lo_a, hi_a = objects.OBJECT_ASPECT_RANGE
    aspect = u(1.0 + (lo_a - 1.0) * variety, 1.0 + (hi_a - 1.0) * variety)
    lo_n, hi_n = objects.OBJECT_ANISOTROPY_RANGE
    anis = u(1.0 + (lo_n - 1.0) * variety, 1.0 + (hi_n - 1.0) * variety)
    mean_half = width / 2.0
    root = torch.sqrt(anis)
    hx = mean_half * root
    hy = mean_half / root
    hz = torch.clamp(
        aspect * mean_half,
        min=objects.OBJECT_HEIGHT_FLOOR / 2.0,
        max=objects.OBJECT_MAX_HALF_HEIGHT,
    )
    shrink = (objects.OBJECT_MAX_HALF_WIDTH / torch.maximum(hx, hy)).clamp(max=1.0)
    hx = hx * shrink
    hy = hy * shrink
    mean_half = 0.5 * (hx + hy)
    w = torch.tensor(
        weights if weights is not None else objects.SHAPE_WEIGHTS,
        device=device,
        dtype=torch.float32,
    )
    lengths = {len(weights) for weights in objects.SHAPE_SETS.values()}
    if w.numel() not in lengths:
        raise ValueError(
            f"shape_weights has {w.numel()} entries, expected one of {sorted(lengths)} "
            f"({', '.join(objects.ALL_SHAPE_CLASSES)})"
        )
    if not bool((w > 0).any()):
        raise ValueError("shape_weights puts no mass on any class")
    cls = torch.multinomial(w.expand(n, -1), 1, generator=generator).squeeze(-1)
    if variety < 1.0:
        keep = torch.rand(n, device=device, generator=generator) < variety
        cls = torch.where(keep, cls, torch.zeros_like(cls))
    size = torch.zeros(n, len(objects.OBJECT_GEOMS), 3, device=device)
    pos = torch.zeros(n, len(objects.OBJECT_GEOMS), 3, device=device)
    collapsed = objects.COLLAPSED_HALF
    size[:] = collapsed
    is_box = cls == 0
    is_cyl = cls == 1
    is_step = cls == 2
    is_ell = cls == 3
    is_cap = cls == 4
    is_bar = cls == objects.BAR_CLASS
    is_knob = cls == objects.KNOB_CLASS
    is_ball = cls == objects.BALL_CLASS
    is_roller = cls == objects.ROLLER_CLASS
    is_ring = cls == objects.RING_CLASS
    is_cup = cls == objects.CUP_CLASS
    is_hollow = is_ring | is_cup
    is_stick = cls == objects.STICK_CLASS
    is_lying = is_roller | is_stick
    v2 = w.numel() > objects.BAR_CLASS
    rolling = w.numel() > objects.BALL_CLASS
    hollow = w.numel() > objects.RING_CLASS
    sticks = w.numel() > objects.STICK_CLASS
    if v2:
        bar_long = u(*objects.BAR_LONG_HALF_RANGE)
        bar_short = u(*objects.BAR_SHORT_HALF_RANGE)
        bar_hz = u(objects.OBJECT_HEIGHT_FLOOR / 2.0, bar_short)
        stem_r = u(*objects.KNOB_STEM_RADIUS_RANGE)
        stem_h = u(*objects.KNOB_STEM_HALF_HEIGHT_RANGE)
        base_h = u(*objects.KNOB_BASE_HALF_RANGE)
        knob_half_z = objects.KNOB_BASE_HALF_HEIGHT + stem_h
        hx = torch.where(is_bar, bar_long, torch.where(is_knob, base_h, hx))
        hy = torch.where(is_bar, bar_short, torch.where(is_knob, base_h, hy))
        hz = torch.where(is_bar, bar_hz, torch.where(is_knob, knob_half_z, hz))
    if rolling:
        ball_r = u(*objects.BALL_RADIUS_RANGE)
        roll_r = u(*objects.ROLLER_RADIUS_RANGE)
        roll_h = u(*objects.ROLLER_HALF_LENGTH_RANGE)
        hx = torch.where(is_ball, ball_r, torch.where(is_roller, roll_r, hx))
        hy = torch.where(is_ball, ball_r, torch.where(is_roller, roll_h, hy))
        hz = torch.where(is_ball, ball_r, torch.where(is_roller, roll_r, hz))
    if hollow:
        outer = torch.where(
            is_cup,
            u(*objects.CUP_OUTER_RADIUS_RANGE),
            u(*objects.RING_OUTER_RADIUS_RANGE),
        )
        wall = torch.where(
            is_cup, u(*objects.CUP_WALL_RANGE), u(*objects.RING_WALL_RANGE)
        )
        hh = torch.where(
            is_cup,
            u(*objects.CUP_HALF_HEIGHT_RANGE),
            u(*objects.RING_HALF_HEIGHT_RANGE),
        )
        hx = torch.where(is_hollow, outer, hx)
        hy = torch.where(is_hollow, outer, hy)
        hz = torch.where(is_hollow, hh, hz)
    if sticks:
        stick_r = u(*objects.STICK_RADIUS_RANGE)
        stick_h = u(*objects.STICK_HALF_LENGTH_RANGE)
        hx = torch.where(is_stick, stick_r, hx)
        hy = torch.where(is_stick, stick_h, hy)
        hz = torch.where(is_stick, stick_r, hz)
    core = torch.stack((hx, hy, hz), dim=-1)
    size[is_box, 0] = core[is_box]
    size[is_cyl, 0] = collapsed
    size[is_cyl, 1, 0] = mean_half[is_cyl]
    size[is_cyl, 1, 1] = hz[is_cyl]
    size[is_cyl, 1, 2] = 0.0
    size[is_step, 0] = torch.stack((hx, hy, hz * 0.6), dim=-1)[is_step]
    pos[is_step, 0, 2] = -hz[is_step] * 0.4
    size[is_step, 2] = torch.stack((hx * 0.55, hy * 0.55, hz * 0.4), dim=-1)[is_step]
    pos[is_step, 2, 2] = hz[is_step] * 0.6
    size[is_ell, 0] = torch.stack((hx * 0.5, hy, hz), dim=-1)[is_ell]
    pos[is_ell, 0, 0] = -hx[is_ell] * 0.5
    size[is_ell, 2] = torch.stack((hx * 0.5, hy, hz * 0.45), dim=-1)[is_ell]
    pos[is_ell, 2, 0] = hx[is_ell] * 0.5
    pos[is_ell, 2, 2] = -hz[is_ell] * 0.55
    size[is_cap, 0] = torch.stack((hx, hy, hz * 0.55), dim=-1)[is_cap]
    pos[is_cap, 0, 2] = -hz[is_cap] * 0.45
    size[is_cap, 1, 0] = (torch.minimum(hx, hy) * 0.75)[is_cap]
    size[is_cap, 1, 1] = (hz * 0.45)[is_cap]
    size[is_cap, 1, 2] = 0.0
    pos[is_cap, 1, 2] = hz[is_cap] * 0.55
    if v2:
        size[:, 0] = torch.where(is_bar.unsqueeze(-1), core, size[:, 0])
        kb = is_knob.unsqueeze(-1)
        base = torch.stack(
            (base_h, base_h, torch.full_like(base_h, objects.KNOB_BASE_HALF_HEIGHT)),
            dim=-1,
        )
        size[:, 0] = torch.where(kb, base, size[:, 0])
        pos[:, 0, 2] = torch.where(
            is_knob, -knob_half_z + objects.KNOB_BASE_HALF_HEIGHT, pos[:, 0, 2]
        )
        stem = torch.stack((stem_r, stem_h, torch.zeros_like(stem_r)), dim=-1)
        size[:, 1] = torch.where(kb, stem, size[:, 1])
        pos[:, 1, 2] = torch.where(is_knob, knob_half_z - stem_h, pos[:, 1, 2])
    if hollow:
        hb = is_hollow.unsqueeze(-1)
        mid = outer - 0.5 * wall
        chord = mid * math.tan(math.pi / objects.WALL_SEGMENTS)
        seg = torch.stack((0.5 * wall, chord, hh), dim=-1)
        for i in range(objects.WALL_SEGMENTS):
            th = 2.0 * math.pi * i / objects.WALL_SEGMENTS
            k = objects.WALL_PART0 + i
            size[:, k] = torch.where(hb, seg, size[:, k])
            pos[:, k, 0] = torch.where(is_hollow, mid * math.cos(th), pos[:, k, 0])
            pos[:, k, 1] = torch.where(is_hollow, mid * math.sin(th), pos[:, k, 1])
        size[:, 0] = torch.where(hb, torch.full_like(size[:, 0], collapsed), size[:, 0])
        cb = is_cup.unsqueeze(-1)
        disc = torch.stack(
            (
                outer - wall + 0.001,
                torch.full_like(outer, objects.CUP_BOTTOM_HALF),
                torch.zeros_like(outer),
            ),
            dim=-1,
        )
        size[:, 1] = torch.where(cb, disc, size[:, 1])
        pos[:, 1, 2] = torch.where(is_cup, -hh + objects.CUP_BOTTOM_HALF, pos[:, 1, 2])
    if rolling:
        zero = torch.zeros_like(ball_r)
        size[:, 3] = torch.where(
            is_ball.unsqueeze(-1), torch.stack((ball_r, zero, zero), dim=-1), size[:, 3]
        )
        size[:, 0] = torch.where(
            (is_ball | is_roller).unsqueeze(-1),
            torch.full_like(size[:, 0], collapsed),
            size[:, 0],
        )
        size[:, 1] = torch.where(
            is_roller.unsqueeze(-1),
            torch.stack((roll_r, roll_h, zero), dim=-1),
            size[:, 1],
        )
    if sticks:
        size[:, 0] = torch.where(
            is_stick.unsqueeze(-1), torch.full_like(size[:, 0], collapsed), size[:, 0]
        )
        size[:, 1] = torch.where(
            is_stick.unsqueeze(-1),
            torch.stack((stick_r, stick_h, torch.zeros_like(stick_r)), dim=-1),
            size[:, 1],
        )
    tiny = size.max(dim=-1).values <= collapsed * 1.5
    host = torch.where(
        (is_cyl | is_lying).unsqueeze(-1),
        pos[:, 1],
        torch.where(
            is_ball.unsqueeze(-1),
            pos[:, 3],
            torch.where(is_hollow.unsqueeze(-1), pos[:, objects.WALL_PART0], pos[:, 0]),
        ),
    )
    pos = torch.where(tiny.unsqueeze(-1), host.unsqueeze(1), pos)
    half = torch.stack((hx, hy, hz), dim=-1)
    half[is_cyl, 0] = mean_half[is_cyl]
    half[is_cyl, 1] = mean_half[is_cyl]
    return size, pos, half, cls


def grasp_half_size(
    size: torch.Tensor, half: torch.Tensor, cls: torch.Tensor
) -> torch.Tensor:
    g = half.clone()
    knob = (cls == objects.KNOB_CLASS).unsqueeze(-1)
    bar = (cls == objects.BAR_CLASS).unsqueeze(-1)
    stick = (cls == objects.STICK_CLASS).unsqueeze(-1)
    hollow = torch.isin(
        cls, torch.tensor(objects.HOLLOW_CLASSES, device=cls.device)
    ).unsqueeze(-1)
    g[:, :2] = torch.where(
        knob,
        size[:, 1, :1],
        torch.where(
            bar,
            half[:, 1:2],
            torch.where(
                stick,
                half[:, :1],
                torch.where(hollow, size[:, objects.WALL_PART0, :1], half[:, :2]),
            ),
        ),
    )
    return g


def rim_radius(pos: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
    hollow = torch.isin(cls, torch.tensor(objects.HOLLOW_CLASSES, device=cls.device))
    return torch.where(
        hollow,
        torch.linalg.norm(pos[:, objects.WALL_PART0, :2], dim=-1),
        torch.zeros_like(pos[:, 0, 0]),
    )


def part_extents(
    size: torch.Tensor, is_roller: torch.Tensor | None = None
) -> torch.Tensor:
    n, parts = size.shape[:2]
    r0 = size[..., 0]
    upright = torch.stack((r0, r0, size[..., 1]), dim=-1)
    if is_roller is None:
        cyl_ext = upright
    else:
        cyl_ext = torch.where(
            is_roller.view(n, 1, 1),
            torch.stack((r0, size[..., 1], r0), dim=-1),
            upright,
        )
    kind = torch.arange(parts, device=size.device).view(1, parts, 1)
    return torch.where(
        kind == 1,
        cyl_ext,
        torch.where(kind == 3, torch.stack((r0, r0, r0), dim=-1), size),
    )


def part_volumes(size: torch.Tensor) -> torch.Tensor:
    kind = torch.arange(size.shape[1], device=size.device).view(1, -1)
    vol = torch.where(
        kind == 1,
        math.pi * size[..., 0] ** 2 * 2.0 * size[..., 1],
        torch.where(
            kind == 3,
            4.0 / 3.0 * math.pi * size[..., 0] ** 3,
            8.0 * size[..., 0] * size[..., 1] * size[..., 2],
        ),
    )
    ext = part_extents(size)
    return torch.where(
        ext.max(dim=-1).values <= objects.COLLAPSED_HALF * 1.5,
        torch.zeros_like(vol),
        vol,
    )


ROLLER_QUAT = (0.7071068, 0.7071068, 0.0, 0.0)


def part_quats(cls: torch.Tensor) -> torch.Tensor:
    n = cls.shape[0]
    q = torch.zeros(n, len(objects.OBJECT_GEOMS), 4, device=cls.device)
    q[..., 0] = 1.0
    lying = torch.isin(
        cls, torch.tensor(objects.LYING_CYLINDER_CLASSES, device=cls.device)
    )
    q[lying, 1] = torch.tensor(ROLLER_QUAT, device=cls.device)
    hollow = torch.isin(cls, torch.tensor(objects.HOLLOW_CLASSES, device=cls.device))
    if bool(hollow.any()):
        for i in range(objects.WALL_SEGMENTS):
            th = 2.0 * math.pi * i / objects.WALL_SEGMENTS
            q[hollow, objects.WALL_PART0 + i] = torch.tensor(
                (math.cos(th / 2), 0.0, 0.0, math.sin(th / 2)), device=cls.device
            )
    return q


def _mass_properties(
    size: torch.Tensor, pos: torch.Tensor, mass: torch.Tensor, is_roller: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = size.shape[0]
    device = size.device
    parts = size.shape[1]
    cyl = torch.zeros(n, parts, dtype=torch.bool, device=device)
    cyl[:, 1] = True
    sph = torch.zeros(n, parts, dtype=torch.bool, device=device)
    sph[:, 3] = True
    ext = part_extents(size, is_roller)
    vol = part_volumes(size)
    total = vol.sum(dim=1, keepdim=True).clamp(min=1e-12)
    part_mass = mass.unsqueeze(-1) * vol / total
    com = (part_mass.unsqueeze(-1) * pos).sum(dim=1) / mass.unsqueeze(-1).clamp(
        min=1e-12
    )
    a, b, c = ext[..., 0], ext[..., 1], ext[..., 2]
    box_i = torch.stack((b * b + c * c, a * a + c * c, a * a + b * b), dim=-1) / 3.0
    r, h = size[..., 0], size[..., 1]
    side = (3.0 * r * r + 4.0 * h * h) / 12.0
    axis = r * r / 2.0
    cyl_i = torch.where(
        is_roller.unsqueeze(-1).unsqueeze(-1),
        torch.stack((side, axis, side), dim=-1),
        torch.stack((side, side, axis), dim=-1),
    )
    sph_i = torch.stack((r * r, r * r, r * r), dim=-1) * (2.0 / 5.0)
    local = torch.where(
        cyl.unsqueeze(-1), cyl_i, torch.where(sph.unsqueeze(-1), sph_i, box_i)
    ) * part_mass.unsqueeze(-1)
    inertia = torch.diag_embed(local).sum(dim=1)
    d = pos - com.unsqueeze(1)
    d2 = (d * d).sum(dim=-1)
    eye = torch.eye(3, device=device).expand(n, 3, 3)
    shift = part_mass.unsqueeze(-1).unsqueeze(-1) * (
        d2.unsqueeze(-1).unsqueeze(-1) * eye.unsqueeze(1)
        - d.unsqueeze(-1) * d.unsqueeze(-2)
    )
    inertia = inertia + shift.sum(dim=1)
    evals, evecs = torch.linalg.eigh(inertia.double())
    flip = torch.linalg.det(evecs) < 0
    evecs[flip, :, 0] = -evecs[flip, :, 0]
    quat = _quat_from_matrix(evecs.float())
    return com, evals.float().clamp(min=1e-9), quat


ALL_QUANTITIES = ("shape", "mass", "friction")


@requires_model_fields(
    "geom_size",
    "geom_rbound",
    "geom_aabb",
    "geom_pos",
    "geom_quat",
    "geom_friction",
    "body_mass",
    "body_inertia",
    "body_ipos",
    "body_iquat",
    recompute=RecomputeLevel.set_const,
)
def randomize_object_shape(
    env,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    mass_range: tuple[float, float] = objects.OBJECT_MASS_RANGE,
    friction_range: tuple[float, float] = objects.OBJECT_FRICTION_RANGE,
    variety: float = 1.0,
    redraw: tuple[str, ...] = ALL_QUANTITIES,
    shape_weights: tuple[float, ...] | None = None,
) -> None:
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device)
    n = int(env_ids.numel())
    if n == 0:
        return
    unknown = set(redraw) - set(ALL_QUANTITIES)
    if unknown:
        raise ValueError(f"redraw got {sorted(unknown)}, expected {ALL_QUANTITIES}")
    if not redraw:
        return
    local, _ = asset.find_geoms(list(objects.OBJECT_GEOMS), preserve_order=True)
    gids = torch.as_tensor(
        [int(asset.indexing.geom_ids[i]) for i in local], device=env.device
    )
    body_local, _ = asset.find_bodies(["object"], preserve_order=True)
    bid = int(asset.indexing.body_ids[body_local[0]])
    state = _state(env, asset_cfg.name)
    if "shape" in redraw:
        size, pos, half, cls = _compose(n, env.device, None, variety, shape_weights)
    else:
        size = state["size"][env_ids]
        pos = state["pos"][env_ids]
        half = state["half"][env_ids]
        cls = state["cls"][env_ids]
    if "mass" in redraw:
        lo, hi = mass_range
        mass = lo + (hi - lo) * torch.rand(n, device=env.device)
    else:
        mass = state["mass"][env_ids]
    if "friction" in redraw:
        flo, fhi = friction_range
        fric = flo + (fhi - flo) * torch.rand(n, 1, device=env.device)
    else:
        fric = state["fric"][env_ids].unsqueeze(-1)
    is_roller = torch.isin(
        cls, torch.tensor(objects.LYING_CYLINDER_CLASSES, device=cls.device)
    )
    com, inertia, iquat = _mass_properties(size, pos, mass, is_roller)
    grid_env, grid_geom = torch.meshgrid(env_ids, gids, indexing="ij")
    env.sim.model.geom_size[grid_env, grid_geom] = size
    env.sim.model.geom_pos[grid_env, grid_geom] = pos
    env.sim.model.geom_quat[grid_env, grid_geom] = part_quats(cls)
    env.sim.model.geom_friction[grid_env, grid_geom, 0] = fric.expand(n, len(gids))
    env.sim.model.body_mass[env_ids, bid] = mass
    env.sim.model.body_ipos[env_ids, bid] = com
    env.sim.model.body_inertia[env_ids, bid] = inertia
    env.sim.model.body_iquat[env_ids, bid] = iquat
    _recompute_geom_bounds(env, env_ids.to(torch.int), asset_cfg)
    state["size"][env_ids] = size
    state["pos"][env_ids] = pos
    state["half"][env_ids] = half
    state["cls"][env_ids] = cls
    state["mass"][env_ids] = mass
    state["fric"][env_ids] = fric.squeeze(-1)


def _state(env, asset_name: str = "object") -> dict:
    cache = getattr(env, "_object_shape_state", None)
    if cache is None:
        cache = env._object_shape_state = {}
    state = cache.get(asset_name)
    if state is not None:
        return state
    asset = env.scene[asset_name]
    local, _ = asset.find_geoms(list(objects.OBJECT_GEOMS), preserve_order=True)
    gids = torch.as_tensor(
        [int(asset.indexing.geom_ids[i]) for i in local], device=env.device
    )
    size = env.sim.model.geom_size[:, gids]
    pos = env.sim.model.geom_pos[:, gids]
    gtype = torch.as_tensor(env.sim.model.geom_type, device=env.device)[gids]
    is_cyl = (gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER)).view(1, -1, 1)
    is_sph = (gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE)).view(1, -1, 1)
    ext = torch.where(
        is_cyl,
        torch.stack((size[..., 0], size[..., 0], size[..., 1]), dim=-1),
        torch.where(
            is_sph,
            torch.stack((size[..., 0], size[..., 0], size[..., 0]), dim=-1),
            size,
        ),
    )
    body_local, _ = asset.find_bodies(["object"], preserve_order=True)
    bid = int(asset.indexing.body_ids[body_local[0]])

    def per_world(x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == env.num_envs:
            return x.clone()
        return x[:1].expand(env.num_envs, *x.shape[1:]).clone()

    mass = torch.as_tensor(env.sim.model.body_mass[:], device=env.device)
    fric = torch.as_tensor(env.sim.model.geom_friction[:], device=env.device)
    state = {
        "half": per_world((pos.abs() + ext).max(dim=1).values),
        "cls": torch.zeros(env.num_envs, dtype=torch.long, device=env.device),
        "size": per_world(size),
        "pos": per_world(pos),
        "mass": per_world(mass[:, bid]),
        "fric": per_world(fric[:, gids[0], 0]),
    }
    cache[asset_name] = state
    return state


def object_half_size(env, asset_name: str = "object") -> torch.Tensor:
    return _state(env, asset_name)["half"]


def object_grasp_half_size(env, asset_name: str = "object") -> torch.Tensor:
    st = _state(env, asset_name)
    return grasp_half_size(st["size"], st["half"], st["cls"])


def object_rim_radius(env, asset_name: str = "object") -> torch.Tensor:
    st = _state(env, asset_name)
    return rim_radius(st["pos"], st["cls"])


def object_shape_class(env, asset_name: str = "object") -> torch.Tensor:
    return _state(env, asset_name)["cls"]
