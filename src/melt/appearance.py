"""Lighting and material shifts for paired evaluation."""

import math

import torch
from mjlab.managers import EventTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.utils.spec_config import MaterialCfg, TextureCfg

EVENT = "rgb_dr_scene_appearance"
TABLE = "rgb_dr_terrain"
OBJECT = "rgb_dr_object"
TABLE_TEX = "rgb_dr_mat_texture"
SKY = "rgb_dr_background"
TRAIN = {
    "cone_deg_max": 8.0,
    "diffuse_intensity": (0.48, 0.60),
    "diffuse_red_blue_tint_bound": 0.025,
    "ambient_intensity": (0.12, 0.22),
    "table_specular": (0.03, 0.09),
    "object_specular": (0.06, 0.18),
    "texture_repeat": (10.0, 18.0),
}


def _index(env, mode):
    model = env.sim.mj_model
    lights = [
        i for i in range(model.nlight) if model.light(i).name.split("/")[-1] == "sun"
    ]
    if len(lights) != 1:
        raise RuntimeError(f"Expected one frozen scene sun, found {lights}")
    materials = {}
    geoms = {}
    for material_name in (TABLE, OBJECT):
        matches = [
            i
            for i in range(model.nmat)
            if model.material(i).name.split("/")[-1] == material_name
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected one {material_name} material, found {matches}"
            )
        mat_id = materials[material_name] = matches[0]
        ids = [i for i in range(model.ngeom) if int(model.geom_matid[i]) == mat_id]
        if not ids:
            raise RuntimeError(f"No surfaces use {material_name}")
        geoms[material_name] = tuple(ids)
    return lights[0], materials, geoms


@requires_model_fields(
    "light_dir",
    "light_diffuse",
    "light_ambient",
    "mat_rgba",
    "mat_specular",
    "mat_texrepeat",
)
def apply_scene_appearance(env, env_ids=None, *, mode, seed):
    model = env.sim.model
    device = env.device
    ids = torch.arange(env.num_envs, device=device) if env_ids is None else env_ids
    if not hasattr(env, "_rgb_dr_scene_index"):
        env._rgb_dr_scene_index = _index(env, mode)
        env._rgb_dr_scene_rng = torch.Generator(device=device).manual_seed(
            seed + 2_462_583
        )
    light, mats, geoms = env._rgb_dr_scene_index
    if mode == "train":
        u = torch.rand((len(ids), 8), device=device, generator=env._rgb_dr_scene_rng)
    else:
        presets = torch.tensor(
            [
                [0.10, 1.0, 0.03, 0.18, 0.30, 0.40, 0.40, 0.0],
                [0.55, 1.0, 0.97, 0.82, 0.74, 0.60, 0.55, 1.0],
                [0.32, 0.7, 0.16, 0.70, 0.40, 0.38, 0.70, 0.25],
                [0.79, 0.7, 0.84, 0.30, 0.70, 0.62, 0.45, 0.75],
            ],
            device=device,
        )
        u = presets[ids % 4]
    a, b, intensity, tint, ambient, table_spec, object_spec, texture_scale = u.unbind(1)
    azimuth = 2.0 * math.pi * a
    elevation = (
        math.radians(TRAIN["cone_deg_max"] if mode == "train" else 10.0) * b.sqrt()
    )
    model.light_dir[ids, light] = torch.stack(
        (
            elevation.sin() * azimuth.cos(),
            elevation.sin() * azimuth.sin(),
            -elevation.cos(),
        ),
        dim=-1,
    )
    diffuse_range = TRAIN["diffuse_intensity"] if mode == "train" else (0.47, 0.62)
    diffuse = diffuse_range[0] + (diffuse_range[1] - diffuse_range[0]) * intensity
    tint = TRAIN["diffuse_red_blue_tint_bound"] * (2.0 * tint - 1.0)
    model.light_diffuse[ids, light] = torch.stack(
        (diffuse * (1 + tint), diffuse, diffuse * (1 - tint)), dim=-1
    )
    ambient_range = TRAIN["ambient_intensity"]
    model.light_ambient[ids, light] = (
        ambient_range[0] + (ambient_range[1] - ambient_range[0]) * ambient[:, None]
    )
    for name, spec in ((TABLE, table_spec), (OBJECT, object_spec)):
        material_id = mats[name]
        model.mat_rgba[ids, material_id] = model.geom_rgba[ids, geoms[name][0]]
        lower, upper = TRAIN["table_specular" if name == TABLE else "object_specular"]
        model.mat_specular[ids, material_id] = lower + (upper - lower) * spec
    tex_range = TRAIN["texture_repeat"] if mode == "train" else (7.0, 24.0)
    model.mat_texrepeat[ids, mats[TABLE]] = (
        tex_range[0] + (tex_range[1] - tex_range[0]) * texture_scale[:, None]
    )


def configure(env_cfg, mode, seed):
    terrain = env_cfg.scene.terrain
    object_cfg = env_cfg.scene.entities["object"]
    for sensor in env_cfg.scene.sensors:
        if getattr(sensor, "name", None) == "scene_cam":
            sensor.use_textures = True
            sensor.use_shadows = True
    checker = mode == "train"
    terrain.textures = (
        *terrain.textures,
        TextureCfg(
            name=TABLE_TEX,
            type="2d",
            builtin="checker" if checker else "gradient",
            rgb1=(0.96, 0.96, 0.96),
            rgb2=(0.86, 0.87, 0.88) if checker else (0.83, 0.87, 0.91),
            width=64,
            height=64,
        ),
        TextureCfg(
            name=SKY,
            type="skybox",
            builtin="gradient",
            width=32,
            height=32,
            rgb1=(0.17, 0.18, 0.19) if checker else (0.22, 0.20, 0.18),
            rgb2=(0.08, 0.09, 0.10),
        ),
    )
    terrain.materials = (
        *terrain.materials,
        MaterialCfg(
            name=TABLE,
            texture=TABLE_TEX,
            texrepeat=(14.0, 14.0),
            geom_names_expr=("terrain",),
            reflectance=0.0,
        ),
    )
    object_cfg.materials = (
        *object_cfg.materials,
        MaterialCfg(name=OBJECT, geom_names_expr=(".*",), reflectance=0.0),
    )
    if EVENT in env_cfg.events or "repr_appearance" not in env_cfg.events:
        raise RuntimeError("Unexpected appearance configuration")
    env_cfg.events[EVENT] = EventTermCfg(
        func=apply_scene_appearance,
        params={"mode": mode, "seed": seed},
        mode="reset",
    )
