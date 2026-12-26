"""Simulation, observation and optimizer settings for both MELT inputs."""

from __future__ import annotations

import dataclasses

import torch
from mjlab.managers import EventTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.rl import RslRlModelCfg

from melt import camera, objects
from melt.distill import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
)
from melt.encoder import CONTEXT_INDICES
from melt.pc import cloud
from melt.tasks.pick_place.rl_cfg import _distribution_cfg, pick_place_ppo_runner_cfg
from melt.tasks.pick_place.robust_cfg import make_robust_env_cfg

NUM_POINTS = 512


class NativeAlignedCloud(cloud.WorkspaceCloud):
    """Use identical depth pixels for XYZ and color. No target labels enter the actor."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.modality = cfg.params["modality"]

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
        assert mode == "cloud" and target_channel == "none"
        assert self.params.get("dr") is None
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
        self.last_scene_image = img
        depth = img[:, 0] * float(cutoff_distance)
        b, h, w = depth.shape
        if self._rays is None or self._rays.shape[:2] != (h, w):
            self._rays = cloud.camera_rays(h, w, camera.FOVY_DEG, depth.device)
        sensor = env.scene[sensor_name]
        ci = sensor.camera_idx
        pts = cloud.unproject(
            depth,
            self._rays,
            env.sim.model.cam_pos[:, ci].float(),
            env.sim.model.cam_quat[:, ci].float(),
        )
        inside = (depth < float(cutoff_distance) - 1e-3) & cloud.in_workspace(
            pts, workspace
        )
        idx, count = cloud.draw_indices(inside, int(num_points))
        geom, _ = cloud.sample_points(
            pts, inside, int(num_points), bool(augment), idx=idx
        )
        rgb = sensor.data.rgb
        assert rgb is not None and rgb.dtype == torch.uint8
        color = (
            torch.gather(
                rgb.reshape(b, -1, 3), 1, idx[..., None].expand(-1, -1, 3)
            ).float()
            / 255.0
        )
        color = color * geom[..., 3:4]
        self.sample_indices = idx
        self.last_full_rgb = rgb
        self.last_aligned_rgb_cloud = torch.cat((geom, color), -1)
        out = torch.cat(
            (geom, color if self.modality == "XYZRGB" else torch.zeros_like(color)), -1
        )
        self.full_points, self.full_inside, self.last_depth = pts, inside, depth
        tm = (img[:, 1] > 0.5) & inside
        self.target_full_mask = tm
        self.target_full_count = tm.flatten(1).sum(-1)
        self.target_sampled_count = (
            torch.gather(tm.flatten(1), 1, idx) * geom[..., 3]
        ).sum(-1)
        self.synthetic_sample_count = torch.zeros(b, device=pts.device)
        sc = self._scene
        if scenery_dr and sc._pixel_radius is not None and sc._scenery is not None:
            synthetic = (
                (sc._pixel_radius[None] > sc._table_edge[:, None, None])
                & ~sc._protected[None]
                & (sc._scenery[:, None, None] != 0)
            )
            self.synthetic_sample_count = (
                torch.gather(synthetic.flatten(1), 1, idx) * geom[..., 3]
            ).sum(-1)
        return out, count

    def __call__(self, env, **kwargs):
        kwargs.pop("modality", None)
        return super().__call__(env, **kwargs)


@requires_model_fields("geom_rgba")
def appearance(env, env_ids=None):
    if not hasattr(env, "_repr_appearance_rng"):
        env._repr_appearance_rng = torch.Generator(device=env.device).manual_seed(
            int(env.cfg.seed) + 70000
        )
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    if len(ids) == 0:
        return
    model = env.sim.mj_model
    names = [model.geom(i).name for i in range(model.ngeom)]
    object_ids = [i for i, name in enumerate(names) if name.startswith("object/")]
    table_ids = [i for i, name in enumerate(names) if "terrain" in name]
    for group in (object_ids, table_ids):
        if not group:
            raise RuntimeError(f"cannot identify appearance asset geoms: {names}")
        color = 0.10 + 0.80 * torch.rand(
            (len(ids), 1, 3), device=env.device, generator=env._repr_appearance_rng
        )
        gi = torch.tensor(group, device=env.device)
        env.sim.model.geom_rgba[ids[:, None], gi[None], :3] = color


def configs(modality, seed, play=False):
    assert modality in ("xyz", "xyzrgb")
    cfg = make_robust_env_cfg(play=play, vision=True)
    old = cfg.observations["camera"].terms["scene"]
    params = dict(old.params)
    latency = tuple(params.get("latency_probs", cloud.DEFAULT_LATENCY_PROBS))
    term_params = {
        "sensor_name": camera.CAMERA_NAME,
        "command_name": "pick",
        "num_points": NUM_POINTS,
        "cutoff_distance": params.get("cutoff_distance", camera.CUTOFF_M),
        "min_depth": params.get("min_depth", 0.05),
        "noise_cfg": params["noise_cfg"],
        "mask_jitter_px": 0,
        "scenery_dr": False,
        "latency_probs": latency,
        "augment": not play,
        "mode": "cloud",
        "target_channel": "none",
        "workspace": dataclasses.replace(cloud.WORKSPACE, z_min=0.006),
        "dr": None,
        "modality": modality.upper(),
    }
    obs = {}
    for name, group in cfg.observations.items():
        if name == "camera":
            obs["camera"] = ObservationGroupCfg(
                terms={
                    "scene": ObservationTermCfg(
                        func=NativeAlignedCloud, params=term_params
                    )
                },
                enable_corruption=False,
                concatenate_terms=True,
            )
            obs["vision_meta"] = ObservationGroupCfg(
                terms={"meta": ObservationTermCfg(func=cloud.vision_meta)},
                enable_corruption=False,
                concatenate_terms=True,
            )
        else:
            obs[name] = group
    cfg.observations = obs
    env = cfg
    env.seed, env.scene.num_envs, env.episode_length_s = seed, 512, 36.0
    for sensor in env.scene.sensors:
        if getattr(sensor, "name", None) == camera.CAMERA_NAME:
            sensor.data_types = ("rgb", "depth", "segmentation")
            sensor.use_textures = False
    env.scene.terrain.materials = ()
    env.scene.terrain.textures = ()
    env.events["repr_appearance"] = EventTermCfg(func=appearance, mode="reset")
    weights = tuple(
        0.25 if k in ("box", "cylinder", "stepped", "l_shape") else 0.0
        for k in objects.SHAPE_CLASSES
    )
    for name, event in env.events.items():
        if name.startswith("object_shape"):
            event.params["shape_weights"] = weights
    groups = ("proprio", "camera", "vision_meta")
    ppo = pick_place_ppo_runner_cfg("melt_ppo", 1600, bounded=True)
    ppo.actor = RslRlModelCfg(
        hidden_dims=(256, 256, 128),
        activation="elu",
        obs_normalization=True,
        cnn_cfg={
            "camera": dict(
                type="MULTISCALE",
                init_seed=seed,
                conditioned=False,
                context_indices=list(CONTEXT_INDICES),
            )
        },
        class_name="melt.policy:SetRecurrentModel",
        rnn_type="gru",
        rnn_hidden_dim=256,
        rnn_num_layers=1,
        distribution_cfg=_distribution_cfg(True),
    )
    ppo.obs_groups = {
        "actor": groups,
        "critic": ("full_proprio", "object", "privileged"),
    }
    ppo.save_interval = 100
    dist = RslRlDistillationRunnerCfg(
        student=dataclasses.replace(ppo.actor),
        teacher=pick_place_ppo_runner_cfg(bounded=True).actor,
        algorithm=RslRlDistillationAlgorithmCfg(
            num_learning_epochs=1,
            gradient_length=16,
            learning_rate=5.0e-4,
            class_name="melt.distill:BoundedDistillation",
            max_grad_norm=1.0,
            loss_type="mse",
        ),
        experiment_name="melt_distill",
        logger="tensorboard",
        save_interval=100,
        num_steps_per_env=32,
        max_iterations=3000,
        obs_groups={"student": groups, "teacher": ("full_proprio", "object")},
    )
    dist.seed = ppo.seed = seed
    dist.logger = ppo.logger = "tensorboard"
    dist.upload_model = ppo.upload_model = False
    return env, dist, ppo
