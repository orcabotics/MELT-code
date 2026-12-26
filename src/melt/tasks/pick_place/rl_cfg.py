from __future__ import annotations

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from melt import robot as piper

SQUASHED = "melt.squashed:PreSquashGaussianDistribution"
BOUNDED_INIT_STD: tuple[float, ...] = tuple(
    0.6 * piper.PICK_ARM_SCALE[j] / piper.BOUNDED_ARM_SCALE[j]
    for j in piper.ARM_JOINT_ORDER
) + (0.6,)


def bounded_init_std(scale: float = 1.0) -> list[float]:
    return [float(v * scale) for v in BOUNDED_INIT_STD]


def _distribution_cfg(bounded: bool, std_min: list[float] | None = None) -> dict:
    cfg = {
        "class_name": SQUASHED if bounded else "GaussianDistribution",
        "init_std": list(BOUNDED_INIT_STD) if bounded else 0.6,
        "std_type": "scalar",
    }
    if bounded and std_min is not None:
        cfg["std_range"] = (list(std_min), 2.0)
    return cfg


def pick_place_ppo_runner_cfg(
    experiment_name: str = "piperx_pick_place",
    max_iterations: int = 3000,
    bounded: bool = True,
    entropy_coef: float = 0.012,
    std_min: list[float] | None = None,
) -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg=_distribution_cfg(bounded, std_min),
        ),
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=entropy_coef,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            desired_kl=0.01,
            gamma=0.99,
            lam=0.95,
            max_grad_norm=1.0,
        ),
        experiment_name=experiment_name,
        logger="tensorboard",
        wandb_project="melt",
        wandb_tags=("piperx", "pick-place", "state"),
        save_interval=100,
        num_steps_per_env=32,
        max_iterations=max_iterations,
        obs_groups={
            "actor": ("proprio", "object"),
            "critic": ("proprio", "object", "privileged"),
        },
    )
