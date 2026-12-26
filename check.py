"""CPU-only checkpoint, dimension, intervention and timing checks."""

from dataclasses import asdict
from itertools import product

from run import ROOT, environment


def main():
    environment("eval")
    import torch
    from rsl_rl.models.mlp_model import MLPModel
    from tensordict import TensorDict

    from melt import action_api, evalcfg, robot
    from melt.config import configs
    from melt.evaluation import score_step
    from melt.interventions import prepare_intervention
    from melt.policy import SetRecurrentModel
    from melt.tasks.pick_place.cold_cfg import make_cold_env_cfg
    from melt.tasks.pick_place.rl_cfg import pick_place_ppo_runner_cfg

    torch.manual_seed(1)
    folder = ROOT / "checkpoints"

    def load(path, env):
        raw = torch.load(path, map_location="cpu", weights_only=True)
        action_api.check(
            raw, action_api.for_env_cfg(env, robot.PICK_HOME_KEYFRAME.joint_pos)
        )
        return raw

    t = load(folder / "teacher.pt", make_cold_env_cfg(sight=False))
    teacher_cfg = asdict(pick_place_ppo_runner_cfg().actor)
    for key in (
        "class_name",
        "cnn_cfg",
        "rnn_type",
        "rnn_num_layers",
        "rnn_hidden_dim",
    ):
        teacher_cfg.pop(key, None)
    teacher_obs = TensorDict({"state": torch.zeros(2, 57)}, [2])
    teacher = MLPModel(teacher_obs, {"actor": ["state"]}, "actor", 7, **teacher_cfg)
    teacher.load_state_dict(t["actor_state_dict"], strict=True)
    assert torch.isfinite(teacher(teacher_obs)).all()
    print("Teacher OK")
    for mode, seed, stage in product(
        ("xyz", "xyzrgb"), (104, 105, 106), ("distilled", "policy")
    ):
        env, _, agent = configs(mode, seed)
        path = folder / mode / str(seed) / (stage + ".pt")
        raw = load(path, env)
        _, weights = evalcfg.weights_in(raw)
        obs = TensorDict(
            {
                "camera": torch.rand(2, 512, 7),
                "proprio": torch.randn(2, 36),
                "vision_meta": torch.rand(2, 3),
            },
            batch_size=[2],
        )
        if mode == "xyz":
            obs["camera"][..., 4:] = 0
        obs["camera"][1, :, 3] = 0
        cfg = asdict(agent.actor)
        cfg.pop("class_name")
        actor = SetRecurrentModel(obs, agent.obs_groups, "actor", 7, **cfg)
        actor.load_state_dict(weights, strict=True)
        actor.eval()
        assert sum(v.numel() for v in actor.parameters()) == 939471
        with torch.inference_mode():
            for condition in ("policy", "wrong", "zero"):
                actor.reset()
                change, audit = prepare_intervention(actor, obs, 101, condition)
                out = actor(change(obs))
                audit.finish(1)
                assert out.shape == (2, 7) and torch.isfinite(out).all()
        print(mode, seed, stage, "OK")
    age = torch.tensor([0.0, 3.0, 4.0, 4.0, 4.0, 3.98])
    won, miss = score_step(
        age,
        torch.tensor([1, 0, 1, 0, 0, 1], dtype=torch.bool),
        torch.tensor([0, 1, 1, 1, 0, 0]),
        0.02,
    )
    assert won.tolist() == [True, False, False, False, False, True]
    assert miss.tolist() == [False, False, True, True, False, False]
    print("Metric checks OK")


if __name__ == "__main__":
    main()
