from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

from melt import latency
from melt.checkpoints import as_actor_checkpoint

TASK = "Mjlab-Pick-Place-PiperX-Vision"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default=TASK)
    p.add_argument("--student")
    p.add_argument("--critic")
    p.add_argument("--resume")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument(
        "--iterations",
        type=int,
        default=3000,
    )
    p.add_argument(
        "--init-std",
        type=float,
        default=0.15,
    )
    p.add_argument("--learning-rate", type=float, default=1.0e-4)
    p.add_argument(
        "--desired-kl",
        type=float,
        default=0.005,
    )
    p.add_argument(
        "--entropy-coef",
        type=float,
        default=0.002,
    )
    p.add_argument(
        "--critic-warmup",
        type=int,
        default=100,
    )
    p.add_argument("--run-name", default="")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--cadence",
        default=None,
    )
    p.add_argument(
        "--episode-length-s",
        type=float,
        default=None,
    )
    p.add_argument("--log-root", default="logs/rsl_rl")
    p.add_argument("--logger", default="tensorboard", choices=("tensorboard",))
    latency.add_latency_args(p)
    a = p.parse_args()
    if not a.resume and not a.student:
        p.error(
            "pass --student (and ideally --critic) to start, or --resume to continue"
        )
    configure_torch_backends()
    env_cfg = load_env_cfg(a.task)
    agent_cfg = load_rl_cfg(a.task)
    env_cfg.scene.num_envs = a.num_envs
    if a.episode_length_s is not None:
        env_cfg.episode_length_s = float(a.episode_length_s)
        print(f"[INFO] episode length: {env_cfg.episode_length_s} s")
    env_cfg.seed = a.seed
    agent_cfg.seed = a.seed
    if a.cadence is not None:
        from melt.shapes import ALL_QUANTITIES

        redraw = (
            ALL_QUANTITIES
            if a.cadence == "object"
            else ()
            if a.cadence == "episode"
            else tuple(s.strip() for s in a.cadence.split(",") if s.strip())
        )
        unknown = set(redraw) - set(ALL_QUANTITIES)
        if unknown:
            p.error(f"--cadence: unknown {sorted(unknown)}")
        env_cfg.commands["pick"].redraw_on_place = redraw
        env_cfg.commands["pick"].reshape_on_place = bool(redraw)
        print(f"[INFO] training cadence: redraw_on_place={redraw}")
    prior = latency.prior_from_args(a)
    applied_prior = latency.apply_latency_prior(env_cfg, prior, seed=a.seed)
    if applied_prior:
        print(
            f"[INFO] training under latency prior: {prior.probs} "
            f"(mean {prior.mean_lag * latency.STEP_MS:.0f} ms)"
        )
    agent_cfg.max_iterations = a.iterations
    agent_cfg.run_name = a.run_name
    agent_cfg.logger = a.logger
    agent_cfg.algorithm.learning_rate = a.learning_rate
    agent_cfg.algorithm.desired_kl = a.desired_kl
    agent_cfg.algorithm.entropy_coef = a.entropy_coef
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if a.run_name:
        stamp += f"_{a.run_name}"
    log_dir = (Path(a.log_root) / agent_cfg.experiment_name / stamp).resolve()
    print(f"[INFO] logging to {log_dir}")
    env = ManagerBasedRlEnv(cfg=env_cfg, device=a.device, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    cfg_dict = asdict(agent_cfg)
    dump_yaml(log_dir / "params" / "env.yaml", asdict(env_cfg))
    dump_yaml(log_dir / "params" / "agent.yaml", cfg_dict)
    runner_cls = load_runner_cls(a.task) or MjlabOnPolicyRunner
    runner = runner_cls(env, cfg_dict, str(log_dir), a.device)
    if a.resume:
        print(f"[INFO] resuming from {a.resume}")
        runner.load(a.resume, map_location=a.device)
    else:
        actor_path = as_actor_checkpoint(a.student, log_dir / "actor_from_student.pt")
        print(f"[INFO] actor from {a.student}")
        runner.load(
            actor_path,
            load_cfg={"actor": True, "iteration": False},
            strict=True,
            map_location=a.device,
        )
        if a.critic:
            print(f"[INFO] critic from {a.critic}")
            runner.load(
                a.critic,
                load_cfg={"critic": True, "iteration": False},
                strict=True,
                map_location=a.device,
            )
        else:
            print(
                "[WARN] no --critic: PPO will compute its first advantages from a "
                "randomly initialised value function and update the distilled "
                "actor with them."
            )
        if a.init_std is not None:
            actor = runner.alg.get_policy()
            from melt.squashed import PreSquashGaussianDistribution
            from melt.tasks.pick_place.rl_cfg import bounded_init_std

            if isinstance(actor.distribution, PreSquashGaussianDistribution):
                target = torch.tensor(bounded_init_std(a.init_std / 0.6))
            else:
                target = torch.tensor(float(a.init_std))
            with torch.no_grad():
                if hasattr(actor.distribution, "std_param"):
                    actor.distribution.std_param.copy_(
                        target.to(actor.distribution.std_param)
                    )
                elif hasattr(actor.distribution, "log_std_param"):
                    actor.distribution.log_std_param.copy_(
                        torch.log(target).to(actor.distribution.log_std_param)
                    )
                else:
                    raise RuntimeError(
                        f"{type(actor.distribution).__name__} exposes no std parameter to set"
                    )
            print(f"[INFO] action std reset to {target.tolist()}")
    if a.critic_warmup > 0 and not a.resume:
        alg = runner.alg
        actor_params = [q for q in alg.actor.parameters()]
        inner_update = alg.update
        warmup_until = runner.current_learning_iteration + a.critic_warmup

        def update_with_warmup():
            warming = runner.current_learning_iteration < warmup_until
            for q in actor_params:
                q.requires_grad_(not warming)
            saved = alg.schedule
            if warming:
                alg.schedule = "fixed"
            try:
                losses = inner_update()
            finally:
                alg.schedule = saved
            return losses

        alg.update = update_with_warmup
        print(f"[INFO] critic-only for the first {a.critic_warmup} iterations")
    remaining = a.iterations - runner.current_learning_iteration
    if remaining <= 0:
        print(
            f"[INFO] already at iteration {runner.current_learning_iteration}; "
            f"nothing to do for a target of {a.iterations}"
        )
        env.close()
        return 0
    runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=True)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
