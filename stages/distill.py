from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

TASK = "Mjlab-Pick-Place-PiperX-Distill"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default=TASK)
    p.add_argument("--teacher")
    p.add_argument("--resume")
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument(
        "--iterations",
        type=int,
        default=1500,
    )
    p.add_argument("--run-name", default="")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--cadence",
        default=None,
    )
    p.add_argument(
        "--sensor",
        default="measured",
        choices=("measured", "clean"),
    )
    p.add_argument(
        "--episode-length-s",
        type=float,
        default=None,
    )
    p.add_argument("--log-root", default="logs/rsl_rl")
    p.add_argument("--logger", default="tensorboard", choices=("tensorboard",))
    a = p.parse_args()
    if not a.teacher and not a.resume:
        p.error("pass --teacher to start, or --resume to continue")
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
    if a.sensor == "clean":
        import dataclasses as _dc

        term = env_cfg.observations["camera"].terms["scene"]
        term.params["noise_cfg"] = _dc.replace(term.params["noise_cfg"], strength=0.0)
        term.params["mask_jitter_px"] = 0
    print(f"[INFO] depth realism: {a.sensor}")
    agent_cfg.max_iterations = a.iterations
    agent_cfg.run_name = a.run_name
    agent_cfg.logger = a.logger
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
    runner_cls = load_runner_cls(a.task)
    assert runner_cls is not None, f"{a.task} registered no runner class"
    runner = runner_cls(env, cfg_dict, str(log_dir), a.device)
    if a.resume:
        print(f"[INFO] resuming student from {a.resume}")
        runner.load(a.resume, map_location=a.device)
    else:
        print(f"[INFO] teacher from {a.teacher}")
        runner.load(
            a.teacher,
            load_cfg={"teacher": True, "iteration": False},
            strict=True,
            map_location=a.device,
        )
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
