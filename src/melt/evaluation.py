"""Continuous evaluation of a fixed MELT policy."""

from dataclasses import asdict

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from melt import evalcfg
from melt.interventions import prepare_intervention
from melt.runners import PickPlaceOnPolicyRunner


def score_step(age, placed, done, dt, budget=4.0):
    """Advance the per-instance timer. Late completions count once as misses."""
    age.add_(dt)
    wins = placed & (age <= budget)
    misses = (placed | done.bool()) & (age > budget)
    age[placed | done.bool()] = 0.0
    return wins, misses


def evaluate(task, checkpoint, condition, scene, steps, device="cuda:0"):
    cfg = load_env_cfg(task, play=True)
    evalcfg.apply_sensor(cfg, task, "measured")
    cfg.actions["arm"].slew_scale = 1.0
    cfg.actions["arm"].lowpass_hz = None
    cfg.actions["arm"].interp = "linear"
    agent = load_rl_cfg(task)
    n = cfg.scene.num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    try:
        runner = PickPlaceOnPolicyRunner(env, asdict(agent), device=device)
        evalcfg.load_weights(runner, str(checkpoint), device)
        policy = runner.get_inference_policy(device=device)
        pick = env.unwrapped.command_manager.get_term("pick")
        dt = env.unwrapped.step_dt
        if abs(dt - 0.02) > 1e-8:
            raise ValueError("Expected 50 Hz control")
        policy.reset()
        obs = env.get_observations()
        if isinstance(obs, tuple):
            obs = obs[0]
        age = torch.zeros(n, device=device)
        total = torch.zeros(3, dtype=torch.long, device=device)
        # Preserve the random stream used at the start of each recorded rollout.
        torch.randperm(n, device=device)
        with torch.inference_mode():
            alter, audit = prepare_intervention(
                evalcfg.evaluated_network(runner), obs, scene, condition
            )
            for _ in range(steps):
                out = env.step(policy(alter(obs)))
                obs, done = out[0], out[2]
                policy.reset(done)
                placed = pick.just_placed.bool()
                wins, misses = score_step(age, placed, done, dt)
                total += torch.stack((wins.sum(), misses.sum(), placed.sum()))
            audit.finish(steps)
        # Active instances at the rollout cutoff receive no verdict.
        ok, fail, count = total.tolist()
        seconds = dt * n * steps
        return dict(
            within_budget=ok,
            scored=ok + fail,
            placed=count,
            arm_seconds=seconds,
            sr_percent=100 * ok / max(ok + fail, 1),
            placements_per_minute=60 * count / seconds,
        )
    finally:
        env.close()
