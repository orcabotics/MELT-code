"""MELT training and single-checkpoint evaluation."""

import argparse
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def environment(stage):
    for k in list(os.environ):
        if k.startswith(
            (
                "PIPER_",
                "PC_",
                "PUSH_",
                "RESET_",
                "RECON_",
                "COMMAND_",
                "SMOOTH_",
                "APPROACH_",
                "JAW_",
                "GRIPPER_",
                "MULTISCALE_",
            )
        ):
            os.environ.pop(k)
    for k in (
        "TOP_DOWN_W",
        "WRIST_W",
        "SIGHT_RAMP",
        "SIGHT_ARM_W",
        "SIGHT_HAND_W",
        "TARGET_VISIBLE_FLOOR",
        "TARGET_VISIBLE_CEIL",
        "TARGET_GAP_SCALE",
        "OBS_LATENCY_PROBS",
        "HELD_PROXY_M",
        "OBJECT_ASTRAY_TERMINATE",
        "TABLE_TOUCH_W",
        "ROLL_RAMP_STEPS",
        "ROLL_DRAG_TAU_S",
    ):
        os.environ.pop(k, None)
    os.environ.update(
        PIPER_ACTION_DELTA="1",
        MUJOCO_GL="disable",
        WANDB_MODE="disabled",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )
    if stage in ("distill", "ppo"):
        os.environ.update(RESET_FULL_RANGE="1", PUSH_PENALTY_W="2")


def teacher():
    from mjlab.scripts.train import main as train
    from mjlab.tasks.registry import register_mjlab_task

    from melt.runners import PickPlaceOnPolicyRunner
    from melt.tasks.pick_place.cold_cfg import make_cold_env_cfg
    from melt.tasks.pick_place.rl_cfg import pick_place_ppo_runner_cfg

    task = "MELT-Teacher"
    register_mjlab_task(
        task_id=task,
        env_cfg=make_cold_env_cfg(sight=False),
        play_env_cfg=make_cold_env_cfg(sight=False, play=True),
        rl_cfg=pick_place_ppo_runner_cfg("melt_teacher", 9000),
        runner_cls=PickPlaceOnPolicyRunner,
    )
    sys.argv = [
        "train",
        task,
        "--env.scene.num-envs",
        "8192",
        "--agent.max-iterations",
        "9000",
        "--agent.run-name",
        "teacher",
        "--gpu-ids",
        "[0]",
        "--agent.logger",
        "tensorboard",
        "--agent.seed",
        "42",
    ]
    train()


def student(a):
    from mjlab.tasks.registry import register_mjlab_task

    from melt.config import configs
    from melt.distill import PickPlaceDistillationRunner
    from melt.runners import PickPlaceOnPolicyRunner

    env, dist, ppo = configs(a.input, a.seed)
    play = configs(a.input, a.seed, True)[0]
    fit = a.stage != "eval"
    distill = a.stage == "distill"
    task = "MELT-" + a.input + "-" + a.stage
    ck = ROOT / "checkpoints" / a.input / str(a.seed)
    if not fit:
        for cfg in (env, play):
            cfg.seed = a.scene
            cfg.scene.num_envs = 16 if a.smoke else 256
            cfg.episode_length_s = 40.0
            if a.condition == "shift":
                from melt.appearance import configure

                configure(cfg, "shift", a.scene)
    register_mjlab_task(
        task_id=task,
        env_cfg=env,
        play_env_cfg=play,
        rl_cfg=dist if distill else ppo,
        runner_cls=PickPlaceDistillationRunner if distill else PickPlaceOnPolicyRunner,
    )
    if not fit:
        from melt.evaluation import evaluate

        stage = "distilled" if a.condition == "distilled" else "policy"
        path = a.checkpoint or ck / (stage + ".pt")
        steps = 64 if a.smoke else 2400
        row = dict(
            input=a.input,
            condition=a.condition,
            training_seed=a.seed,
            evaluation_seed=a.scene,
            steps=steps,
            checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        row.update(
            evaluate(
                task,
                path,
                a.condition if a.condition != "shift" else "policy",
                a.scene,
                steps,
            )
        )
        text = json.dumps(row, indent=2)
        print(text)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            with a.out.open("x") as file:
                file.write(text + "\n")
        return
    script = ROOT / "stages" / ("distill.py" if distill else "finetune.py")
    sys.argv = [
        str(script),
        "--task",
        task,
        "--iterations",
        str(3000 if distill else 1600),
        "--num-envs",
        "512",
        "--episode-length-s",
        "36",
        "--seed",
        str(a.seed),
        "--logger",
        "tensorboard",
        "--log-root",
        str(a.runs),
        "--run-name",
        f"{a.input}_{a.seed}",
    ]
    if distill:
        sys.argv += ["--teacher", str(a.teacher)]
    else:
        sys.argv += [
            "--student",
            str(a.student or ck / "distilled.pt"),
            "--critic",
            str(a.teacher),
            "--learning-rate",
            "0.0001",
            "--desired-kl",
            "0.005",
            "--entropy-coef",
            "0.002",
            "--init-std",
            "0.15",
            "--critic-warmup",
            "100",
        ]
    runpy.run_path(str(script), run_name="__main__")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    sub.add_parser("teacher", help="Train the privileged teacher with seed 42")
    for name in ("distill", "ppo", "eval"):
        q = sub.add_parser(name)
        q.add_argument("--input", choices=["xyz", "xyzrgb"], default="xyz")
        q.add_argument("--seed", type=int, default=104, help="Training seed")
        if name == "eval":
            q.add_argument(
                "--condition",
                choices=["policy", "distilled", "zero", "wrong", "shift"],
                default="policy",
            )
            q.add_argument("--scene", type=int, default=101, help="Evaluation seed")
            q.add_argument("--out", type=Path)
            q.add_argument("--checkpoint", type=Path)
            q.add_argument(
                "--smoke", action="store_true", help="16 environments for 64 steps"
            )
        else:
            q.add_argument(
                "--teacher", type=Path, default=ROOT / "checkpoints/teacher.pt"
            )
            q.add_argument("--runs", type=Path, default=ROOT / "runs")
            if name == "ppo":
                q.add_argument("--student", type=Path)
    a = p.parse_args()
    environment(a.stage)
    if a.stage == "teacher":
        teacher()
    else:
        student(a)


if __name__ == "__main__":
    main()
