# MELT

**Multiscale Point Tokens for Zero-Shot Sim-to-Real Pick-and-Place**

How can robots learn fast and reliable real-world pick-and-place entirely in simulation?

We introduce **MELT**, a compact point-cloud encoder that adaptively fuses fine-grained local geometry with broader spatial context. Through online distillation and reinforcement learning, we train a lightweight recurrent policy entirely in simulation and deploy it directly on a real robot using a single RGB-D camera.

<p align="center">
  <img src="media/continuous.gif" width="32%" alt="The robot places three successive objects into a bin.">
  <img src="media/rolling-orange.gif" width="32%" alt="The gripper follows a rolling orange, grasps it and places it in the bin.">
  <img src="media/ball-redirection.gif" width="32%" alt="A tennis ball changes direction after gripper contact near the table edge. The robot follows, grasps and places it.">
  <br>
  <img src="media/demonstrations.svg" width="97%" alt="Continuous Pick-and-Place · Dynamic Grasping · Reactive Manipulation">
</p>

This repository provides simulation training and evaluation code, along with pretrained checkpoints.

## Quick start

Download and extract the full repository. Run both commands from its root with Python 3.11. The first reassembles the twelve split student checkpoints and verifies all thirteen original SHA-256 hashes. The second recomputes the reported statistics from the included records. Both commands use only the standard library.

```bash
python restore.py
python reproduce.py verify
```

For model checks and simulation, use Linux and Python 3.11. The reference environment used PyTorch 2.13.0 with CUDA 13.0. Choose a compatible NVIDIA driver and a GPU with enough memory for the requested batch. Use a fresh environment without custom simulator variables.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python check.py
python run.py eval --input xyz --seed 104 --scene 101 --smoke
```

`check.py` tests the networks on synthetic CPU inputs, including empty point sets, and checks the timing rule. The smoke command runs a short GPU rollout with 16 environments and 64 control steps. Use full evaluations for comparisons.

## Evaluate the released policies

| Experiment | Input | SR@4s (%) | Placements/min/arm |
|---|---|---:|---:|
| Tables II–III | XYZ | 97.15 ± 0.35 | 27.75 ± 0.59 |
| Tables I–II | XYZ+RGB | 97.09 ± 0.28 | 28.00 ± 1.14 |

```bash
python run.py eval --input xyzrgb --seed 104 --scene 101
python reproduce.py evaluate main
python reproduce.py evaluate interventions
python reproduce.py evaluate appearance
```

The three suites launch 18, 36 and 36 rollouts respectively. Run `python reproduce.py evaluate all` to run all three. Each rollout starts in its own process. Completed JSON files in `runs/evaluation/` are reused after checking the seeds, condition, step count and checkpoint digest. Choose a fresh directory with `--out` to repeat a suite. Each summary reports the measured values alongside the reference statistics. GPU kernels, hardware and simulation trajectories can introduce variation.

- **Main** evaluates the final policies trained with seeds 104, 105 and 106. Each policy is evaluated with seeds 101, 202 and 303. Average the three evaluations for each training seed, then take the mean and sample standard deviation across training seeds.
- **Interventions** reproduces the separate XYZ batch in Fig. 5. Compare the distilled policy with the PPO policy, then either zero its visual embedding or exchange point clouds and visual timing metadata using a fixed permutation without self-matches. Proprioception stays with its own environment.
- **Appearance** pairs nominal and shifted lighting and materials for each checkpoint and evaluation seed.

Every full rollout uses 256 parallel environments for 2,400 control steps at 50 Hz. This gives 48 seconds per arm with 40-second episode horizons. SR@4s counts placements within four seconds among completed placements and unsuccessful instances terminated after four seconds. Unfinished instances at the cutoff are excluded. A retry keeps the same timer. Throughput counts every placement, including late ones, divided by 12,288 simulated arm-seconds and multiplied by 60.

The reference CSVs in `results/` contain per-rollout counts for the main and appearance experiments and per-training-seed averages for Fig. 5. Only the reporting script reads these files. Simulation evaluates the selected checkpoint directly.

## Train

```bash
python run.py teacher
python run.py distill --input xyz --seed 104
python run.py ppo --input xyz --seed 104
```

Each stage can run independently. By default, distillation loads the released teacher and PPO loads the released distilled actor and teacher critic. To chain newly trained stages, pass the new files explicitly.

```bash
python run.py distill --input xyzrgb --seed 105 --teacher path/to/model_8999.pt
python run.py ppo --input xyzrgb --seed 105 --teacher path/to/model_8999.pt --student path/to/model_2999.pt
python run.py eval --input xyzrgb --seed 105 --scene 101 --checkpoint path/to/model_1599.pt
```

| Stage | Parallel environments | Iterations | Output |
|---|---:|---:|---|
| Privileged PPO teacher, seed 42 | 8,192 | 9,000 | `logs/rsl_rl/melt_teacher/` |
| Online distillation | 512 | 3,000 | `runs/melt_distill/` |
| Asymmetric PPO | 512 | 1,600 | `runs/melt_ppo/` |

The student collects 32 control steps per rollout. Distillation matches bounded action means on student-generated states with 16-step gradient segments. PPO uses a 100-iteration critic warm-up followed by joint optimization. The supplied teacher is the reference initialization for the published student runs. Training from scratch is stochastic.

## Project layout

- `src/melt/encoder.py` and `policy.py` implement multiscale fusion and recurrent control.
- `src/melt/config.py` and `tasks/pick_place/` define observations, simulation and rewards.
- `src/melt/evaluation.py`, `interventions.py` and `appearance.py` implement the three evaluation protocols.
- `checkpoints/teacher.pt` is shared. Each input and seed directory contains `distilled.pt` and `policy.pt`. Load only trusted training checkpoints.
- `assets/` contains the simulation noise parameters and robot model. The robot files retain their upstream license in `assets/robot/LICENSE`.
