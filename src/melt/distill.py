from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
from mjlab.rl import MjlabOnPolicyRunner, RslRlBaseRunnerCfg, RslRlModelCfg
from rsl_rl.algorithms import Distillation

from melt.runners import ActionApiRunnerMixin


@dataclass
class RslRlDistillationAlgorithmCfg:
    num_learning_epochs: int = 1
    gradient_length: int = 16
    learning_rate: float = 5.0e-4
    max_grad_norm: float | None = 1.0
    loss_type: Literal["mse", "huber"] = "mse"
    optimizer: Literal["adam", "adamw", "sgd", "rmsprop"] = "adam"
    class_name: str = "Distillation"


@dataclass
class RslRlDistillationRunnerCfg(RslRlBaseRunnerCfg):
    class_name: str = "DistillationRunner"
    student: RslRlModelCfg = field(
        default_factory=lambda: RslRlModelCfg(
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 0.6,
                "std_type": "scalar",
            }
        )
    )
    teacher: RslRlModelCfg = field(default_factory=RslRlModelCfg)
    algorithm: RslRlDistillationAlgorithmCfg = field(
        default_factory=RslRlDistillationAlgorithmCfg
    )


class PickPlaceDistillationRunner(ActionApiRunnerMixin, MjlabOnPolicyRunner):
    def __init__(
        self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu"
    ) -> None:
        for key in ("student", "teacher"):
            if key not in train_cfg:
                continue
            for opt in ("cnn_cfg", "distribution_cfg"):
                if train_cfg[key].get(opt) is None:
                    train_cfg[key].pop(opt, None)
            if train_cfg[key].get("rnn_type") is None:
                for opt in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
                    train_cfg[key].pop(opt, None)
        super().__init__(env, train_cfg, log_dir, device)

    def learn(
        self, num_learning_iterations: int, init_at_random_ep_len: bool = False
    ) -> None:
        if not getattr(self.alg, "teacher_loaded", False):
            raise ValueError(
                "No teacher was loaded, so there is nothing to distill.  Pass the "
                "state policy's checkpoint with --teacher."
            )
        super().learn(num_learning_iterations, init_at_random_ep_len)


class BoundedDistillation(Distillation):
    """Supervise the bounded action mean at states visited by the student."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mse = self.loss_fn

        def bounded_mse(student_out, teacher_out):
            return mse(torch.tanh(student_out), torch.tanh(teacher_out))

        self.loss_fn = bounded_mse
