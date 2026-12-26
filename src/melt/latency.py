from __future__ import annotations

import dataclasses
import math

import torch

CONTROL_HZ = 50.0
STEP_MS = 1000.0 / CONTROL_HZ
LAGS: tuple[int, ...] = (0, 1, 2, 3, 4)


@dataclasses.dataclass(frozen=True)
class LatencyPrior:
    probs: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.probs) != len(LAGS):
            raise ValueError(
                f"expected {len(LAGS)} probabilities, got {len(self.probs)}"
            )
        if any(p < 0.0 for p in self.probs):
            raise ValueError(f"negative probability in {self.probs}")
        total = sum(self.probs)
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"probabilities sum to {total}, not 1")

    @classmethod
    def point(cls, lag: int) -> "LatencyPrior":
        if lag not in LAGS:
            raise ValueError(f"{lag} is not one of {LAGS}")
        return cls(tuple(1.0 if v == lag else 0.0 for v in LAGS))

    @classmethod
    def uniform(cls) -> "LatencyPrior":
        return cls(tuple(1.0 / len(LAGS) for _ in LAGS))

    @property
    def argmax(self) -> int:
        return LAGS[max(range(len(LAGS)), key=lambda i: self.probs[i])]

    @property
    def entropy_bits(self) -> float:
        return float(-sum(p * math.log2(p) for p in self.probs if p > 0.0))

    @property
    def mean(self) -> float:
        return float(sum(p * v for p, v in zip(self.probs, LAGS)))

    @property
    def mean_lag(self) -> float:
        return self.mean

    @property
    def support(self) -> tuple[int, ...]:
        return tuple(v for v, p in zip(LAGS, self.probs) if p > 0.0)

    @property
    def max_lag(self) -> int:
        return int(max(self.support))

    def mass(self, lag: int) -> float:
        return float(self.probs[LAGS.index(lag)])

    def is_point_at(self, lag: int, tol: float = 1e-9) -> bool:
        return abs(self.mass(lag) - 1.0) <= tol

    def sample(
        self, n: int, generator: torch.Generator | None = None, device="cpu"
    ) -> torch.Tensor:
        w = torch.tensor(self.probs, dtype=torch.float64)
        idx = torch.multinomial(w, n, replacement=True, generator=generator)
        return torch.tensor(LAGS)[idx].to(device)

    def to_json(self) -> dict:
        return {
            "lags": list(LAGS),
            "unit": "control steps",
            "probs": list(self.probs),
            "argmax": self.argmax,
            "mean": self.mean,
            "mean_lag_steps": self.mean,
            "mean_lag_ms": self.mean * STEP_MS,
        }


P_SOURCE = LatencyPrior.point(0)


class LatencyScene:
    def __init__(self, cfg, env) -> None:
        from melt.tasks.pick_place import mdp as pick_mdp

        self._inner = pick_mdp.CameraScene(cfg, env)
        probs = tuple(float(x) for x in cfg.params["latency_probs"])
        self._prior = LatencyPrior(probs)
        self._env = env
        self._gen = torch.Generator().manual_seed(
            int(cfg.params.get("latency_seed", 0)) ^ 0x1A7E
        )
        self._lags = self._prior.sample(env.num_envs, self._gen, "cpu").to(env.device)
        self._buffer = None

    def _find_buffer(self):
        om = getattr(self._env, "observation_manager", None)
        if om is None:
            return None
        buffers = getattr(om, "_group_obs_term_delay_buffer", None)
        if not buffers:
            return None
        for group, cfgs in om._group_obs_term_cfgs.items():
            for name, cfg in zip(om._group_obs_term_names[group], cfgs):
                if cfg.func is self:
                    return buffers.get(group, {}).get(name)
        return None

    def __call__(self, env, *args, **kwargs) -> torch.Tensor:
        kwargs.pop("latency_probs", None)
        kwargs.pop("latency_seed", None)
        obs = self._inner(env, *args, **kwargs)
        if self._buffer is None:
            self._buffer = self._find_buffer()
        if self._buffer is not None:
            self._buffer.set_lags(self._lags)
        return obs

    def reset(self, env_ids=None) -> None:
        inner_reset = getattr(self._inner, "reset", None)
        if callable(inner_reset):
            inner_reset(env_ids)
        if env_ids is None:
            idx = slice(None)
            n = self._env.num_envs
        else:
            idx = env_ids
            n = len(env_ids)
        if n:
            self._lags[idx] = self._prior.sample(n, self._gen, "cpu").to(
                self._lags.device
            )

    @property
    def lags(self) -> torch.Tensor:
        return self._lags


def apply_latency_prior(env_cfg, prior: LatencyPrior, seed: int = 0) -> dict:
    if prior.is_point_at(0):
        return {}
    grp = env_cfg.observations.get("camera")
    if grp is None:
        raise ValueError("observation latency requested on a task with no camera")
    term = grp.terms["scene"]
    params = dict(term.params)
    params["latency_probs"] = prior.probs
    params["latency_seed"] = seed
    grp.terms["scene"] = dataclasses.replace(
        term,
        func=LatencyScene,
        params=params,
        delay_min_lag=0,
        delay_max_lag=prior.max_lag,
        delay_per_env=True,
        delay_hold_prob=1.0,
        delay_update_period=0,
    )
    return {"latency_prior": prior.to_json(), "latency_seed": seed}


def add_latency_args(parser) -> None:
    parser.add_argument(
        "--latency-probs",
        default=None,
        help="comma-separated categorical over lags 0..4, e.g. '0,0,0,1,0'",
    )
    parser.add_argument(
        "--latency-lag",
        type=int,
        default=None,
        help="shorthand for a point mass at this lag",
    )
    parser.add_argument("--latency-seed", type=int, default=0)


def prior_from_args(args) -> LatencyPrior:
    if getattr(args, "latency_probs", None):
        raw = [float(x) for x in args.latency_probs.split(",")]
        total = sum(raw)
        if total <= 0:
            raise ValueError("--latency-probs sums to zero")
        return LatencyPrior(tuple(x / total for x in raw))
    if getattr(args, "latency_lag", None) is not None:
        return LatencyPrior.point(int(args.latency_lag))
    return P_SOURCE
