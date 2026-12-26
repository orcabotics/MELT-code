from __future__ import annotations

import dataclasses

import torch
import torch.nn.functional as F

SIGMA_STATIC_PER_M = 0.0078
SIGMA_TEMPORAL_PER_M = 0.0106
CORR_LEN_NATIVE_PX = 8.5
NATIVE_F_PX_PER_RAD = 430.8
EDGE_P_FLAT = 0.97
EDGE_G50_PER_RAD = 29.4
EDGE_EXP = 0.99
SHADOW_MRAD = 5.8
TEXTURE_PENALTY = (1.0, 2.1)
SURFACE_FILL = (0.88, 0.995)
BIAS_SCALE = -0.013
BIAS_OFFSET_M = -0.005
BIAS_SCALE_JITTER = 0.02
BIAS_OFFSET_JITTER_M = 0.008


@dataclasses.dataclass
class DepthNoiseCfg:
    strength: float = 1.0
    sigma_static_per_m: float = SIGMA_STATIC_PER_M
    sigma_temporal_per_m: float = SIGMA_TEMPORAL_PER_M
    corr_len_native_px: float = CORR_LEN_NATIVE_PX
    native_f_px_per_rad: float = NATIVE_F_PX_PER_RAD
    edge_g50_per_rad: float = EDGE_G50_PER_RAD
    edge_exp: float = EDGE_EXP
    texture_penalty: tuple[float, float] = TEXTURE_PENALTY
    surface_fill: tuple[float, float] = SURFACE_FILL
    bias_scale: float = BIAS_SCALE
    bias_offset_m: float = BIAS_OFFSET_M
    bias_scale_jitter: float = BIAS_SCALE_JITTER
    bias_offset_jitter_m: float = BIAS_OFFSET_JITTER_M
    shadow_mrad: float = SHADOW_MRAD
    stereo_baseline_m: float = 0.0
    stereo_focal_px: float = 0.0
    disparity_subpixel_levels: int = 0


class DepthCorruption:
    def __init__(
        self,
        num_envs: int,
        height: int,
        width: int,
        f_px_per_rad: float,
        device: torch.device | str,
        cfg: DepthNoiseCfg | None = None,
    ) -> None:
        self.cfg = cfg or DepthNoiseCfg()
        self.num_envs = num_envs
        self.height, self.width = height, width
        self.device = torch.device(device)
        self.f_px_per_rad = float(f_px_per_rad)
        self.corr_px = max(
            1.0,
            self.cfg.corr_len_native_px
            * self.f_px_per_rad
            / self.cfg.native_f_px_per_rad,
        )
        self._lo_h = max(2, int(round(height / self.corr_px)))
        self._lo_w = max(2, int(round(width / self.corr_px)))
        self.shadow_px = int(round(self.cfg.shadow_mrad * 1e-3 * self.f_px_per_rad))
        with torch.no_grad():
            probe = self._smooth(
                torch.randn(8, 1, self._lo_h, self._lo_w, device=self.device)
            )
            self._gain = float(1.0 / probe.std().clamp_min(1e-6))
        self.static_field = torch.zeros(
            num_envs, 1, self._lo_h, self._lo_w, device=self.device
        )
        self.texture = torch.ones(num_envs, 1, 1, 1, device=self.device)
        self.fill = torch.ones(num_envs, 1, 1, 1, device=self.device)
        self.bias_scale = torch.zeros(num_envs, 1, 1, 1, device=self.device)
        self.bias_offset = torch.zeros(num_envs, 1, 1, 1, device=self.device)
        self.reset(None)

    def _smooth(self, lo: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            lo, size=(self.height, self.width), mode="bilinear", align_corners=False
        )

    def reset(self, env_ids: torch.Tensor | slice | None) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            idx = torch.arange(self.num_envs, device=self.device)
        else:
            idx = env_ids.to(self.device)
        n = int(idx.numel())
        if n == 0:
            return
        c = self.cfg
        self.static_field[idx] = torch.randn(
            n, 1, self._lo_h, self._lo_w, device=self.device
        )

        def _u(lo: float, hi: float) -> torch.Tensor:
            return lo + (hi - lo) * torch.rand(n, 1, 1, 1, device=self.device)

        self.texture[idx] = _u(*c.texture_penalty)
        self.fill[idx] = _u(*c.surface_fill)
        self.bias_scale[idx] = c.bias_scale + _u(-1.0, 1.0) * c.bias_scale_jitter
        self.bias_offset[idx] = c.bias_offset_m + _u(-1.0, 1.0) * c.bias_offset_jitter_m

    def relative_gradient(self, depth: torch.Tensor) -> torch.Tensor:
        d = F.pad(depth, (1, 1, 1, 1), mode="replicate")
        gx = d[..., 1:-1, 2:] - d[..., 1:-1, :-2]
        gy = d[..., 2:, 1:-1] - d[..., :-2, 1:-1]
        return (
            torch.sqrt(gx * gx + gy * gy)
            * (0.5 * self.f_px_per_rad)
            / depth.clamp_min(1e-3)
        )

    def __call__(
        self,
        depth: torch.Tensor,
        generator: torch.Generator | None = None,
        featureless: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        if c.strength <= 0.0:
            return depth, torch.ones_like(depth, dtype=torch.bool)
        b = depth.shape[0]
        fresh = torch.randn(
            b,
            2,
            self._lo_h,
            self._lo_w,
            device=depth.device,
            dtype=depth.dtype,
            generator=generator,
        )
        fields = (
            self._smooth(
                torch.cat([self.static_field[:b].to(depth.dtype), fresh], dim=1)
            )
            * self._gain
        )
        static, temporal, w = fields[:, 0:1], fields[:, 1:2], fields[:, 2:3]
        if featureless is None:
            texture, fill = self.texture[:b], self.fill[:b]
        else:
            q = featureless.to(depth.dtype).clamp(0.0, 1.0)
            texture = 1.0 + (self.texture[:b] - 1.0) * q
            fill = c.surface_fill[1] + (self.fill[:b] - c.surface_fill[1]) * q
        scale = (c.strength * texture) * depth * depth
        out = depth + scale * (
            static * c.sigma_static_per_m + temporal * c.sigma_temporal_per_m
        )
        out = out * (1.0 + self.bias_scale[:b]) + self.bias_offset[:b]
        if (
            c.disparity_subpixel_levels > 0
            and c.stereo_baseline_m > 0.0
            and c.stereo_focal_px > 0.0
        ):
            fb = c.stereo_focal_px * c.stereo_baseline_m
            levels = float(c.disparity_subpixel_levels)
            disparity = fb / out.clamp_min(1.0e-4)
            disparity = torch.round(disparity * levels) / levels
            out = fb / disparity.clamp_min(1.0 / levels)
        g = self.relative_gradient(depth)
        if self.shadow_px > 0:
            k = 2 * self.shadow_px + 1
            g = F.max_pool2d(g, k, 1, self.shadow_px)
        p = fill / (1.0 + (g / c.edge_g50_per_rad).pow(c.edge_exp))
        u = 0.5 * (1.0 + torch.erf(w * 0.70710678118654752))
        return out, u < p
