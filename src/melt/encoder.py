"""MELT. Shared FPS centers, capped metric neighborhoods and geometry-conditioned fusion."""

import torch
from torch import nn


def _mlp(dims: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers += [nn.Linear(dims[i], dims[i + 1]), nn.LayerNorm(dims[i + 1]), nn.ELU()]
    return nn.Sequential(*layers)


def masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    y = torch.where(mask.unsqueeze(-1), x, torch.full_like(x, -1.0e30)).amax(dim=1)
    any_ = mask.any(dim=1, keepdim=True)
    return torch.where(any_, y, torch.zeros_like(y))


def gather(x, index):
    batch = torch.arange(x.shape[0], device=x.device)
    return x[batch.reshape(-1, *([1] * (index.ndim - 1))), index]


@torch.no_grad()
def fps(xyz, valid, count):
    b, n, _ = xyz.shape
    remaining = valid.clone()
    dist = xyz.new_full((b, n), float("inf"))
    selected, masks = [], []
    ar = torch.arange(b, device=xyz.device)
    for _ in range(count):
        idx = dist.masked_fill(~remaining, -1).argmax(-1)
        ok = remaining.any(-1)
        selected.append(idx)
        masks.append(ok)
        remaining[ar, idx] = False
        delta = (xyz - xyz[ar, idx, None]).square().sum(-1)
        dist = torch.minimum(dist, delta)
    return torch.stack(selected, 1), torch.stack(masks, 1)


def neighborhoods(xyz, features, valid, centers_n, k, radius=None):
    with torch.no_grad():
        ci, cm = fps(xyz, valid, centers_n)
        centers = gather(xyz, ci)
        d = torch.cdist(centers, xyz).masked_fill(~valid[:, None], float("inf"))
        dv, ni = d.topk(min(k, xyz.shape[1]), dim=-1, largest=False)
        nm = torch.isfinite(dv) & cm[..., None]
        if radius is not None:
            nm &= dv <= radius
    local = gather(xyz, ni) - centers[:, :, None]
    if features is not None:
        local = torch.cat((local, gather(features, ni)), -1)
    return centers, local, nm, cm


def pool_neighbors(x, mask):
    out = x.masked_fill(~mask[..., None], -1e30).amax(-2)
    return torch.where(mask.any(-1)[..., None], out, torch.zeros_like(out))


class PatchEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = _mlp((6, 64, 128))
        self.centre = nn.Linear(3, 128)
        layer = nn.TransformerEncoderLayer(
            128,
            4,
            256,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(128)
        self.head = nn.Linear(256, 256)


RADII = (0.02, 0.05, 0.10)
CAPS = (8, 24, 64)
CONTEXT_INDICES = (0, 1, 2, 3, 4, 5, 6, 7, 25)


class MELT(PatchEmbedding):
    def __init__(self, conditioned, context_dim):
        super().__init__()
        self.conditioned = bool(conditioned)
        self.router = nn.Sequential(
            nn.Linear(128 + 3 + 2, 32), nn.ELU(), nn.Linear(32, 1)
        )
        self.scale_key = nn.Linear(128, 32, bias=False)
        self.context_query = nn.Linear(context_dim, 32, bias=False)
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        nn.init.zeros_(self.context_query.weight)

    def scale_features(self, x):
        valid = x[..., 3] > 0.5
        centers, local, nm, cm = neighborhoods(x[..., :3], x[..., 4:7], valid, 32, 64)
        point_features = self.patch(local)
        distance = local[..., :3].norm(dim=-1)
        ranks = torch.arange(64, device=x.device)
        features = []
        occupancy = []
        for radius, cap in zip(RADII, CAPS):
            mask = nm & (distance <= radius) & (ranks < cap)
            features.append(pool_neighbors(point_features, mask))
            occupancy.append(mask.sum(-1).to(x.dtype) / cap)
        return centers, torch.stack(features, 2), torch.stack(occupancy, 2), cm

    def forward(self, x, context):
        centers, features, occupancy, cm = self.scale_features(x)
        assert not self.conditioned
        # Keep the checkpoint layout while making scale scores independent of robot state.
        context = context * 0.0
        b, g, s, _ = features.shape
        radii = x.new_tensor(RADII).view(1, 1, 3, 1).expand(b, g, -1, -1)
        score = self.router(
            torch.cat(
                (
                    features,
                    centers[:, :, None, :].expand(-1, -1, 3, -1),
                    occupancy[..., None],
                    radii,
                ),
                -1,
            )
        ).squeeze(-1)
        query = self.context_query(context)[:, None, None, :]
        score = score + (self.scale_key(features) * query).sum(-1) / (32.0**0.5)
        weights = score.softmax(-1)
        tokens = (features * weights[..., None]).sum(2) + self.centre(centers)
        safe = cm.clone()
        safe[:, 0] = True
        tokens = self.norm(self.transformer(tokens, src_key_padding_mask=~safe))
        mean = (tokens * cm[..., None]).sum(1) / cm.sum(1, keepdim=True).clamp_min(1)
        out = self.head(torch.cat((mean, masked_max(tokens, cm)), -1))
        return out * cm.any(-1, keepdim=True)


def build(spec, shape):
    assert tuple(shape) == (512, 7)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(spec["init_seed"]))
        return MELT(spec["conditioned"], len(spec["context_indices"]))
