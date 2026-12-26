"""Visual interventions with a fixed scene permutation per rollout."""

import torch


def derangement(count, seed, device):
    assert count >= 2
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(count, generator=generator)
    mapping = torch.empty_like(order)
    mapping[order] = order.roll(1)
    assert torch.equal(mapping.sort().values, torch.arange(count))
    assert bool((mapping != torch.arange(count)).all())
    return mapping.to(device)


class Audit:
    def __init__(self, condition):
        self.record = {"condition": condition}
        self.calls = 0
        self.hook = None

    def finish(self, steps):
        if self.record["condition"] in ("zero", "wrong"):
            assert self.calls >= steps
        if self.hook is not None:
            self.hook.remove()
        self.record["calls"] = self.calls


def prepare_intervention(actor, obs, seed, condition):
    assert condition in ("distilled", "policy", "zero", "wrong")
    audit = Audit(condition)
    if condition == "zero":

        def zero_feature(module, inputs, output):
            assert output.shape[-1] == 256
            zero = torch.zeros_like(output)
            if not audit.calls:
                assert torch.isfinite(output).all() and not torch.count_nonzero(zero)
                audit.record["feature_dim"] = 256
                audit.record["pre_zero_feature_max_abs"] = float(output.abs().max())
            audit.calls += 1
            return zero

        audit.hook = actor.encoders["camera"].register_forward_hook(zero_feature)
    if condition != "wrong":
        return lambda current: current, audit
    assert (
        tuple(obs["camera"].shape[1:]) == (512, 7) and obs["vision_meta"].shape[-1] == 3
    )
    perm_seed = 173811 + seed
    mapping = derangement(obs["camera"].shape[0], perm_seed, obs["camera"].device)
    audit.record.update(
        perm_seed=perm_seed,
        mapping=mapping.cpu().tolist(),
        exchanged_groups=["camera", "vision_meta"],
    )

    def exchange(current):
        out = current.clone(recurse=False)
        out["camera"] = current["camera"][mapping]
        out["vision_meta"] = current["vision_meta"][mapping]
        if not audit.calls:
            assert out["proprio"] is current["proprio"]
            assert torch.equal(out["camera"][0], current["camera"][mapping[0]])
            assert torch.equal(
                out["vision_meta"][0], current["vision_meta"][mapping[0]]
            )
        audit.calls += 1
        return out

    return exchange, audit
