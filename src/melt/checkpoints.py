from __future__ import annotations

from pathlib import Path

import torch


def as_actor_checkpoint(source: str | Path, dest: str | Path) -> str:
    loaded = torch.load(source, map_location="cpu", weights_only=False)
    if "student_state_dict" not in loaded:
        if "actor_state_dict" not in loaded:
            raise ValueError(
                f"{source} holds neither a student nor an actor; keys are "
                f"{sorted(loaded)}."
            )
        return str(source)
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "actor_state_dict": loaded["student_state_dict"],
            "iter": loaded.get("iter", 0),
            "infos": loaded.get("infos"),
        },
        dest,
    )
    return str(dest)
