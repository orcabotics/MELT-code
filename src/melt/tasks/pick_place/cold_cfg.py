from __future__ import annotations

from mjlab.managers.curriculum_manager import CurriculumTermCfg

from melt.tasks.pick_place import cold_curriculum
from melt.tasks.pick_place.robust_cfg import make_robust_env_cfg


def make_cold_env_cfg(
    *, sight: bool = True, play: bool = False, approach: bool = False
):
    cfg = make_robust_env_cfg(play=play, vision=False, wrist=False)
    cfg.rewards.pop("top_down_grasp", None)
    if approach:
        raise ValueError("MELT trains without auxiliary approach terms")
    if play:
        return cfg
    cfg.curriculum = {
        "cold_start": CurriculumTermCfg(
            func=cold_curriculum.cold_start_curriculum,
            params={"sight": bool(sight), "approach": bool(approach)},
        )
    }
    for name, w in cold_curriculum.schedule(sight, approach=approach)["stages"][0][
        "weights"
    ].items():
        if name in cfg.rewards:
            cfg.rewards[name].weight = float(w)
    return cfg
