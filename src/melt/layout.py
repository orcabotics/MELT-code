from __future__ import annotations

import math

WORKSPACE_YAW_RAD = math.pi / 2.0


def rotate_xy(xy: tuple[float, float]) -> tuple[float, float]:
    x, y = xy
    c, s = math.cos(WORKSPACE_YAW_RAD), math.sin(WORKSPACE_YAW_RAD)
    return (c * x - s * y, s * x + c * y)


def rotate_angle_range(angles: tuple[float, float]) -> tuple[float, float]:
    return tuple(a + WORKSPACE_YAW_RAD for a in angles)


def rotate_aabb_xy(
    bounds: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    (xlo, xhi), (ylo, yhi) = bounds
    corners = tuple(rotate_xy((x, y)) for x in (xlo, xhi) for y in (ylo, yhi))
    xs, ys = zip(*corners, strict=True)
    return ((min(xs), max(xs)), (min(ys), max(ys)))


def rotate_half_extents(half: tuple[float, float]) -> tuple[float, float]:
    hx, hy = half
    c, s = abs(math.cos(WORKSPACE_YAW_RAD)), abs(math.sin(WORKSPACE_YAW_RAD))
    return (c * hx + s * hy, s * hx + c * hy)
