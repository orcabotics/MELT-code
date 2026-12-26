"""Verify the archived results or evaluate every model in a suite."""

import argparse
import csv
import hashlib
import json
import statistics as stats
import subprocess
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAIN = (104, 105, 106)
SCENE = (101, 202, 303)
# SR@4s (percent), sample SD, Qsim, sample SD.
TARGET = {
    "main": {"xyz": (97.15, 0.35, 27.75, 0.59), "xyzrgb": (97.09, 0.28, 28.0, 1.14)},
    "interventions": {
        "distilled": (95.55, 0.98, 23.73, 2.16),
        "policy": (97.12, 0.28, 27.51, 0.77),
        "zero": (7.71, 1.53, 0.14, 0.05),
        "wrong": (5.07, 1.15, 0.20, 0.06),
    },
    "appearance": {
        "xyz/nominal": (97.11, 0.31, 27.88, 0.67),
        "xyz/shift": (97.14, 0.32, 27.66, 0.78),
        "xyzrgb/nominal": (97.01, 0.39, 27.81, 1.25),
        "xyzrgb/shift": (96.80, 0.52, 27.12, 1.65),
    },
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hashes():
    directory = ROOT / "checkpoints"
    files = {"teacher.pt"} | {
        f"{i}/{s}/{k}.pt"
        for i, s, k in product(("xyz", "xyzrgb"), TRAIN, ("distilled", "policy"))
    }
    checks = {}
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        require(name in files and name not in checks, name)
        require(
            hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest,
            "Checksum mismatch for " + name,
        )
        checks[name] = digest
    require(set(checks) == files, "Incomplete checkpoint manifest")
    print("Verified all 13 checkpoints.")
    return checks


def combine(suite, rows, archived):
    groups = defaultdict(dict)
    for r in rows:
        key = r.get("input") if suite == "main" else r["condition"]
        if suite == "appearance":
            key = r["input"] + "/" + key
        s = int(r["training_seed"])
        if archived and suite == "interventions":
            e = None
            pair = 100 * float(r["success_fraction"]), float(r["placements_per_minute"])
        else:
            e = int(r["evaluation_seed"])
            ok, n, placed, seconds = map(
                float, (r["within_budget"], r["scored"], r["placed"], r["arm_seconds"])
            )
            require(
                0 <= ok <= placed <= n and n > 0 and abs(seconds - 12288) < 1e-5,
                "Invalid counts",
            )
            pair = 100 * ok / n, 60 * placed / seconds
        require((s, e) not in groups[key], "Duplicate rollout")
        groups[key][s, e] = pair
    require(groups.keys() == TARGET[suite].keys(), "Missing or extra conditions")
    print("\n", suite, "(recorded)" if archived else "(new GPU evaluations)")
    print(f"{'Input or condition':20}  SR@4s (%)       Qsim            ΔSR (pp)    ΔQ")
    report = {}
    for name, ref in TARGET[suite].items():
        scenes = (None,) if archived and suite == "interventions" else SCENE
        data = groups[name]
        require(set(data) == set(product(TRAIN, scenes)), "Incomplete seed matrix")
        values = []
        for j in (0, 1):
            per_seed = [stats.mean(data[s, e][j] for e in scenes) for s in TRAIN]
            values.extend([stats.mean(per_seed), stats.stdev(per_seed)])
        sr, sd, q, qd = values
        print(
            f"{name:20} {sr:6.2f} ± {sd:4.2f}   {q:6.2f} ± {qd:4.2f}    {round(sr, 2) - ref[0]:+.2f}      {round(q, 2) - ref[2]:+.2f}"
        )
        if archived:
            require(
                all(round(x, 2) == y for x, y in zip(values, ref)),
                f"{name} mismatch: {values} vs {ref}",
            )
        report[name] = dict(sr=sr, sr_sd=sd, q=q, q_sd=qd, reference=ref)
    return report


def replay(suite, out, checks):
    rows = []
    out = out / suite
    out.mkdir(exist_ok=True, parents=True)
    for label, s, e in product(TARGET[suite], TRAIN, SCENE):
        if suite == "main":
            mode, kind = label, "policy"
        if suite == "interventions":
            mode, kind = "xyz", label
        if suite == "appearance":
            mode, kind = label.split("/")
        condition = "policy" if kind == "nominal" else kind
        key = "distilled" if condition == "distilled" else "policy"
        path = out / f"{mode}_{kind}_{s}_{e}.json"
        if not path.exists():
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "run.py"),
                    "eval",
                    "--input",
                    mode,
                    "--seed",
                    str(s),
                    "--scene",
                    str(e),
                    "--condition",
                    condition,
                    "--out",
                    str(path),
                ],
                check=True,
            )
        r = json.loads(path.read_text())
        require(
            (
                r["input"],
                r["condition"],
                r["training_seed"],
                r["evaluation_seed"],
                r["steps"],
                r["checkpoint_sha256"],
            )
            == (mode, condition, s, e, 2400, checks[f"{mode}/{s}/{key}.pt"]),
            f"Unexpected result at {path}",
        )
        rows.append(dict(r, condition=kind))
    summary = combine(suite, rows, False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["verify", "evaluate"])
    p.add_argument("suite", nargs="?", choices=["all", *TARGET], default="all")
    p.add_argument("--out", default=ROOT / "runs/evaluation", type=Path)
    a = p.parse_args()
    checks = hashes()
    for suite in TARGET if a.suite == "all" else [a.suite]:
        if a.action == "verify":
            with open(ROOT / "results" / f"{suite}.csv") as f:
                combine(suite, csv.DictReader(f), True)
        else:
            replay(suite, a.out.resolve(), checks)


if __name__ == "__main__":
    main()
