"""Generate the in silico cohort.

Each organism is one trained NCA run for a full lifespan under one study arm.
We record, per step, the organ scores and whole-body fitness, and derive
time-to-event outcomes (first step at which an organ score falls below the
loss threshold). Information-dynamic biomarkers are computed on early-life
windows so they can be tested as predictors of later organ loss.

Arms
  control      : the paper's baseline. Noise fixed at 0.125, nothing else changes.
  noise        : misdifferentiation. Noise rises linearly 0 -> 1 over the first half of life, then holds.
  competency   : probability an action is applied falls 1 -> 0 over the first half of life, then holds.
  gapjunction  : open neighbour links fall 1 -> 0 over the first half of life; closures are permanent.
  genetic      : Gaussian drift, sd 0.01 per step, on all network parameters.
  rejuv_organ  : damage background + reset whole organ when its score < 0.6.
  rejuv_cells  : damage background + reset only wrongly expressed organ cells.
  rejuv_border : damage background + reset wrongly expressed cells of organ and its border.

Rejuvenation arms run on top of a damage background (REJUV_BACKGROUND), because none of the
evolved lineages loses organs spontaneously; their comparator is that damage arm.

Lineages
  homeostatic  : evolved from a weak prepattern; had to evolve active maintenance.
  direct       : evolved from a strong prepattern; development succeeds without maintenance.
  naive        : evolved from a strong prepattern in a noise-free embryo; never saw noise before adult life.

Usage:  uv run python -m ageing_cohort.cohort --n 60 --lifespan 1000
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from .infodyn import active_information_storage, spatial_entropy, transfer_entropy
from .nca import (DEFAULT_NOISE, DEV_STEPS, GRID, N_FUNCTIONAL, N_PARAMS, ORGAN_BOUNDARIES, ORGAN_MASKS, TARGET, NCA)

DATA = Path(__file__).resolve().parents[2] / "data"
LOSS_THRESHOLD = 0.5
REJUV_THRESHOLD = 0.6
REJUV_REFRACTORY = 25
REJUV_BACKGROUND = "noise"
RAMP_FRACTION = 0.5     # damage schedules ramp linearly over this fraction of the lifespan, then hold at maximum
BIOMARKER_WINDOW = (DEV_STEPS, 150)     # early-life window for AIS/TE biomarkers
ARMS = ["control", "noise", "competency", "gapjunction", "genetic", "rejuv_organ", "rejuv_cells", "rejuv_border"]
LINEAGES = ["homeostatic", "direct", "naive"]


def run_lifespan(theta: np.ndarray, arm: str, seed: int, lifespan: int, lineage: str = "homeostatic",
                 background: str = REJUV_BACKGROUND) -> dict:
    rng = np.random.default_rng(seed)
    damage = background if arm.startswith("rejuv") else arm
    org = NCA(theta.copy(), rng)
    base_theta = theta.copy()
    L = lifespan
    types_hist = np.zeros((L + 1, GRID * GRID), dtype=np.int8)
    scores = {k: np.zeros(L + 1) for k in ORGAN_MASKS}
    correct = np.zeros(L + 1, dtype=np.int64)
    interventions = {k: 0 for k in ORGAN_MASKS}
    last_intervention = {k: -10**9 for k in ORGAN_MASKS}
    ATLAS_T = L // 2
    atlas = None

    def record(t):
        types_hist[t] = org.types().ravel()
        for k, v in org.organ_scores().items():
            scores[k][t] = v
        correct[t] = org.correct()

    record(0)
    for t in range(1, L + 1):
        frac = min(1.0, t / (RAMP_FRACTION * L))
        competency = 1.0
        if damage == "noise":
            org.noise = frac * 1.0
        elif damage == "competency":
            competency = 1.0 - frac
        elif damage == "gapjunction":
            org.close_gap_junctions(1.0 - frac)
        elif damage == "genetic":
            delta = np.zeros(N_PARAMS); delta[:N_FUNCTIONAL] = rng.normal(0.0, 0.01, size=N_FUNCTIONAL)
            org.set_theta(org.theta + delta)
        org.step(competency=competency)

        if arm.startswith("rejuv") and t > DEV_STEPS:
            sc = org.organ_scores()
            ty = org.types()
            for k, mask in ORGAN_MASKS.items():
                if sc[k] < REJUV_THRESHOLD and t - last_intervention[k] >= REJUV_REFRACTORY:
                    if arm == "rejuv_organ":
                        reset = mask
                    elif arm == "rejuv_cells":
                        reset = mask & (ty != TARGET)
                    else:
                        reset = (mask | ORGAN_BOUNDARIES[k]) & (ty != TARGET)
                    org.reset_cells(reset)
                    interventions[k] += 1
                    last_intervention[k] = t
        record(t)
        if t == ATLAS_T:
            # continuous "expression profile" of every cell at mid-life: 4 state channels + 8 hidden units
            atlas = np.concatenate([org.state, org.hidden], axis=1).astype(np.float32)

    # time-to-event outcomes ------------------------------------------------
    row = {"lineage": lineage, "arm": arm, "background": damage, "seed": seed, "lifespan": L, "fitness_end": int(correct[L]),
           "fitness_dev": int(correct[DEV_STEPS]), "fitness_mean_adult": float(correct[DEV_STEPS:].mean())}
    for k in ORGAN_MASKS:
        lost = np.flatnonzero(scores[k][DEV_STEPS:] < LOSS_THRESHOLD)
        if len(lost):
            row[f"{k}_time"] = int(lost[0] + DEV_STEPS)
            row[f"{k}_event"] = 1
        else:
            row[f"{k}_time"] = L
            row[f"{k}_event"] = 0
        row[f"{k}_interventions"] = interventions[k]
    # early-life biomarkers --------------------------------------------------
    a, b = BIOMARKER_WINDOW
    win = types_hist[a:b].astype(np.int64)
    ais_mean, ais_map = active_information_storage(win)
    te_mean, te_map = transfer_entropy(win)
    row["ais_early"] = ais_mean
    row["te_early"] = te_mean
    for k, mask in ORGAN_MASKS.items():
        row[f"ais_early_{k}"] = float(ais_map[mask].mean())
        row[f"te_early_{k}"] = float(np.nanmean(te_map[mask]))
    row["se_end"] = spatial_entropy(types_hist[L].astype(np.int64))
    row["se_dev"] = spatial_entropy(types_hist[DEV_STEPS].astype(np.int64))

    # per-step trajectory (thinned) for plotting ---------------------------
    traj = pd.DataFrame({"lineage": lineage, "arm": arm, "seed": seed, "t": np.arange(0, L + 1, 5),
                         "fitness": correct[::5],
                         **{f"{k}_score": scores[k][::5] for k in ORGAN_MASKS},
                         "se": [spatial_entropy(types_hist[t].astype(np.int64)) for t in range(0, L + 1, 5)]})
    # snapshots for the figure gallery
    snaps = {t: types_hist[t].reshape(GRID, GRID).copy() for t in (0, DEV_STEPS, L // 4, L // 2, 3 * L // 4, L)}
    # late AIS map for the "memory after loss" analysis (control arm only is used)
    late = types_hist[max(DEV_STEPS, L - 300):L + 1].astype(np.int64)
    _, ais_late_map = active_information_storage(late)
    return {"row": row, "traj": traj, "snaps": snaps, "ais_late": ais_late_map,
            "ais_early_map": ais_map, "scores": scores, "atlas": atlas}


def _job(args):
    theta, arm, seed, L, lineage, background = args
    return run_lifespan(theta, arm, seed, L, lineage, background)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="organisms per arm")
    ap.add_argument("--lifespan", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--arms", nargs="*", default=ARMS)
    ap.add_argument("--lineages", nargs="*", default=LINEAGES)
    ap.add_argument("--rejuv-background", default=REJUV_BACKGROUND, choices=["noise", "competency", "gapjunction", "genetic"])
    args = ap.parse_args()
    jobs = []
    for li, lineage in enumerate(args.lineages):
        theta = np.load(DATA / f"genome_{lineage}.npy")
        jobs += [(theta, arm, 1000 + 10000 * li + i, args.lifespan, lineage, args.rejuv_background) for arm in args.arms for i in range(args.n)]
    with Pool(args.workers) as pool:
        results = pool.map(_job, jobs, chunksize=2)
    rows = pd.DataFrame([r["row"] for r in results])
    traj = pd.concat([r["traj"] for r in results], ignore_index=True)
    rows.to_csv(DATA / "cohort.csv", index=False)
    traj.to_csv(DATA / "trajectories.csv", index=False)
    np.savez_compressed(DATA / "maps.npz",
                        lineages=np.array([r["row"]["lineage"] for r in results]),
                        arms=np.array([r["row"]["arm"] for r in results]),
                        seeds=np.array([r["row"]["seed"] for r in results]),
                        ais_late=np.stack([r["ais_late"] for r in results]),
                        ais_early=np.stack([r["ais_early_map"] for r in results]),
                        snaps_t=np.array(sorted(results[0]["snaps"])),
                        snaps=np.stack([np.stack([r["snaps"][t] for t in sorted(r["snaps"])]) for r in results]),
                        atlas=np.stack([r["atlas"] for r in results]),
                        left_eye_scores=np.stack([r["scores"]["left_eye"] for r in results]),
                        right_eye_scores=np.stack([r["scores"]["right_eye"] for r in results]))
    print(rows.groupby(["lineage", "arm"])[["fitness_end", "left_eye_event", "right_eye_event", "mouth_event"]].mean().round(2))
    print("saved", DATA / "cohort.csv", len(rows), "organisms")


if __name__ == "__main__":
    main()
