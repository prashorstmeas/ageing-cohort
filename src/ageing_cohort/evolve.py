"""Neuroevolution of the NCA with CMA-ES.

Selection sees only the phenotype at the end of the 35-step developmental
window, exactly as in the paper. Nothing after step 35 is ever scored, which
is the premise the ageing experiments then test.

Two lineages are trained with identical selection and differ only in the amplitude of the
target prepattern seeded into the structural genes:
  homeostatic : --prepattern 1.5             (noise erases it within development; maintenance must evolve)
  direct      : --prepattern 3.0             (the encoded pattern survives development on its own)
  naive       : --prepattern 3.0 --noise 0   (selection in a noise-free embryo; adult life is noisy)

Usage:  uv run python -m ageing_cohort.evolve --lineage homeostatic --prepattern 1.5
        uv run python -m ageing_cohort.evolve --lineage direct --prepattern 3.0
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import cma
import numpy as np

from .nca import C, MAX_FITNESS, N_FUNCTIONAL, N_PARAMS, TARGET, fitness

OUT = Path(__file__).resolve().parents[2] / "data"


_NOISE = 0.125


def _neg_fitness(theta):
    return -fitness(np.asarray(theta), noise=_NOISE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=600)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--lineage", type=str, default="homeostatic")
    ap.add_argument("--noise", type=float, default=0.125, help="cell-state noise during selection")
    ap.add_argument("--prepattern", type=float, default=1.5,
                    help="amplitude of the target prepattern used to seed the structural genes (0 = none)")
    args = ap.parse_args()
    global _NOISE
    _NOISE = args.noise

    OUT.mkdir(exist_ok=True)
    # Seed the structural genes with a weak prepattern of the target (cf. the bioelectric prepattern
    # of the amphibian face). At amplitude 1.5, per-step noise of 0.125 erases it within the 35-step
    # developmental window unless the cells actively maintain it, so competence still has to evolve.
    x0 = np.zeros(N_PARAMS)
    init = np.zeros((TARGET.size, C)); init[np.arange(TARGET.size), TARGET.ravel()] = args.prepattern
    x0[N_FUNCTIONAL:] = init.ravel()
    es = cma.CMAEvolutionStrategy(x0, args.sigma,
                                  {"popsize": args.pop, "seed": args.seed, "verbose": -9})
    log = []
    best = (-np.inf, None)
    t0 = time.time()
    with Pool(args.workers) as pool:
        for g in range(args.gens):
            X = es.ask()
            F = pool.map(_neg_fitness, X)
            es.tell(X, F)
            gen_best = -min(F)
            i = int(np.argmin(F))
            if gen_best > best[0]:
                best = (gen_best, np.array(X[i]))
                np.save(OUT / f"genome_{args.lineage}.npy", best[1])
            log.append({"gen": g, "best": gen_best, "mean": float(-np.mean(F)), "elapsed": time.time() - t0})
            if g % 20 == 0 or g == args.gens - 1:
                print(f"gen {g:4d}  best {gen_best:7.1f}  mean {-np.mean(F):7.1f}  "
                      f"all-time {best[0]:7.1f}/{MAX_FITNESS:.0f}  {time.time()-t0:6.0f}s", flush=True)
            if best[0] >= MAX_FITNESS + 0.5 * 10:   # perfect and held for >=10 steps
                print("target reached and held; stopping early")
                break
    (OUT / f"evolve_{args.lineage}.json").write_text(json.dumps(log))
    print("saved", OUT / f"genome_{args.lineage}.npy", "best fitness", best[0])


if __name__ == "__main__":
    main()
