"""Neuroevolution of the NCA with CMA-ES.

Selection sees only the phenotype at the end of the 35-step developmental
window, exactly as in the paper. Nothing after step 35 is ever scored, which
is the premise the aging experiments then test.

Usage:  uv run python -m aging_cohort.evolve --gens 600 --pop 64
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import cma
import numpy as np

from .nca import MAX_FITNESS, N_PARAMS, fitness

OUT = Path(__file__).resolve().parents[2] / "data"


def _neg_fitness(theta):
    return -fitness(np.asarray(theta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=600)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    es = cma.CMAEvolutionStrategy(np.zeros(N_PARAMS), args.sigma,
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
                np.save(OUT / "genome.npy", best[1])
            log.append({"gen": g, "best": gen_best, "mean": float(-np.mean(F)), "elapsed": time.time() - t0})
            if g % 20 == 0 or g == args.gens - 1:
                print(f"gen {g:4d}  best {gen_best:7.1f}  mean {-np.mean(F):7.1f}  "
                      f"all-time {best[0]:7.1f}/{MAX_FITNESS:.0f}  {time.time()-t0:6.0f}s", flush=True)
            if best[0] >= MAX_FITNESS + 0.5 * 10:   # perfect and held for >=10 steps
                print("target reached and held; stopping early")
                break
    (OUT / "evolve_log.json").write_text(json.dumps(log))
    print("saved", OUT / "genome.npy", "best fitness", best[0])


if __name__ == "__main__":
    main()
