# ageing-cohort

In silico cohort study re-implementing Pio-Lopez, Hartl & Levin (2025). README covers the study
design; `reports/results.md` is generated, never hand-edited.

## Commands

- `make test` · `make analysis` (seconds) · `make evolve` (~4 min) · `make cohort` (~5 min).
  Evolve and cohort default to `--workers 28`; pass `--workers $(nproc)` elsewhere.
- Reruns are deterministic: every organism's RNG is seeded from its index, so `make cohort`
  regenerates `data/` byte for byte and `make analysis` regenerates `results.md` and every figure
  without a diff. CI fails if `results.md` drifts, so commit regenerated reports with the code
  change that caused them.
- `make analysis` needs `data/cohort.csv`, `data/trajectories.csv` and `data/maps.npz`, all
  committed. Rerunning `evolve` changes the genomes, and then every downstream number.

## Decisions that look wrong but were forced by the model

- **Organ weight 4 (`nca.ORGAN_WEIGHT`) and a target prepattern seeded into the structural genes
  (`evolve.py --prepattern`).** With unweighted fitness and a zero
  initial state, CMA-ES always converges on the featureless-face attractor (no eyes, no mouth).
- **Damage ramps over the first half of life, then holds.** No lineage ages spontaneously, and
  the paper's full-life ramps cause almost no organ loss before follow-up ends.
- **Rejuvenation arms run on the misdifferentiation-noise background** and are compared with that
  arm, not with control, because control organisms never lose organs.
- **Information measures are per cell over time, never pooled across cells.** Pooling gives a
  static tissue positive active information storage. Plug-in estimates are biased on short
  windows, so compare only equal-length windows.
- **Genetic damage hits the 244 functional genes only**, not the 1024 structural genes.

The non-replication of spontaneous ageing is the main finding, not a bug to fix.

## Conventions

- Australian English in prose. Keep the cited paper title and old `data/*.log` files as they are
  ("Aging"), and library API names in US spelling (`color=`).
- Every report section names the Monash MHDA unit it demonstrates; keep the README table in step.
- Commits carry the Claude co-author trailer. Earlier history is trailer-free; don't rewrite it.
- Remote stays on HTTPS (no SSH keys in WSL).
- `data/trajectories.csv` is 28 MB. If the repo grows much further, trim it before adding more.
