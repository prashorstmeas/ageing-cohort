# Ageing as loss of goal-directedness: an in silico cohort study

[![CI](https://github.com/prashorstmeas/ageing-cohort/actions/workflows/ci.yml/badge.svg)](https://github.com/prashorstmeas/ageing-cohort/actions/workflows/ci.yml)

**Author:** Prashorst (Eric) Meas

A reproducible re-implementation of the simulation in Pio-Lopez, Hartl & Levin (2025),
*Aging as a Loss of Goal-Directedness*, Advanced Science, [doi:10.1002/advs.202509872](https://doi.org/10.1002/advs.202509872),
analysed as a cohort study rather than as a demonstration.

The paper's claim is that a tissue that has reached its developmental target and has no
further goal degrades on its own, without damage. This project rebuilds the model, generates a
cohort of virtual organisms under randomised study arms, and asks whether the claims hold up
under proper epidemiological and statistical analysis: time-to-event outcomes, hazard ratios,
confounding, cross-validated prediction, and paired tests.

Results, tables and figures: [`reports/results.md`](reports/results.md).

## Headline results

1. **The paper's central claim does not replicate.** None of 180 control organisms from three
   independently evolved lineages lost an organ over 1500 steps. Selection on the step-35
   phenotype alone produced lifelong anatomical homeostasis.
2. **Damage drives organ loss.** Competency loss, gap-junction closure and misdifferentiation
   noise each raise the hazard of eye loss by roughly an order of magnitude in a lineage-stratified
   Cox model. Genetic drift is the mildest, as in the paper.
3. **Vulnerability depends on evolutionary history.** Gap-junction closure removes every eye in
   the homeostatic lineage and none in the other two. Genetic drift only bites the noise-naive lineage.
4. **Cell-reset rejuvenation helps only where the maintenance machinery is intact.** It prevents
   eye loss in the homeostatic lineage with a median of 14 interventions and does nothing in the
   noise-naive lineage.
5. **No pattern memory at lost organs.** Information storage at a vanished eye is not higher than
   over the rest of the face, so the paper's "memory of lost structures" is not supported here.
6. **A naive observational estimate of rejuvenation is wrong by a factor of five**, almost entirely
   through confounding by lineage. Adjustment recovers the null; randomisation recovers the truth.

![trajectories](reports/figures/trajectories.png)

## Study design

| | |
|---|---|
| Unit of observation | One virtual organism: a 16 x 16 neural cellular automaton (NCA) evolved to grow a smiley-face tissue in 35 steps |
| Lineages | Three, all selected only on the step-35 phenotype. *Homeostatic*: seeded with a weak target prepattern that noise erases within development, so maintenance had to evolve. *Direct-encoding*: seeded with a strong prepattern that survives development on its own. *Noise-naive*: seeded like direct-encoding but evolved with zero cell-state noise, then deployed into the noisy adult environment (a selection shadow). |
| Exposure | Lineage, and study arm assigned by random seed |
| Follow-up | 1500 simulation steps (development ends at step 35) |
| Primary endpoint | First loss of either eye: organ score below 0.5 |
| Secondary endpoints | Mouth loss; mean whole-body fitness over adult life |
| Arms | Control; four damage arms (misdifferentiation noise, competency loss, gap-junction closure, genetic drift), each ramping over the first half of life and then holding; three rejuvenation arms (reset whole organ, reset wrongly expressed cells, reset wrongly expressed cells plus organ border), run on the misdifferentiation-noise background and compared against it |
| Biomarkers | Active information storage and transfer entropy on steps 35 to 150, before any organ is lost |

The NCA cells share one tiny recurrent network, see only their eight neighbours, and receive no
input encoding time or age. Selection during evolution scores only the phenotype at step 35, so
nothing after development is ever optimised. That is the premise the cohort then tests.

## What the analysis shows and which skills it uses

| Section of `reports/results.md` | Method | Unit it draws on |
|---|---|---|
| 1. Cohort description | Cumulative incidence, incidence rate per 1000 organism-steps, median time to event | MPH5040 Introductory Epidemiology, EPM5029 Health Data Analytics |
| 2. Kaplan-Meier | Survival curves by arm with 95% CIs, multivariate log-rank test | EPM5028 Regression Modelling for Biostatistics II |
| 3. Cox proportional hazards | Hazard ratios for each damage arm versus control, adjusted for development fitness; Schoenfeld residual check; forest plot | EPM5027 / EPM5028 Regression Modelling, EPM5003 Statistical Inference |
| 4. Rejuvenation contrast | Randomised difference in means with Welch 95% CI | EPM5003 Principles of Statistical Inference |
| 5. Confounding by indication | Naive within-arm estimate versus randomised arm-level estimate, with the DAG that explains why they disagree | EPM5018 Causal Inference |
| 6. Biomarker prediction | Logistic regression and random forest, stratified 5-fold cross-validated AUC, ROC curves | ETC5250 Introduction to Machine Learning |
| 7. Memory after loss | Wilcoxon signed-rank test of information storage at the site of a vanished eye versus the rest of the face | EPM5003, EPM5026 Mathematical Foundations |
| 8. Cell-state atlas | Cells x features expression matrix, PCA, Ward hierarchical clustering with dendrogram heatmap, differential expression with Benjamini-Hochberg FDR | BMS5021 Introduction to Bioinformatics |
| Simulation and pipeline | Vectorised numpy NCA, CMA-ES neuroevolution, multiprocessing, tidy long/wide data with pandas | FIT9136 Python, FIT5196 Data Wrangling |
| Repository | `uv` lockfile, Makefile pipeline, pytest unit tests, single command reproduction | ETC5513 Collaborative and Reproducible Practices |

## Reproduce

Needs [uv](https://docs.astral.sh/uv/getting-started/installation/). uv installs the pinned
Python and every dependency from `uv.lock`. Tests run on Linux, Windows and macOS in CI.

**Linux and macOS**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
make test        # unit tests for the model and the information measures
make evolve      # ~4 minutes on 28 cores: trains all three lineages, writes data/genome_*.npy
make cohort      # ~5 minutes: simulates 1440 organisms over 1500 steps, writes data/cohort.csv
make analysis    # seconds: writes reports/results.md and reports/figures/
```

On macOS, `make` comes with the Xcode command line tools (`xcode-select --install`).

**Windows (PowerShell)**

Windows has no `make`, so run the steps with uv directly:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
uv sync
uv run pytest -q
uv run python -m ageing_cohort.analysis
```

The `evolve` and `cohort` commands are listed in the [`Makefile`](Makefile) and run the same way
with `uv run`. They default to `--workers 28`; set `--workers` to your core count.

The genomes (`data/genome_*.npy`) and the cohort outputs (`data/cohort.csv`,
`data/trajectories.csv`, `data/maps.npz`) are committed, so `make analysis` (or the analysis
command above) alone reproduces every table and figure in the report. A CI job reruns it from a
clean checkout and fails if `reports/results.md` changes.

## Layout

```
src/ageing_cohort/nca.py       model: target pattern, cell network, dynamics, interventions
src/ageing_cohort/evolve.py    CMA-ES neuroevolution against the 35-step developmental fitness
src/ageing_cohort/cohort.py    lifespan simulation per arm, time-to-event outcomes, biomarkers
src/ageing_cohort/infodyn.py   active information storage, transfer entropy, spatial entropy
src/ageing_cohort/analysis.py  all statistics and figures; writes reports/results.md
tests/                        pytest suite
reports/                      results.md and figures
```

## Where this departs from the paper

- The paper reports mean fitness curves. This project treats organ loss as a time-to-event
  outcome and estimates hazards, which the paper does not do.
- Rejuvenation is analysed as a randomised contrast, and the confounding-by-indication trap of a
  naive within-arm comparison is shown explicitly.
- Information measures are estimated per cell over time with history length 2. Plug-in
  estimates on short windows carry positive bias, so only comparisons between equal-length
  windows are interpreted.
- Damage schedules ramp over the first half of life and hold, rather than ramping over the whole
  life. The evolved organisms are robust enough that the paper's full-life ramps produce almost
  no organ loss before the end of follow-up.
- Rejuvenation arms run on a damage background. In the paper they run on the baseline, which
  loses organs on its own; here no lineage does.
- Organ cells carry weight 4 in the selection fitness, and the structural genes are seeded with a
  prepattern of the target before evolution starts. Without both, CMA-ES settles on the
  featureless-face attractor the paper itself describes and never grows eyes or a mouth.
- The three-lineage design is new. The paper reports a single evolved organism.
- The genome has 244 functional genes (the shared network) and 1024 structural genes (each cell's
  full initial state, as in the paper). Genetic damage is applied to functional genes only.

## Honest limits

This is a simulation of a simulation. It can test whether the paper's conclusions follow from its
own model under rigorous analysis. It cannot say anything about biological ageing, and the paper's
authors say the same about their own work.
