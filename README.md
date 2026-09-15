# Aging as loss of goal-directedness: an in silico cohort study

A reproducible re-implementation of the simulation in Pio-Lopez, Hartl & Levin (2025),
*Aging as a Loss of Goal-Directedness*, Advanced Science, [doi:10.1002/advs.202509872](https://doi.org/10.1002/advs.202509872),
analysed as a cohort study rather than as a demonstration.

The paper's claim is that a tissue that has reached its developmental target and has no
further goal degrades on its own, without damage. This project rebuilds the model, generates a
cohort of virtual organisms under randomized study arms, and asks whether the claims hold up
under proper epidemiological and statistical analysis: time-to-event outcomes, hazard ratios,
confounding, cross-validated prediction, and paired tests.

Results, tables and figures: [`reports/results.md`](reports/results.md).

## Study design

| | |
|---|---|
| Unit of observation | One virtual organism: a 16 x 16 neural cellular automaton (NCA) evolved to grow a smiley-face tissue in 35 steps |
| Exposure | Study arm, assigned by random seed |
| Follow-up | 1000 simulation steps (development ends at step 35) |
| Primary endpoint | First loss of either eye: organ score below 0.5 |
| Secondary endpoints | Mouth loss; mean whole-body fitness over adult life |
| Arms | Control; four damage arms (misdifferentiation noise, competency loss, gap-junction closure, genetic drift); three rejuvenation arms (reset whole organ, reset wrongly expressed cells, reset wrongly expressed cells plus organ border) |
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
| 4. Rejuvenation contrast | Randomized difference in means with Welch 95% CI | EPM5003 Principles of Statistical Inference |
| 5. Confounding by indication | Naive within-arm estimate versus randomized arm-level estimate, with the DAG that explains why they disagree | EPM5018 Causal Inference |
| 6. Biomarker prediction | Logistic regression and random forest, stratified 5-fold cross-validated AUC, ROC curves | ETC5250 Introduction to Machine Learning |
| 7. Memory after loss | Wilcoxon signed-rank test of information storage at the site of a vanished eye versus the rest of the face | EPM5003, EPM5026 Mathematical Foundations |
| 8. Cell-state atlas | Cells x features expression matrix, PCA, Ward hierarchical clustering with dendrogram heatmap, differential expression with Benjamini-Hochberg FDR | BMS5021 Introduction to Bioinformatics |
| Simulation and pipeline | Vectorised numpy NCA, CMA-ES neuroevolution, multiprocessing, tidy long/wide data with pandas | FIT9136 Python, FIT5196 Data Wrangling |
| Repository | `uv` lockfile, Makefile pipeline, pytest unit tests, single command reproduction | ETC5513 Collaborative and Reproducible Practices |

## Reproduce

```bash
uv sync
make test        # unit tests for the model and the information measures
make evolve      # ~5 minutes on 24 cores: trains the organism, writes data/genome.npy
make cohort      # ~5 minutes: simulates 480 organisms, writes data/cohort.csv
make analysis    # seconds: writes reports/results.md and reports/figures/
```

`data/genome.npy` and `data/cohort.csv` are committed, so `make analysis` alone reproduces every
table and figure in the report.

## Layout

```
src/aging_cohort/nca.py       model: target pattern, cell network, dynamics, interventions
src/aging_cohort/evolve.py    CMA-ES neuroevolution against the 35-step developmental fitness
src/aging_cohort/cohort.py    lifespan simulation per arm, time-to-event outcomes, biomarkers
src/aging_cohort/infodyn.py   active information storage, transfer entropy, spatial entropy
src/aging_cohort/analysis.py  all statistics and figures; writes reports/results.md
tests/                        pytest suite
reports/                      results.md and figures
```

## Where this departs from the paper

- The paper reports mean fitness curves. This project treats organ loss as a time-to-event
  outcome and estimates hazards, which the paper does not do.
- Rejuvenation is analysed as a randomized contrast, and the confounding-by-indication trap of a
  naive within-arm comparison is shown explicitly.
- Information measures are estimated per cell over time with history length 2. Plug-in
  estimates on short windows carry positive bias, so only comparisons between equal-length
  windows are interpreted.
- The competency schedule is linear; the paper's functional form is not specified.
- The genome has 244 functional genes (the shared network) and 256 structural genes (each cell's
  initial hidden-channel value). Genetic damage is applied to functional genes only.

## Honest limits

This is a simulation of a simulation. It can test whether the paper's conclusions follow from its
own model under rigorous analysis. It cannot say anything about biological aging, and the paper's
authors say the same about their own work.
