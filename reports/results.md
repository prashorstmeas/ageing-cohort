# Results

Generated from `data/cohort.csv`: 1440 organisms, 3 lineages x 8 arms, lifespan 1500 steps.

**Lineages.** All three were evolved with identical selection on the step-35 phenotype only. The *homeostatic* lineage was seeded with a weak target prepattern (amplitude 1.5) that noise erases within development, so active maintenance had to evolve. The *direct-encoding* lineage was seeded with a strong prepattern (amplitude 3.0) that survives development on its own, so nothing about maintenance was ever selected. The *noise-naive* lineage was seeded like the direct-encoding one but evolved with zero cell-state noise, so it never experienced the noisy adult environment during selection. Everything else is identical.

## Key findings

1. **No spontaneous ageing.** Across 180 control organisms from three independently evolved lineages, 0 lost an eye and 0 lost the mouth over 1500 steps; mean adult fitness stayed at 254.4 of 256. Selection on the step-35 phenotype alone was enough to produce lifelong anatomical homeostasis. The paper's central claim does not replicate in this implementation.
2. **Damage, not goal loss, drives organ loss.** Competency loss, gap-junction closure and misdifferentiation noise each raise the hazard of eye loss by roughly an order of magnitude (section 3). Genetic drift is the mildest, as in the paper.
3. **Vulnerability depends on evolutionary history.** The same damage schedule kills organs in one lineage and not another (section 1): gap-junction closure removes every eye in the homeostatic lineage and none in the other two; genetic drift only bites the noise-naive lineage.
4. **Rejuvenation by cell reset helps only where maintenance machinery is intact.** On a misdifferentiation background it prevents eye loss in the homeostatic lineage with a median of 14 interventions, does almost nothing in the direct-encoding lineage, and nothing in the noise-naive lineage (section 4).
5. **No evidence of pattern memory at lost organs.** Information storage at a vanished eye is no higher than over the rest of the face (section 7).

## 0. Whole-body fitness over the lifespan (mean and interquartile band)

![traj](figures/trajectories.png)

![gallery](figures/gallery.png)

## 1. Cohort description and incidence

Primary endpoint: first loss of either eye (organ score below 0.5 after development). Secondary: mouth loss. Follow-up is the full lifespan; organisms without an event are censored at the end.

|                                               |   n |   eye loss events |   cumulative incidence % |   incidence rate / 1000 steps | median time to eye loss   |   mouth loss % |   mean adult fitness |
|:----------------------------------------------|----:|------------------:|-------------------------:|------------------------------:|:--------------------------|---------------:|---------------------:|
| ('homeostatic', 'Control')                    |  60 |                 0 |                      0.0 |                           0.0 | >1500                     |            0.0 |                254.1 |
| ('homeostatic', 'Misdifferentiation noise')   |  60 |                60 |                    100.0 |                           1.2 | 834.0                     |          100.0 |                231.2 |
| ('homeostatic', 'Competency loss')            |  60 |                52 |                     86.7 |                           0.7 | 1249.0                    |           75.0 |                192.8 |
| ('homeostatic', 'Gap-junction closure')       |  60 |                60 |                    100.0 |                           1.5 | 757.0                     |          100.0 |                222.3 |
| ('homeostatic', 'Genetic damage')             |  60 |                 0 |                      0.0 |                           0.0 | >1500                     |            0.0 |                253.8 |
| ('homeostatic', 'Reset whole organ')          |  60 |                 1 |                      1.7 |                           0.0 | >1500                     |            0.0 |                237.3 |
| ('homeostatic', 'Reset wrong cells')          |  60 |                 1 |                      1.7 |                           0.0 | >1500                     |            0.0 |                237.2 |
| ('homeostatic', 'Reset wrong cells + border') |  60 |                 2 |                      3.3 |                           0.0 | >1500                     |            0.0 |                237.3 |
| ('direct', 'Control')                         |  60 |                 0 |                      0.0 |                           0.0 | >1500                     |            0.0 |                255.7 |
| ('direct', 'Misdifferentiation noise')        |  60 |                15 |                     25.0 |                           0.2 | >1500                     |           11.7 |                236.6 |
| ('direct', 'Competency loss')                 |  60 |                53 |                     88.3 |                           0.7 | 1252.0                    |           66.7 |                193.1 |
| ('direct', 'Gap-junction closure')            |  60 |                 0 |                      0.0 |                           0.0 | >1500                     |            0.0 |                255.4 |
| ('direct', 'Genetic damage')                  |  60 |                 3 |                      5.0 |                           0.0 | >1500                     |            1.7 |                255.4 |
| ('direct', 'Reset whole organ')               |  60 |                 0 |                      0.0 |                           0.0 | >1500                     |            0.0 |                237.2 |
| ('direct', 'Reset wrong cells')               |  60 |                 0 |                      0.0 |                           0.0 | >1500                     |            0.0 |                237.2 |
| ('direct', 'Reset wrong cells + border')      |  60 |                 0 |                      0.0 |                           0.0 | >1500                     |            0.0 |                237.4 |
| ('naive', 'Control')                          |  60 |                 0 |                      0.0 |                           0.0 | >1500                     |            0.0 |                253.5 |
| ('naive', 'Misdifferentiation noise')         |  60 |                 1 |                      1.7 |                           0.0 | >1500                     |            0.0 |                183.3 |
| ('naive', 'Competency loss')                  |  60 |                55 |                     91.7 |                           0.8 | 1206.0                    |           75.0 |                201.2 |
| ('naive', 'Gap-junction closure')             |  60 |                 0 |                      0.0 |                           0.0 | >1500                     |            0.0 |                235.3 |
| ('naive', 'Genetic damage')                   |  60 |                26 |                     43.3 |                           0.4 | >1500                     |           43.3 |                233.9 |
| ('naive', 'Reset whole organ')                |  60 |                 0 |                      0.0 |                           0.0 | >1500                     |            0.0 |                183.4 |
| ('naive', 'Reset wrong cells')                |  60 |                 0 |                      0.0 |                           0.0 | >1500                     |            0.0 |                183.4 |
| ('naive', 'Reset wrong cells + border')       |  60 |                 0 |                      0.0 |                           0.0 | >1500                     |            0.0 |                183.5 |

## 2a. Kaplan-Meier: Perturbation arms

- Homeostatic lineage: log-rank across arms chi-square = 587.5 on 4 df, p = 7.92e-126.
- Direct-encoding lineage: log-rank across arms chi-square = 290.8 on 4 df, p = 1.06e-61.
- Noise-naive lineage: log-rank across arms chi-square = 223.8 on 4 df, p = 2.92e-47.

![KM](figures/km_perturbation.png)

## 2b. Kaplan-Meier: Rejuvenation arms

- Homeostatic lineage: log-rank across arms chi-square = 374.4 on 3 df, p = 7.90e-81.
- Direct-encoding lineage: log-rank across arms chi-square = 51.1 on 3 df, p = 4.70e-11.
- Noise-naive lineage: log-rank across arms chi-square = 3.0 on 3 df, p = 3.92e-01.

![KM](figures/km_rejuvenation.png)

## 3. Cox proportional hazards: perturbation arms versus control

Hazard of first eye loss, stratified by lineage (separate baseline hazards) and adjusted for fitness at the end of development. Ridge penalty 0.01 for stability with perfectly separated arms.

|                                         |     HR |   95% lower |   95% upper |        p |
|:----------------------------------------|-------:|------------:|------------:|---------:|
| Competency loss                         | 16.2   |       9.76  |      26.7   | 2.61e-27 |
| Gap-junction closure                    | 10.5   |       6.15  |      18     | 7.76e-18 |
| Genetic damage                          |  2.32  |       1.3   |       4.12  | 0.00414  |
| Misdifferentiation noise                | 11.8   |       7.01  |      20     | 2.2e-20  |
| Development fitness (per cell, centred) |  0.926 |       0.877 |       0.978 | 0.00561  |

Concordance index: 0.730.

![forest](figures/cox_forest.png)

Proportional-hazards check (scaled Schoenfeld residuals): 0 covariate(s) below p = 0.05. Perturbation schedules ramp over time, so non-proportional hazards are expected; the KM curves and cumulative incidence are the primary description, and the HRs summarise average hazard over follow-up.

## 4. Rejuvenation arms: randomised contrast against the damage background

No lineage loses organs spontaneously, so the rejuvenation arms run on top of the misdifferentiation-noise damage schedule and are compared with that arm. Organisms are assigned to arms by seed, independent of anything about the organism, so arm contrasts are unconfounded. Outcome: mean whole-body fitness over adult life (steps 35 to end, max 256).

|                                               |   background mean |   arm mean |   difference |   95% CI low |   95% CI high |   Welch p |   eye loss % |   median interventions |
|:----------------------------------------------|------------------:|-----------:|-------------:|-------------:|--------------:|----------:|-------------:|-----------------------:|
| ('homeostatic', 'Reset whole organ')          |               231 |        237 |       6.09   |        5.76  |         6.41  |  1.12e-63 |         1.67 |                     14 |
| ('homeostatic', 'Reset wrong cells')          |               231 |        237 |       6.04   |        5.71  |         6.36  |  2.59e-63 |         1.67 |                     14 |
| ('homeostatic', 'Reset wrong cells + border') |               231 |        237 |       6.11   |        5.78  |         6.44  |  7.68e-64 |         3.33 |                     14 |
| ('direct', 'Reset whole organ')               |               237 |        237 |       0.589  |        0.205 |         0.972 |  0.00322  |         0    |                      1 |
| ('direct', 'Reset wrong cells')               |               237 |        237 |       0.628  |        0.246 |         1.01  |  0.00165  |         0    |                      1 |
| ('direct', 'Reset wrong cells + border')      |               237 |        237 |       0.836  |        0.464 |         1.21  |  2.46e-05 |         0    |                      1 |
| ('naive', 'Reset whole organ')                |               183 |        183 |       0.034  |       -1.01  |         1.07  |  0.949    |         0    |                      0 |
| ('naive', 'Reset wrong cells')                |               183 |        183 |       0.0391 |       -1     |         1.08  |  0.941    |         0    |                      0 |
| ('naive', 'Reset wrong cells + border')       |               183 |        184 |       0.171  |       -0.867 |         1.21  |  0.747    |         0    |                      0 |

## 5. Why the naive observational estimate is wrong: confounding by lineage and by indication

Within a rejuvenation arm, an organ is only intervened on when its score has already fallen below 0.6, and how often that happens depends on the organism's lineage. Two back-door paths therefore connect intervention burden to outcome: Lineage -> Burden and Lineage -> Outcome; and within a lineage, EarlyDecline -> Burden and EarlyDecline -> Outcome. The randomised arm-level contrast in section 4 is the estimand; the within-arm comparisons below show how far an observational analysis drifts from it and how much adjustment recovers.

**Naive observational estimate.** Within the rejuv_border arm (all lineages pooled), compare organisms that received more interventions than the median with those that received fewer. Intervention burden is the exposure.

- Mean adult fitness: high burden 236.1 vs low burden 203.1, difference +33.0 (Welch p = 2.2e-20).
- Adjusted for lineage: high-burden coefficient -0.2 (95% CI -1.1 to +0.7).
- Adjusted for lineage plus development fitness and early information storage (indication proxies): -0.2 (95% CI -1.1 to +0.7).

**Randomised estimate.** The same outcome, comparing the rejuv_border arm with the damage-only background arm it was randomised against:

| lineage     |   background mean |   rejuv_border mean |   difference |
|:------------|------------------:|--------------------:|-------------:|
| homeostatic |             231.2 |               237.3 |          6.1 |
| direct      |             236.6 |               237.4 |          0.8 |
| naive       |             183.3 |               183.5 |          0.2 |

The naive within-arm estimate is dominated by lineage: the noise-naive lineage receives no interventions and has the lowest fitness, so pooling makes burden look protective. Adjusting for lineage removes that bias and leaves a null burden effect, whereas the randomised contrast shows a modest benefit in the homeostatic lineage. The remaining gap is confounding by indication: within a lineage, the organisms with the highest burden are the ones whose organs were failing most, which masks the benefit of treatment. Randomisation removes both paths, which is why the study is analysed at the arm level and the within-arm comparison is shown only as a cautionary example.

## 6. Do early-life information dynamics predict later eye loss?

Outcome: eye loss during the lifespan. Features measured on steps 35 to 150 only. Stratified 5-fold cross-validated AUC.

| features                         |   logistic |   random forest |
|:---------------------------------|-----------:|----------------:|
| Arm + lineage                    |      0.909 |           0.971 |
| Arm + lineage + early biomarkers |      0.917 |           0.965 |
| Early biomarkers only            |      0.730 |           0.874 |

![roc](figures/roc.png)

Mann-Whitney U, early AIS in organisms that later lost an eye vs not: p = 0.000348.

## 7. Memory after loss: information storage at the site of a vanished eye

No lineage loses organs spontaneously, so this test uses organisms in the competency-loss and gap-junction arms, whose late-life states are not randomised by construction (the noise arm's are).

Across 204 lost eyes (lost >= 300 steps before end of life), mean local AIS over the last 300 steps at the former eye locus was 0.182 bits versus 0.183 bits over the rest of the face (Wilcoxon signed-rank p = 8.03e-05).

A higher value at the vanished organ would mean the cells there are still using their own history to decide their next state, which is the paper's signature of a retained pattern memory. Here the former eye locus is not higher than the face baseline, so this test **does not support** the paper's claim of a persisting memory of the lost organ.

![memory](figures/memory_ais.png)

## 8. Cell-state atlas: the tissue as an expression matrix

At mid-life (step 500) every cell's continuous state is recorded: three type-indicator channels, the communication channel, and the eight hidden units of its network. Treating this as a cells x features expression matrix allows the standard single-cell workflow: scaling, PCA, hierarchical clustering, and differential expression between conditions with false-discovery-rate control.

![pca](figures/atlas_pca.png)

Variance explained by the first five components: 42%, 33%, 8%, 5%, 3%.

Pseudo-bulk profiles (mean state per target region per organism), Ward hierarchical clustering cut into five clusters. Rows: lineage and arm, columns: cluster membership.

| lineage/arm             |   1 |   2 |   3 |   4 |   5 |
|:------------------------|----:|----:|----:|----:|----:|
| direct/competency       |  60 |   0 |   0 |   0 |   0 |
| direct/control          |  60 |   0 |   0 |   0 |   0 |
| direct/gapjunction      |  60 |   0 |   0 |   0 |   0 |
| direct/genetic          |  59 |   1 |   0 |   0 |   0 |
| direct/noise            |  60 |   0 |   0 |   0 |   0 |
| homeostatic/competency  |   0 |   0 |   0 |   0 |  60 |
| homeostatic/control     |   0 |   0 |   0 |   0 |  60 |
| homeostatic/gapjunction |   0 |   0 |   0 |  60 |   0 |
| homeostatic/genetic     |   0 |   0 |   0 |   0 |  60 |
| homeostatic/noise       |   0 |   0 |   0 |   0 |  60 |
| naive/competency        |   0 |   0 |  60 |   0 |   0 |
| naive/control           |   0 |   0 |  60 |   0 |   0 |
| naive/gapjunction       |   0 |   0 |  60 |   0 |   0 |
| naive/genetic           |   0 |   3 |  57 |   0 |   0 |
| naive/noise             |   0 |  60 |   0 |   0 |   0 |

![heatmap](figures/atlas_heatmap.png)

Differential expression, face-region cells (all lineages pooled), each damage arm versus control. Mann-Whitney U per feature; Benjamini-Hochberg FDR across all tests. log2 fold change on rank-based location shift is not meaningful for signed states, so the effect is reported as the difference in means in z-units.

|                                            |   effect (z) | p        | q (BH)   |
|:-------------------------------------------|-------------:|:---------|:---------|
| ('Competency loss', 'background')          |       1.48   | <1e-300  | <1e-300  |
| ('Competency loss', 'face')                |      -1.5    | <1e-300  | <1e-300  |
| ('Competency loss', 'organ')               |       0.0673 | <1e-300  | <1e-300  |
| ('Gap-junction closure', 'background')     |       0.533  | <1e-300  | <1e-300  |
| ('Gap-junction closure', 'face')           |      -0.183  | <1e-300  | <1e-300  |
| ('Gap-junction closure', 'hidden')         |      -0.331  | <1e-300  | <1e-300  |
| ('Genetic damage', 'h4')                   |       0.0081 | 4.97e-29 | 1.04e-28 |
| ('Genetic damage', 'face')                 |      -0.0905 | 1.05e-24 | 2.02e-24 |
| ('Genetic damage', 'background')           |       0.097  | 7.93e-24 | 1.46e-23 |
| ('Misdifferentiation noise', 'background') |       0.392  | <1e-300  | <1e-300  |
| ('Misdifferentiation noise', 'face')       |      -0.393  | <1e-300  | <1e-300  |
| ('Misdifferentiation noise', 'organ')      |       0.0627 | <1e-300  | <1e-300  |

40 of 48 arm-feature tests are significant at FDR 5%.
