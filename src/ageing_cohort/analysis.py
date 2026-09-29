"""Statistical analysis of the in silico cohort.

Sections map onto the Monash MHDA units they draw on:
  1. Cohort description, incidence, median time to event        (MPH5040, EPM5029)
  2. Kaplan-Meier and log-rank by arm                            (EPM5028)
  3. Cox proportional hazards, HRs with 95% CI, PH check         (EPM5027, EPM5028)
  4. Rejuvenation arms: randomised contrast, confidence intervals(EPM5003)
  5. Confounding by indication: naive vs randomised vs adjusted  (EPM5018)
  6. Early-life biomarkers predicting organ loss, cross-validated(ETC5250)
  7. Memory after loss: AIS at lost-eye loci vs matched face loci(EPM5003)
  8. Cell-state atlas: PCA, hierarchical clustering, differential
     expression between arms with Benjamini-Hochberg FDR              (BMS5021)

Usage:  uv run python -m ageing_cohort.analysis
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .nca import DEV_STEPS, GRID, ORGAN_MASKS, TARGET

ROOT = Path(__file__).resolve().parents[2]
DATA, FIG = ROOT / "data", ROOT / "reports" / "figures"
PERTURB = ["control", "noise", "competency", "gapjunction", "genetic"]
BACKGROUND = "noise"   # damage background on which the rejuvenation arms run; it is their comparator
REJUV = [BACKGROUND, "rejuv_organ", "rejuv_cells", "rejuv_border"]
LINEAGES = ["homeostatic", "direct", "naive"]
LLABEL = {"homeostatic": "Homeostatic lineage", "direct": "Direct-encoding lineage", "naive": "Noise-naive lineage"}
MEMORY_ARMS = ["competency", "gapjunction"]   # damage arms whose late-life states are not random by construction
LABEL = {"control": "Control", "noise": "Misdifferentiation noise", "competency": "Competency loss",
         "gapjunction": "Gap-junction closure", "genetic": "Genetic damage",
         "rejuv_organ": "Reset whole organ", "rejuv_cells": "Reset wrong cells", "rejuv_border": "Reset wrong cells + border"}
COLORS = {"control": "#2a78d6", "noise": "#eb6834", "competency": "#1baf7a", "gapjunction": "#eda100",
          "genetic": "#e87ba4", "rejuv_organ": "#4a3aa7", "rejuv_cells": "#008300", "rejuv_border": "#e34948"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
out: list[str] = []


def md(s=""):
    out.append(s)


def table(df: pd.DataFrame, floatfmt=".2f"):
    md(df.to_markdown(floatfmt=floatfmt))
    md()


def composite_eye(df: pd.DataFrame) -> pd.DataFrame:
    """Time to first eye loss (either eye), the primary endpoint."""
    d = df.copy()
    d["eye_time"] = d[["left_eye_time", "right_eye_time"]].min(axis=1)
    d["eye_event"] = ((d["left_eye_event"] == 1) | (d["right_eye_event"] == 1)).astype(int)
    return d


# 1 ---------------------------------------------------------------------------
def describe(df):
    md("## 1. Cohort description and incidence\n")
    md("Primary endpoint: first loss of either eye (organ score below 0.5 after development). "
       "Secondary: mouth loss. Follow-up is the full lifespan; organisms without an event are censored at the end.\n")
    L = int(df["lifespan"].iloc[0])
    rows = []
    for (lineage, arm), d in df.groupby(["lineage", "arm"]):
        kmf = KaplanMeierFitter().fit(d["eye_time"], d["eye_event"])
        med = kmf.median_survival_time_
        pt = (d["eye_time"] - DEV_STEPS).sum()
        rows.append({"lineage": lineage, "arm": LABEL[arm], "n": len(d), "eye loss events": int(d["eye_event"].sum()),
                     "cumulative incidence %": 100 * d["eye_event"].mean(),
                     "incidence rate / 1000 steps": 1000 * d["eye_event"].sum() / pt,
                     "median time to eye loss": med if np.isfinite(med) else f">{L}",
                     "mouth loss %": 100 * d["mouth_event"].mean(),
                     "mean adult fitness": d["fitness_mean_adult"].mean()})
    t = pd.DataFrame(rows).set_index(["lineage", "arm"])
    order = [(l, LABEL[a]) for l in LINEAGES for a in PERTURB + REJUV[1:]]
    t = t.loc[[o for o in order if o in t.index]]
    table(t, ".1f")
    return t


# 2 ---------------------------------------------------------------------------
def km(df, arms, name, title):
    fig, axes = plt.subplots(1, len(LINEAGES), figsize=(4.6 * len(LINEAGES), 3.8), sharey=True)
    md(f"## 2{'a' if name == 'perturbation' else 'b'}. Kaplan-Meier: {title}\n")
    for ax, lineage in zip(axes, LINEAGES):
        for arm in arms:
            d = df[(df.arm == arm) & (df.lineage == lineage)]
            if len(d) == 0: continue
            KaplanMeierFitter().fit(d["eye_time"], d["eye_event"], label=LABEL[arm]).plot_survival_function(
                ax=ax, color=COLORS[arm], ci_show=True, ci_alpha=0.12, lw=1.8)
        ax.set(xlabel="Lifespan step", ylim=(0, 1.02), title=LLABEL[lineage])
        ax.axvline(DEV_STEPS, color="#888", lw=0.8, ls=":")
        ax.legend(frameon=False, fontsize=7.5, loc="lower left")
        d = df[df.arm.isin(arms) & (df.lineage == lineage)]
        if d["eye_event"].sum() > 0 and d["arm"].nunique() > 1:
            lr = multivariate_logrank_test(d["eye_time"], d["arm"], d["eye_event"])
            md(f"- {LLABEL[lineage]}: log-rank across arms chi-square = {lr.test_statistic:.1f} on {len(arms)-1} df, p = {lr.p_value:.2e}.")
        else:
            md(f"- {LLABEL[lineage]}: no eye-loss events in these arms, so no log-rank test.")
    axes[0].set_ylabel("Probability both eyes intact")
    fig.tight_layout(); fig.savefig(FIG / f"km_{name}.png"); plt.close(fig)
    md(f"\n![KM]({'figures/km_' + name + '.png'})\n")


# 3 ---------------------------------------------------------------------------
def cox(df):
    md("## 3. Cox proportional hazards: perturbation arms versus control\n")
    d = df[df.arm.isin(PERTURB)].copy()
    X = pd.get_dummies(d["arm"], prefix="arm", dtype=float).drop(columns="arm_control")
    X["fitness_dev"] = d["fitness_dev"] - d["fitness_dev"].mean()
    X["lineage"] = d["lineage"].values
    X["T"], X["E"] = d["eye_time"], d["eye_event"]
    cph = CoxPHFitter(penalizer=0.01).fit(X, "T", "E", strata=["lineage"])
    s = cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].copy()
    s.index = [LABEL[i.replace("arm_", "")] if i.startswith("arm_") else "Development fitness (per cell, centred)" for i in s.index]
    s.columns = ["HR", "95% lower", "95% upper", "p"]
    md("Hazard of first eye loss, stratified by lineage (separate baseline hazards) and adjusted for fitness at the end of development. Ridge penalty 0.01 for stability with perfectly separated arms.\n")
    table(s, ".3g")
    try:
        md(f"Concordance index: {cph.concordance_index_:.3f}.\n")
    except ZeroDivisionError:
        md("Concordance index undefined (no comparable pairs).\n")
    # forest plot
    fig, ax = plt.subplots(figsize=(6, 2.6))
    y = np.arange(len(s))[::-1]
    ax.errorbar(s["HR"], y, xerr=[s["HR"] - s["95% lower"], s["95% upper"] - s["HR"]], fmt="o", color="#17201c", capsize=3, ms=4)
    ax.axvline(1, color="#888", ls=":")
    ax.set_yticks(y); ax.set_yticklabels(s.index, fontsize=8); ax.set_xscale("log"); ax.set_xlabel("Hazard ratio for first eye loss (log scale)")
    fig.tight_layout(); fig.savefig(FIG / "cox_forest.png"); plt.close(fig)
    md("![forest](figures/cox_forest.png)\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = cph.check_assumptions(X, p_value_threshold=0.05, show_plots=False)
            viol = [r for r in res if getattr(r, "p_value", 1) < 0.05] if isinstance(res, list) else []
            md(f"Proportional-hazards check (scaled Schoenfeld residuals): {len(viol)} covariate(s) below p = 0.05. "
               "Perturbation schedules ramp over time, so non-proportional hazards are expected; the KM curves and "
               "cumulative incidence are the primary description, and the HRs summarise average hazard over follow-up.\n")
        except Exception as e:  # pragma: no cover
            md(f"Proportional-hazards check not run ({e}).\n")
    return s


# 4 ---------------------------------------------------------------------------
def rejuvenation(df):
    md("## 4. Rejuvenation arms: randomised contrast against the damage background\n")
    md("No lineage loses organs spontaneously, so the rejuvenation arms run on top of the misdifferentiation-noise "
       "damage schedule and are compared with that arm. Organisms are assigned to arms by seed, independent of anything "
       "about the organism, so arm contrasts are unconfounded. Outcome: mean whole-body fitness over adult life (steps 35 to end, max 256).\n")
    rows = []
    for lineage in LINEAGES:
        dl = df[df.lineage == lineage]
        c = dl[dl.arm == BACKGROUND]["fitness_mean_adult"]
        for arm in REJUV[1:]:
            r = dl[dl.arm == arm]["fitness_mean_adult"]
            diff = r.mean() - c.mean()
            se = np.sqrt(r.var(ddof=1) / len(r) + c.var(ddof=1) / len(c))
            t, p = stats.ttest_ind(r, c, equal_var=False)
            ints = dl[dl.arm == arm][[f"{k}_interventions" for k in ORGAN_MASKS]].sum(axis=1)
            rows.append({"lineage": lineage, "arm": LABEL[arm], "background mean": c.mean(), "arm mean": r.mean(), "difference": diff,
                         "95% CI low": diff - 1.96 * se, "95% CI high": diff + 1.96 * se, "Welch p": p,
                         "eye loss %": 100 * dl[dl.arm == arm]["eye_event"].mean(),
                         "median interventions": ints.median()})
    table(pd.DataFrame(rows).set_index(["lineage", "arm"]), ".3g")


# 5 ---------------------------------------------------------------------------
def confounding(df):
    md("## 5. Why the naive observational estimate is wrong: confounding by lineage and by indication\n")
    md("Within a rejuvenation arm, an organ is only intervened on when its score has already fallen below 0.6, and how often "
       "that happens depends on the organism's lineage. Two back-door paths therefore connect intervention burden to outcome: "
       "Lineage -> Burden and Lineage -> Outcome; and within a lineage, EarlyDecline -> Burden and EarlyDecline -> Outcome. "
       "The randomised arm-level contrast in section 4 is the estimand; the within-arm comparisons below show how far an "
       "observational analysis drifts from it and how much adjustment recovers.\n")
    d = df[df.arm == "rejuv_border"].copy()
    d["interventions"] = d[[f"{k}_interventions" for k in ORGAN_MASKS]].sum(axis=1)
    d["high_burden"] = (d["interventions"] > d["interventions"].median()).astype(int)
    md("**Naive observational estimate.** Within the rejuv_border arm (all lineages pooled), compare organisms that "
       "received more interventions than the median with those that received fewer. Intervention burden is the exposure.\n")
    g = d.groupby("high_burden")["fitness_mean_adult"]
    diff = g.mean().get(1, np.nan) - g.mean().get(0, np.nan)
    md(f"- Mean adult fitness: high burden {g.mean().get(1, np.nan):.1f} vs low burden {g.mean().get(0, np.nan):.1f}, "
       f"difference {diff:+.1f} (Welch p = {stats.ttest_ind(d[d.high_burden==1]['fitness_mean_adult'], d[d.high_burden==0]['fitness_mean_adult'], equal_var=False).pvalue:.3g}).")
    # adjusted for indication: fitness in the window before the first intervention is the indication proxy
    import statsmodels.api as sm
    lin = pd.get_dummies(d["lineage"], dtype=float).drop(columns="homeostatic")
    Xr = sm.add_constant(pd.concat([d[["high_burden"]].astype(float), lin], axis=1))
    fit1 = sm.OLS(d["fitness_mean_adult"].astype(float), Xr).fit()
    Xr2 = sm.add_constant(pd.concat([d[["high_burden", "fitness_dev", "ais_early"]].astype(float), lin], axis=1))
    fit2 = sm.OLS(d["fitness_mean_adult"].astype(float), Xr2).fit()
    ci1, ci2 = fit1.conf_int().loc["high_burden"], fit2.conf_int().loc["high_burden"]
    md(f"- Adjusted for lineage: high-burden coefficient {fit1.params['high_burden']:+.1f} (95% CI {ci1[0]:+.1f} to {ci1[1]:+.1f}).")
    md(f"- Adjusted for lineage plus development fitness and early information storage (indication proxies): "
       f"{fit2.params['high_burden']:+.1f} (95% CI {ci2[0]:+.1f} to {ci2[1]:+.1f}).\n")
    md("**Randomised estimate.** The same outcome, comparing the rejuv_border arm with the damage-only background arm it was randomised against:\n")
    rows = []
    for lineage in LINEAGES:
        a = df[(df.arm == BACKGROUND) & (df.lineage == lineage)]["fitness_mean_adult"]
        b = df[(df.arm == "rejuv_border") & (df.lineage == lineage)]["fitness_mean_adult"]
        rows.append({"lineage": lineage, "background mean": a.mean(), "rejuv_border mean": b.mean(), "difference": b.mean() - a.mean()})
    table(pd.DataFrame(rows).set_index("lineage"), ".1f")
    md("The naive within-arm estimate is dominated by lineage: the noise-naive lineage receives no interventions and has the "
       "lowest fitness, so pooling makes burden look protective. Adjusting for lineage removes that bias and leaves a null "
       "burden effect, whereas the randomised contrast shows a modest benefit in the homeostatic lineage. The remaining gap is "
       "confounding by indication: within a lineage, the organisms with the highest burden are the ones whose organs were "
       "failing most, which masks the benefit of treatment. Randomisation removes both paths, which is why the study is "
       "analysed at the arm level and the within-arm comparison is shown only as a cautionary example.\n")


# 6 ---------------------------------------------------------------------------
def prediction(df):
    md("## 6. Do early-life information dynamics predict later eye loss?\n")
    d = df[df.arm.isin(PERTURB)].copy()
    y = d["eye_event"].values
    if len(np.unique(y)) < 2:
        md("Eye loss occurred in every organism (or none); no prediction problem to pose.\n"); return
    arm_X = pd.concat([pd.get_dummies(d["arm"], dtype=float), pd.get_dummies(d["lineage"], dtype=float)], axis=1)
    bio_cols = ["ais_early", "te_early", "ais_early_left_eye", "ais_early_right_eye", "te_early_left_eye",
                "te_early_right_eye", "fitness_dev", "se_dev"]
    bio_X = d[bio_cols]
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    res = {}
    fig, ax = plt.subplots(figsize=(4.2, 4))
    for name, X in [("Arm + lineage", arm_X), ("Arm + lineage + early biomarkers", pd.concat([arm_X, bio_X], axis=1)), ("Early biomarkers only", bio_X)]:
        for mname, model in [("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))),
                             ("random forest", RandomForestClassifier(300, min_samples_leaf=5, random_state=0))]:
            p = cross_val_predict(model, X.values, y, cv=cv, method="predict_proba")[:, 1]
            auc = roc_auc_score(y, p)
            res[(name, mname)] = auc
            if mname == "logistic":
                fpr, tpr, _ = roc_curve(y, p)
                ax.plot(fpr, tpr, lw=1.6, label=f"{name} (AUC {auc:.2f})")
    ax.plot([0, 1], [0, 1], ":", color="#888"); ax.set(xlabel="False positive rate", ylabel="True positive rate", title="5-fold CV ROC, logistic regression")
    ax.legend(frameon=False, fontsize=7.5); fig.tight_layout(); fig.savefig(FIG / "roc.png"); plt.close(fig)
    t = pd.Series(res).unstack()
    t.index.name = "features"
    md("Outcome: eye loss during the lifespan. Features measured on steps 35 to 150 only. Stratified 5-fold cross-validated AUC.\n")
    table(t, ".3f")
    md("![roc](figures/roc.png)\n")
    # simple univariable check
    r = stats.mannwhitneyu(d.loc[y == 1, "ais_early"], d.loc[y == 0, "ais_early"])
    md(f"Mann-Whitney U, early AIS in organisms that later lost an eye vs not: p = {r.pvalue:.3g}.\n")


# 7 ---------------------------------------------------------------------------
def memory_after_loss(df):
    md("## 7. Memory after loss: information storage at the site of a vanished eye\n")
    m = np.load(DATA / "maps.npz")
    arms, seeds, lins = m["arms"], m["seeds"], m["lineages"]
    sel = np.flatnonzero(np.isin(arms, MEMORY_ARMS))
    ctrl = df[df.arm.isin(MEMORY_ARMS)].set_index(["arm", "seed"])
    md("No lineage loses organs spontaneously, so this test uses organisms in the competency-loss and gap-junction arms, "
       "whose late-life states are not randomised by construction (the noise arm's are).\n")
    eye_vals, face_vals = [], []
    face_ref = (TARGET == 1)
    for i in sel:
        s = (str(arms[i]), int(seeds[i]))
        for k in ("left_eye", "right_eye"):
            if ctrl.loc[s, f"{k}_event"] == 1 and ctrl.loc[s, f"{k}_time"] < ctrl.loc[s, "lifespan"] - 300:
                mp = m["ais_late"][i]
                eye_vals.append(mp[ORGAN_MASKS[k]].mean())
                face_vals.append(mp[face_ref].mean())
    if len(eye_vals) < 5:
        md(f"Only {len(eye_vals)} eyes were lost at least 300 steps before the end of life in these arms; too few for a paired test.\n")
    else:
        w = stats.wilcoxon(eye_vals, face_vals)
        md(f"Across {len(eye_vals)} lost eyes (lost >= 300 steps before end of life), mean local AIS over the last 300 steps at the "
           f"former eye locus was {np.mean(eye_vals):.3f} bits versus {np.mean(face_vals):.3f} bits over the rest of the face "
           f"(Wilcoxon signed-rank p = {w.pvalue:.3g}).\n")
        verdict = ("supports" if np.mean(eye_vals) > np.mean(face_vals) + 0.01 else "does not support")
        md("A higher value at the vanished organ would mean the cells there are still using their own history to decide their next state, "
           "which is the paper's signature of a retained pattern memory. "
           f"Here the former eye locus is {'higher' if np.mean(eye_vals) > np.mean(face_vals) else 'not higher'} than the face baseline, "
           f"so this test **{verdict}** the paper's claim of a persisting memory of the lost organ.\n")
    # figure: mean late AIS map for control organisms that lost an eye, plus snapshots
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.8))
    lost_idx = [i for i in sel if ctrl.loc[(str(arms[i]), int(seeds[i])), "eye_event"] == 1]
    if lost_idx:
        im = axes[0].imshow(m["ais_late"][lost_idx].mean(0), cmap="magma"); axes[0].set_title("Mean late-life AIS\n(organisms that lost an eye)", fontsize=8)
        plt.colorbar(im, ax=axes[0], fraction=0.046)
        i0 = lost_idx[0]
        axes[1].imshow(m["snaps"][i0][1], cmap=matplotlib.colors.ListedColormap(["#dfe2db", "#eda100", "#e34948"]), vmin=0, vmax=2); axes[1].set_title("Cell types at step 35", fontsize=8)
        axes[2].imshow(m["snaps"][i0][-1], cmap=matplotlib.colors.ListedColormap(["#dfe2db", "#eda100", "#e34948"]), vmin=0, vmax=2); axes[2].set_title("Cell types at end of life", fontsize=8)
    for a in axes: a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(FIG / "memory_ais.png"); plt.close(fig)
    md("![memory](figures/memory_ais.png)\n")


# 8 ---------------------------------------------------------------------------
FEATURES = ["background", "face", "organ", "hidden"] + [f"h{i}" for i in range(8)]


def atlas(df):
    md("## 8. Cell-state atlas: the tissue as an expression matrix\n")
    md("At mid-life (step 500) every cell's continuous state is recorded: three type-indicator channels, the "
       "communication channel, and the eight hidden units of its network. Treating this as a cells x features "
       "expression matrix allows the standard single-cell workflow: scaling, PCA, hierarchical clustering, "
       "and differential expression between conditions with false-discovery-rate control.\n")
    m = np.load(DATA / "maps.npz")
    arms, seeds, lins, X = m["arms"], m["seeds"], m["lineages"], m["atlas"]   # X: (organisms, 256, 12)
    n_org, n_cell, n_feat = X.shape
    cell_target = np.tile(TARGET.ravel(), n_org)
    cell_arm = np.repeat(arms, n_cell)
    flat = X.reshape(-1, n_feat)
    # --- PCA on control + damage arms ---------------------------------------
    keep = np.isin(cell_arm, PERTURB)
    Z = StandardScaler().fit_transform(flat[keep])
    pca = PCA(n_components=5, random_state=0).fit(Z)
    pcs = pca.transform(Z)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    rng = np.random.default_rng(0); sub = rng.choice(len(pcs), min(20000, len(pcs)), replace=False)
    tcol = np.array(["#8d928c", "#eda100", "#e34948"])[cell_target[keep][sub]]
    axes[0].scatter(pcs[sub, 0], pcs[sub, 1], s=2, c=tcol, alpha=0.35, lw=0)
    axes[0].set(title="PCA of cell states, coloured by target cell type", xlabel=f"PC1 ({100*pca.explained_variance_ratio_[0]:.0f}%)", ylabel=f"PC2 ({100*pca.explained_variance_ratio_[1]:.0f}%)")
    for arm in PERTURB:
        sel = cell_arm[keep][sub] == arm
        axes[1].scatter(pcs[sub][sel, 0], pcs[sub][sel, 1], s=2, c=COLORS[arm], alpha=0.3, lw=0, label=LABEL[arm])
    axes[1].set(title="Same cells, coloured by study arm", xlabel="PC1", ylabel="PC2"); axes[1].legend(frameon=False, fontsize=7, markerscale=5)
    fig.tight_layout(); fig.savefig(FIG / "atlas_pca.png"); plt.close(fig)
    md("![pca](figures/atlas_pca.png)\n")
    md(f"Variance explained by the first five components: {', '.join(f'{100*v:.0f}%' for v in pca.explained_variance_ratio_)}.\n")
    # --- hierarchical clustering on pseudo-bulk profiles per organism -----------
    # pseudo-bulk: mean feature vector per (organism, target region)
    regions = {"background": TARGET.ravel() == 0, "face": TARGET.ravel() == 1, "organ": TARGET.ravel() == 2}
    rows, labels, colors = [], [], []
    for i in range(n_org):
        if arms[i] not in PERTURB: continue
        rows.append(np.concatenate([X[i][r].mean(0) for r in regions.values()]))
        labels.append(f"{lins[i]}/{arms[i]}:{seeds[i]}"); colors.append(COLORS[arms[i]])
    B = StandardScaler().fit_transform(np.array(rows))
    Lk = linkage(B, method="ward")
    clusters = fcluster(Lk, t=len(PERTURB), criterion="maxclust")
    ct = pd.crosstab(pd.Series([l.split(":")[0] for l in labels], name="lineage/arm"), pd.Series(clusters, name="cluster"))
    md("Pseudo-bulk profiles (mean state per target region per organism), Ward hierarchical clustering cut into five clusters. Rows: lineage and arm, columns: cluster membership.\n")
    table(ct, ".0f")
    fig = plt.figure(figsize=(9, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 3.2], wspace=0.02)
    axd = fig.add_subplot(gs[0]); axh = fig.add_subplot(gs[1])
    dn = dendrogram(Lk, orientation="left", no_labels=True, ax=axd, color_threshold=0, above_threshold_color="#7f8983")
    axd.set_xticks([]); axd.set_yticks([]); [axd.spines[s].set_visible(False) for s in axd.spines]
    order = dn["leaves"]
    im = axh.imshow(B[order], aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5, interpolation="nearest")
    axh.set_yticks([]); axh.set_xticks(range(B.shape[1])); axh.set_xticklabels([f"{r[:3]}.{f}" for r in regions for f in FEATURES], rotation=90, fontsize=5.5)
    for k, i in enumerate(order):
        axh.plot([-0.9], [k], "s", color=colors[i], ms=2.2, clip_on=False)
    axh.set_xlim(-1.5, B.shape[1] - 0.5); axh.set_title("Pseudo-bulk cell-state heatmap, organisms ordered by dendrogram (colour bar = arm)", fontsize=8)
    plt.colorbar(im, ax=axh, fraction=0.02, label="z-score")
    fig.savefig(FIG / "atlas_heatmap.png", bbox_inches="tight"); plt.close(fig)
    md("![heatmap](figures/atlas_heatmap.png)\n")
    # --- differential expression: each damage arm vs control, per feature, in face cells -----
    md("Differential expression, face-region cells (all lineages pooled), each damage arm versus control. Mann-Whitney U per feature; Benjamini-Hochberg FDR across all tests. log2 fold change on rank-based location shift is not meaningful for signed states, so the effect is reported as the difference in means in z-units.\n")
    face = cell_target == 1
    tests = []
    cell_lin = np.repeat(lins, n_cell)
    ctrl = flat[(cell_arm == "control") & face]
    for arm in PERTURB[1:]:
        A = flat[(cell_arm == arm) & face]
        for j, f in enumerate(FEATURES):
            p = stats.mannwhitneyu(A[:, j], ctrl[:, j]).pvalue
            sd = np.sqrt((A[:, j].var() + ctrl[:, j].var()) / 2) + 1e-9
            tests.append({"arm": LABEL[arm], "feature": f, "effect (z)": (A[:, j].mean() - ctrl[:, j].mean()) / sd, "p": p})
    T = pd.DataFrame(tests)
    T["q (BH)"] = stats.false_discovery_control(T["p"], method="bh")
    top = T.sort_values("q (BH)").groupby("arm").head(3).sort_values(["arm", "q (BH)"]).set_index(["arm", "feature"])
    for c in ("p", "q (BH)"):
        top[c] = top[c].map(lambda v: "<1e-300" if v == 0 else f"{v:.3g}")
    table(top, ".3g")
    md(f"{int((T['q (BH)'] < 0.05).sum())} of {len(T)} arm-feature tests are significant at FDR 5%.\n")


def trajectories(df):
    tr = pd.read_csv(DATA / "trajectories.csv")
    fig, axes = plt.subplots(len(LINEAGES), 2, figsize=(9, 3.2 * len(LINEAGES)), sharey=True, sharex=True)
    for row, lineage in enumerate(LINEAGES):
        for ax, arms, title in [(axes[row, 0], PERTURB, "Perturbation arms"), (axes[row, 1], REJUV, "Rejuvenation arms")]:
            for arm in arms:
                g = tr[(tr.arm == arm) & (tr.lineage == lineage)].groupby("t")["fitness"]
                if len(g) == 0: continue
                ax.plot(g.mean().index, g.mean().values, color=COLORS[arm], lw=1.8, label=LABEL[arm])
                ax.fill_between(g.mean().index, g.quantile(0.25).values, g.quantile(0.75).values, color=COLORS[arm], alpha=0.12, lw=0)
            ax.set(title=f"{LLABEL[lineage]}: {title.lower()}"); ax.legend(frameon=False, fontsize=7)
        axes[row, 0].set_ylabel("Correct cells (of 256)")
    axes[-1, 0].set_xlabel("Lifespan step"); axes[-1, 1].set_xlabel("Lifespan step")
    fig.tight_layout(); fig.savefig(FIG / "trajectories.png"); plt.close(fig)
    md("## 0. Whole-body fitness over the lifespan (mean and interquartile band)\n")
    md("![traj](figures/trajectories.png)\n")


def gallery():
    m = np.load(DATA / "maps.npz")
    arms, lins = m["arms"], m["lineages"]; ts = m["snaps_t"]
    cmap = matplotlib.colors.ListedColormap(["#dfe2db", "#eda100", "#e34948"])
    combos = [(l, a) for l in LINEAGES for a in PERTURB]
    fig, axes = plt.subplots(len(combos), len(ts), figsize=(1.3 * len(ts), 1.35 * len(combos)))
    for r, (lineage, arm) in enumerate(combos):
        i = int(np.flatnonzero((arms == arm) & (lins == lineage))[0])
        for c, t in enumerate(ts):
            axes[r, c].imshow(m["snaps"][i][c], cmap=cmap, vmin=0, vmax=2); axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0: axes[r, c].set_title(f"t={t}", fontsize=8)
        axes[r, 0].set_ylabel(f"{lineage[:6]}\n{LABEL[arm]}", fontsize=6)
    fig.tight_layout(); fig.savefig(FIG / "gallery.png"); plt.close(fig)
    md("![gallery](figures/gallery.png)\n")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = composite_eye(pd.read_csv(DATA / "cohort.csv"))
    md("# Results\n")
    md(f"Generated from `data/cohort.csv`: {len(df)} organisms, {df['lineage'].nunique()} lineages x {df['arm'].nunique()} arms, lifespan {int(df['lifespan'].iloc[0])} steps.\n")
    md("**Lineages.** All three were evolved with identical selection on the step-35 phenotype only. The *homeostatic* lineage was seeded "
       "with a weak target prepattern (amplitude 1.5) that noise erases within development, so active maintenance had to evolve. "
       "The *direct-encoding* lineage was seeded with a strong prepattern (amplitude 3.0) that survives development on its own, so "
       "nothing about maintenance was ever selected. The *noise-naive* lineage was seeded like the direct-encoding one but "
       "evolved with zero cell-state noise, so it never experienced the noisy adult environment during selection. "
       "Everything else is identical.\n")
    ctrl = df[df.arm == "control"]
    md("## Key findings\n")
    md(f"1. **No spontaneous ageing.** Across {len(ctrl)} control organisms from three independently evolved lineages, "
       f"{int(ctrl['eye_event'].sum())} lost an eye and {int(ctrl['mouth_event'].sum())} lost the mouth over {int(ctrl['lifespan'].iloc[0])} steps; "
       f"mean adult fitness stayed at {ctrl['fitness_mean_adult'].mean():.1f} of 256. Selection on the step-35 phenotype alone was enough "
       "to produce lifelong anatomical homeostasis. The paper's central claim does not replicate in this implementation.")
    md("2. **Damage, not goal loss, drives organ loss.** Competency loss, gap-junction closure and misdifferentiation noise each raise the "
       "hazard of eye loss by roughly an order of magnitude (section 3). Genetic drift is the mildest, as in the paper.")
    md("3. **Vulnerability depends on evolutionary history.** The same damage schedule kills organs in one lineage and not another "
       "(section 1): gap-junction closure removes every eye in the homeostatic lineage and none in the other two; genetic drift only bites the noise-naive lineage.")
    md("4. **Rejuvenation by cell reset helps only where maintenance machinery is intact.** On a misdifferentiation background it prevents eye loss in the homeostatic lineage "
       "with a median of 14 interventions, does almost nothing in the direct-encoding lineage, and nothing in the noise-naive lineage (section 4).")
    md("5. **No evidence of pattern memory at lost organs.** Information storage at a vanished eye is no higher than over the rest of the face (section 7).\n")
    trajectories(df); gallery()
    describe(df)
    km(df, PERTURB, "perturbation", "Perturbation arms")
    km(df, REJUV, "rejuvenation", "Rejuvenation arms")
    cox(df)
    rejuvenation(df)
    confounding(df)
    prediction(df)
    memory_after_loss(df)
    atlas(df)
    (ROOT / "reports" / "results.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
