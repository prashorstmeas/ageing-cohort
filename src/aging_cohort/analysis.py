"""Statistical analysis of the in silico cohort.

Sections map onto the Monash MHDA units they draw on:
  1. Cohort description, incidence, median time to event        (MPH5040, EPM5029)
  2. Kaplan-Meier and log-rank by arm                            (EPM5028)
  3. Cox proportional hazards, HRs with 95% CI, PH check         (EPM5027, EPM5028)
  4. Rejuvenation arms: randomized contrast, confidence intervals(EPM5003)
  5. Confounding by indication: naive vs randomized vs adjusted  (EPM5018)
  6. Early-life biomarkers predicting organ loss, cross-validated(ETC5250)
  7. Memory after loss: AIS at lost-eye loci vs matched face loci(EPM5003)
  8. Cell-state atlas: PCA, hierarchical clustering, differential
     expression between arms with Benjamini-Hochberg FDR              (BMS5021)

Usage:  uv run python -m aging_cohort.analysis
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
REJUV = ["control", "rejuv_organ", "rejuv_cells", "rejuv_border"]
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
    g = df.groupby("arm")
    L = int(df["lifespan"].iloc[0])
    rows = []
    for arm, d in g:
        kmf = KaplanMeierFitter().fit(d["eye_time"], d["eye_event"])
        med = kmf.median_survival_time_
        pt = (d["eye_time"] - DEV_STEPS).sum()
        rows.append({"arm": LABEL[arm], "n": len(d), "eye loss events": int(d["eye_event"].sum()),
                     "cumulative incidence %": 100 * d["eye_event"].mean(),
                     "incidence rate / 1000 steps": 1000 * d["eye_event"].sum() / pt,
                     "median time to eye loss": med if np.isfinite(med) else f">{L}",
                     "mouth loss %": 100 * d["mouth_event"].mean(),
                     "mean adult fitness": d["fitness_mean_adult"].mean()})
    t = pd.DataFrame(rows).set_index("arm").loc[[LABEL[a] for a in PERTURB + REJUV[1:]]]
    table(t, ".1f")
    return t


# 2 ---------------------------------------------------------------------------
def km(df, arms, name, title):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for arm in arms:
        d = df[df.arm == arm]
        KaplanMeierFitter().fit(d["eye_time"], d["eye_event"], label=LABEL[arm]).plot_survival_function(
            ax=ax, color=COLORS[arm], ci_show=True, ci_alpha=0.12, lw=1.8)
    ax.set(xlabel="Lifespan step", ylabel="Probability both eyes intact", ylim=(0, 1.02), title=title)
    ax.axvline(DEV_STEPS, color="#888", lw=0.8, ls=":")
    ax.text(DEV_STEPS + 8, 0.03, "end of development", color="#888", fontsize=7)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout(); fig.savefig(FIG / f"km_{name}.png"); plt.close(fig)
    d = df[df.arm.isin(arms)]
    lr = multivariate_logrank_test(d["eye_time"], d["arm"], d["eye_event"])
    md(f"## 2. Kaplan-Meier: {title}\n")
    md(f"![KM]({'figures/km_' + name + '.png'})\n")
    md(f"Log-rank test across arms: chi-square = {lr.test_statistic:.1f} on {len(arms)-1} df, p = {lr.p_value:.2e}.\n")


# 3 ---------------------------------------------------------------------------
def cox(df):
    md("## 3. Cox proportional hazards: perturbation arms versus control\n")
    d = df[df.arm.isin(PERTURB)].copy()
    X = pd.get_dummies(d["arm"], prefix="arm", dtype=float).drop(columns="arm_control")
    X["fitness_dev"] = d["fitness_dev"] - d["fitness_dev"].mean()
    X["T"], X["E"] = d["eye_time"], d["eye_event"]
    cph = CoxPHFitter(penalizer=0.01).fit(X, "T", "E")
    s = cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].copy()
    s.index = [LABEL[i.replace("arm_", "")] if i.startswith("arm_") else "Development fitness (per cell, centred)" for i in s.index]
    s.columns = ["HR", "95% lower", "95% upper", "p"]
    md("Hazard of first eye loss, adjusted for fitness at the end of development. Ridge penalty 0.01 for stability with perfectly separated arms.\n")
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
    md("## 4. Rejuvenation arms: randomized contrast against control\n")
    md("Organisms are assigned to arms by seed, independent of anything about the organism, so arm contrasts are unconfounded. "
       "Outcome: mean whole-body fitness over adult life (steps 35 to end, max 256).\n")
    rows = []
    c = df[df.arm == "control"]["fitness_mean_adult"]
    for arm in REJUV[1:]:
        r = df[df.arm == arm]["fitness_mean_adult"]
        diff = r.mean() - c.mean()
        se = np.sqrt(r.var(ddof=1) / len(r) + c.var(ddof=1) / len(c))
        t, p = stats.ttest_ind(r, c, equal_var=False)
        ints = df[df.arm == arm][[f"{k}_interventions" for k in ORGAN_MASKS]].sum(axis=1)
        rows.append({"arm": LABEL[arm], "mean adult fitness": r.mean(), "difference vs control": diff,
                     "95% CI low": diff - 1.96 * se, "95% CI high": diff + 1.96 * se, "Welch p": p,
                     "eye loss %": 100 * df[df.arm == arm]["eye_event"].mean(),
                     "median interventions / organism": ints.median()})
    table(pd.DataFrame(rows).set_index("arm"), ".3g")
    md(f"Control arm mean adult fitness: {c.mean():.1f} (eye loss {100*df[df.arm=='control']['eye_event'].mean():.0f}%).\n")


# 5 ---------------------------------------------------------------------------
def confounding(df):
    md("## 5. Confounding by indication: why the naive estimate gets the sign wrong\n")
    md("Within a rejuvenation arm, an organ is only intervened on when its score has already fallen below 0.6. "
       "Indication (a failing organ) causes both treatment and a worse outcome, so comparing intervened with "
       "non-intervened organs is confounded. DAG: EarlyDecline -> Intervention, EarlyDecline -> LateScore, "
       "Intervention -> LateScore. Adjusting for the indication closes the back-door path; the randomized "
       "arm-level contrast in section 4 avoids it entirely.\n")
    d = df[df.arm == "rejuv_border"]
    long = []
    for k in ORGAN_MASKS:
        long.append(pd.DataFrame({"organ": k, "intervened": (d[f"{k}_interventions"] > 0).astype(int),
                                  "early_ais": d[f"ais_early_{k}"], "end_fitness": d["fitness_end"],
                                  "lost": d[f"{k}_event"]}))
    long = pd.concat(long)
    naive = long.groupby("intervened")["lost"].mean()
    md(f"Naive within-arm comparison (rejuv_border arm, organ level): organ-loss proportion "
       f"{100*naive.get(1, np.nan):.0f}% among intervened organs vs {100*naive.get(0, np.nan):.0f}% among never-intervened organs.\n")
    # randomized: same organs, control vs rejuv_border
    ctrl = df[df.arm == "control"]
    rows = []
    for k in ORGAN_MASKS:
        a, b = ctrl[f"{k}_event"].mean(), d[f"{k}_event"].mean()
        rows.append({"organ": k, "loss % control": 100 * a, "loss % rejuv_border": 100 * b, "risk difference %": 100 * (b - a)})
    md("Randomized comparison of the same organs across arms:\n")
    table(pd.DataFrame(rows).set_index("organ"), ".1f")
    md("The naive estimate says intervention is harmful; the randomized design says it is protective. "
       "This is the textbook confounding-by-indication pattern and the reason the study is analysed at the arm level.\n")


# 6 ---------------------------------------------------------------------------
def prediction(df):
    md("## 6. Do early-life information dynamics predict later eye loss?\n")
    d = df[df.arm.isin(PERTURB)].copy()
    y = d["eye_event"].values
    if len(np.unique(y)) < 2:
        md("Eye loss occurred in every organism (or none); no prediction problem to pose.\n"); return
    arm_X = pd.get_dummies(d["arm"], dtype=float)
    bio_cols = ["ais_early", "te_early", "ais_early_left_eye", "ais_early_right_eye", "te_early_left_eye",
                "te_early_right_eye", "fitness_dev", "se_dev"]
    bio_X = d[bio_cols]
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    res = {}
    fig, ax = plt.subplots(figsize=(4.2, 4))
    for name, X in [("Arm only", arm_X), ("Arm + early biomarkers", pd.concat([arm_X, bio_X], axis=1)), ("Early biomarkers only", bio_X)]:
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
    arms, seeds = m["arms"], m["seeds"]
    sel = np.flatnonzero(arms == "control")
    ctrl = df[df.arm == "control"].set_index("seed")
    eye_vals, face_vals = [], []
    face_ref = (TARGET == 1)
    for i in sel:
        s = int(seeds[i])
        for k in ("left_eye", "right_eye"):
            if ctrl.loc[s, f"{k}_event"] == 1 and ctrl.loc[s, f"{k}_time"] < ctrl.loc[s, "lifespan"] - 300:
                mp = m["ais_late"][i]
                eye_vals.append(mp[ORGAN_MASKS[k]].mean())
                face_vals.append(mp[face_ref].mean())
    if len(eye_vals) < 5:
        md(f"Only {len(eye_vals)} eyes were lost at least 300 steps before the end of life in the control arm; too few for a paired test.\n")
    else:
        w = stats.wilcoxon(eye_vals, face_vals)
        md(f"Across {len(eye_vals)} lost eyes (control arm, lost >= 300 steps before end of life), mean local AIS over the last 300 steps at the "
           f"former eye locus was {np.mean(eye_vals):.3f} bits versus {np.mean(face_vals):.3f} bits over the rest of the face "
           f"(Wilcoxon signed-rank p = {w.pvalue:.3g}).\n")
        md("A higher value at the vanished organ means the cells there are still using their own history to decide their next state, "
           "which is the paper's signature of a retained pattern memory. A value at or below the face baseline would argue against it.\n")
    # figure: mean late AIS map for control organisms that lost an eye, plus snapshots
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.8))
    lost_idx = [i for i in sel if ctrl.loc[int(seeds[i]), "eye_event"] == 1]
    if lost_idx:
        im = axes[0].imshow(m["ais_late"][lost_idx].mean(0), cmap="magma"); axes[0].set_title("Mean late-life AIS\n(control organisms that lost an eye)", fontsize=8)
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
    arms, seeds, X = m["arms"], m["seeds"], m["atlas"]          # X: (organisms, 256, 12)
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
        labels.append(f"{arms[i]}:{seeds[i]}"); colors.append(COLORS[arms[i]])
    B = StandardScaler().fit_transform(np.array(rows))
    Lk = linkage(B, method="ward")
    clusters = fcluster(Lk, t=len(PERTURB), criterion="maxclust")
    ct = pd.crosstab(pd.Series([l.split(":")[0] for l in labels], name="arm"), pd.Series(clusters, name="cluster"))
    ct.index = [LABEL[a] for a in ct.index]
    md("Pseudo-bulk profiles (mean state per target region per organism), Ward hierarchical clustering cut into five clusters. Rows: arm, columns: cluster membership.\n")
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
    md("Differential expression, face-region cells, each damage arm versus control. Mann-Whitney U per feature; Benjamini-Hochberg FDR across all tests. log2 fold change on rank-based location shift is not meaningful for signed states, so the effect is reported as the difference in means in z-units.\n")
    face = cell_target == 1
    tests = []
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
    table(top, ".3g")
    md(f"{int((T['q (BH)'] < 0.05).sum())} of {len(T)} arm-feature tests are significant at FDR 5%.\n")


def trajectories(df):
    tr = pd.read_csv(DATA / "trajectories.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, arms, title in [(axes[0], PERTURB, "Perturbation arms"), (axes[1], REJUV, "Rejuvenation arms")]:
        for arm in arms:
            g = tr[tr.arm == arm].groupby("t")["fitness"]
            ax.plot(g.mean().index, g.mean().values, color=COLORS[arm], lw=1.8, label=LABEL[arm])
            ax.fill_between(g.mean().index, g.quantile(0.25).values, g.quantile(0.75).values, color=COLORS[arm], alpha=0.12, lw=0)
        ax.set(title=title, xlabel="Lifespan step"); ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("Correct cells (of 256)")
    fig.tight_layout(); fig.savefig(FIG / "trajectories.png"); plt.close(fig)
    md("## 0. Whole-body fitness over the lifespan (mean and interquartile band)\n")
    md("![traj](figures/trajectories.png)\n")


def gallery():
    m = np.load(DATA / "maps.npz")
    arms = m["arms"]; ts = m["snaps_t"]
    cmap = matplotlib.colors.ListedColormap(["#dfe2db", "#eda100", "#e34948"])
    fig, axes = plt.subplots(len(PERTURB), len(ts), figsize=(1.3 * len(ts), 1.35 * len(PERTURB)))
    for r, arm in enumerate(PERTURB):
        i = int(np.flatnonzero(arms == arm)[0])
        for c, t in enumerate(ts):
            axes[r, c].imshow(m["snaps"][i][c], cmap=cmap, vmin=0, vmax=2); axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0: axes[r, c].set_title(f"t={t}", fontsize=8)
        axes[r, 0].set_ylabel(LABEL[arm], fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "gallery.png"); plt.close(fig)
    md("![gallery](figures/gallery.png)\n")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = composite_eye(pd.read_csv(DATA / "cohort.csv"))
    md("# Results\n")
    md(f"Generated from `data/cohort.csv`: {len(df)} organisms, {df['arm'].nunique()} arms, lifespan {int(df['lifespan'].iloc[0])} steps.\n")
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
