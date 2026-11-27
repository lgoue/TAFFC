# -*- coding: utf-8 -*-
"""
Video-level agreement of the methods with the individual human ratings:
Spearman correlation, Krippendorff's ordinal alpha and the Alternative
Annotator Test (alt-test).

The alt-test follows the reference implementation of Calderon, Reichart & Dror,
"The Alternative Annotator Test for LLM-as-a-Judge: How to Statistically Justify
Replacing Human Annotators with LLMs", ACL 2025 (https://github.com/nitaytech/AltTest,
alt_test_example.ipynb, commit 18428b1), with one addition allowed by its FAQ: a
Wilcoxon signed-rank test instead of the t-test for annotators with fewer than 30
instances.
"""

import krippendorff
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_1samp, wilcoxon

from evaluation import LEVELS

INDEX = {level: k for k, level in enumerate(LEVELS)}
DISTANCES = [f"distance_{level}" for level in LEVELS]


#%% Predictions of a method, one per video

def video_predictions(draws, examples, m):
    """One prediction per video from the draws of a per-model notebook, for the examples label
    and the number of examples m (m = 0: unsupervised or zero-shot). Each video is predicted only
    by the draws that do not contain it (held out).

    Returns DataFrame (id, generator, level, expected, n_draws): ``level`` is the level nearest on
    average over the draws when there are distances (FGW, embeddings), else the most frequent level
    (ties: the first of Low, Medium, High); ``expected`` is the mean predicted level (0 = Low,
    2 = High) over the draws, a finer score for correlations.
    """
    part = draws[(draws["examples"] == examples) & (draws["M"] == m) & draws["pred"].isin(LEVELS)]
    if part.empty:
        return pd.DataFrame(columns=["id", "generator", "level", "expected", "n_draws"])
    part = part.assign(index=part["pred"].map(INDEX))
    grouped = part.groupby(["id", "generator"])
    out = grouped["index"].agg(expected="mean", n_draws="size").reset_index()
    if set(DISTANCES) <= set(part.columns) and part[DISTANCES].notna().all().all():
        means = grouped[DISTANCES].mean()
        level = pd.Series(np.array(LEVELS)[means.to_numpy().argmin(axis=1)], index=means.index)
    else:
        votes = part.groupby(["id", "generator"])["pred"].value_counts().unstack().reindex(columns=LEVELS).fillna(0)
        level = pd.Series(np.array(LEVELS)[votes.to_numpy().argmax(axis=1)], index=votes.index)
    return out.merge(level.rename("level").reset_index(), on=["id", "generator"])


#%% Krippendorff's alpha

def ordinal_alpha(matrix):
    """Krippendorff's ordinal alpha of a coders x units matrix of level indices (NaN: missing)."""
    matrix = np.asarray(matrix, dtype=float)
    if np.sum(~np.isnan(matrix)) < 2:
        return np.nan
    return float(krippendorff.alpha(reliability_data=matrix, level_of_measurement="ordinal",
                                    value_domain=list(range(len(LEVELS)))))


def human_matrix(ratings, videos):
    """Raters x videos matrix of the individual ratings (level indices), NaN where not rated."""
    table = ratings.pivot_table(index="rater", columns="video", values="index", aggfunc="first")
    return table.reindex(columns=videos)


def alpha_with_ci(make_matrix, videos, n_bootstrap, seed):
    """Alpha and its 95% CI, resampling the videos (a resampled video keeps all its ratings)."""
    rng = np.random.default_rng(seed)
    videos = np.asarray(videos)
    value = ordinal_alpha(make_matrix(videos))
    boot = []
    for _ in range(n_bootstrap):
        sample = videos[rng.integers(0, len(videos), len(videos))]
        boot.append(ordinal_alpha(make_matrix(sample)))
    low, high = np.nanpercentile(boot, [2.5, 97.5])
    return value, low, high


def resample_columns(table, videos):
    """Columns of ``table`` for a (possibly repeated) list of videos, repeated columns kept apart."""
    out = table.reindex(columns=list(videos))
    out.columns = range(out.shape[1])
    return out.to_numpy(dtype=float)


#%% Alt-test (reference implementation, Calderon, Reichart & Dror, ACL 2025)

def by_procedure(p_values, q):
    """Benjamini-Yekutieli procedure: indices of the rejected hypotheses."""
    p_values = np.array(p_values, dtype=float)
    m = len(p_values)
    sorted_indices = np.argsort(p_values)
    sorted_pvals = p_values[sorted_indices]
    h_m = np.sum(1.0 / np.arange(1, m + 1))
    by_thresholds = (np.arange(1, m + 1) / m) * (q / h_m)
    max_i = -1
    for i in range(m):
        if sorted_pvals[i] <= by_thresholds[i]:
            max_i = i
    if max_i == -1:
        return []
    return list(sorted_indices[:max_i + 1])


def accuracy(pred, annotations):
    return float(np.mean([pred == ann for ann in annotations]))


def neg_rmse(pred, annotations):
    return -1 * float(np.sqrt(np.mean([(pred - ann) ** 2 for ann in annotations])))


def alt_test(llm_annotations, humans_annotations, scoring_function="accuracy", epsilon=0.2, q_fdr=0.05,
             min_humans_per_instance=2, min_instances_per_human=30, small_sample_test=None,
             min_instances_small=10):
    """The alt-test. ``llm_annotations``: {instance: annotation}; ``humans_annotations``:
    {annotator: {instance: annotation}}.

    For each annotator j with at least ``min_instances_per_human`` instances: on each of j's
    instances, the alignment of the method and of j with the other annotators (``accuracy`` or
    ``neg_rmse``); W_llm = 1 if the method aligns at least as well, W_j = 1 if j does; one-sided
    t-test that mean(W_j - W_llm) < epsilon. The p-values are corrected with Benjamini-Yekutieli
    (q_fdr); the winning rate omega is the share of annotators for which the null is rejected; the
    method passes if omega >= 0.5. The advantage probability rho is the mean over annotators of
    mean(W_llm).

    With ``small_sample_test="wilcoxon"``, annotators with ``min_instances_small`` to
    ``min_instances_per_human`` instances are also tested, with a Wilcoxon signed-rank test (the
    FAQ's alternative when the t-test's normality assumption does not hold).

    Returns (omega, rho, details per annotator).
    """
    scoring = {"accuracy": accuracy, "neg_rmse": neg_rmse}.get(scoring_function, scoring_function)

    i_set, h_set = {}, {}
    for h, anns in humans_annotations.items():
        i_set[h] = list(anns.keys())
        for i in anns:
            h_set.setdefault(i, []).append(h)
    keep = {i for i in h_set if len(h_set[i]) >= min_humans_per_instance and i in llm_annotations}
    dropped = len(h_set) - len(keep)
    i_set = {h: [i for i in i_set[h] if i in keep] for h in i_set}
    h_set = {i: h_set[i] for i in h_set if i in keep}

    p_values, advantage_probs, details = [], [], []
    for excluded in humans_annotations:
        instances = [i for i in i_set[excluded] if i in llm_annotations]
        if len(instances) >= min_instances_per_human:
            test = "t-test"
        elif small_sample_test == "wilcoxon" and len(instances) >= min_instances_small:
            test = "wilcoxon"
        else:
            details.append({"annotator": excluded, "instances": len(instances), "test": "skipped"})
            continue
        llm_indicators, excluded_indicators = [], []
        for i in instances:
            remaining = [humans_annotations[h][i] for h in h_set[i] if h != excluded]
            human_score = scoring(humans_annotations[excluded][i], remaining)
            llm_score = scoring(llm_annotations[i], remaining)
            llm_indicators.append(1 if llm_score >= human_score else 0)
            excluded_indicators.append(1 if human_score >= llm_score else 0)
        diff = np.array(excluded_indicators) - np.array(llm_indicators)
        if test == "t-test":
            p = ttest_1samp(diff, epsilon, alternative="less").pvalue
        else:
            shifted = diff - epsilon
            p = wilcoxon(shifted, alternative="less").pvalue if np.any(shifted != 0) else 1.0
        p_values.append(p)
        advantage_probs.append(float(np.mean(llm_indicators)))
        details.append({"annotator": excluded, "instances": len(instances), "test": test, "p": p,
                        "rho_llm": float(np.mean(llm_indicators)), "rho_human": float(np.mean(excluded_indicators))})

    tested = [d for d in details if d["test"] != "skipped"]
    rejected = by_procedure(p_values, q_fdr) if p_values else []
    for k, d in enumerate(tested):
        d["llm wins"] = k in rejected
    omega = len(rejected) / len(tested) if tested else np.nan
    rho = float(np.mean(advantage_probs)) if advantage_probs else np.nan
    details = pd.DataFrame(details)
    details.attrs["dropped instances"] = dropped
    return omega, rho, details


#%% Spearman

def spearman_ci(x, y, n_bootstrap, seed):
    """Spearman correlation and its 95% CI (videos resampled)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = spearmanr(x, y)[0]
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_bootstrap):
        s = rng.integers(0, len(x), len(x))
        boot.append(spearmanr(x[s], y[s])[0])
    low, high = np.nanpercentile(boot, [2.5, 97.5])
    return rho, low, high
