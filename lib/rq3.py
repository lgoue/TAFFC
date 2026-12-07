# -*- coding: utf-8 -*-
"""
RQ3 (paper "Graphs as a Judge", section VI.D): can an evaluator replace a human rater?

* Pooled alternative annotator test (Calderon et al., 2025): for every rating of a transcript, the
  rater is left out; the rater's 3-point rating and the evaluator's label are compared with the MEAN
  3-point rating of the remaining raters (absolute distance). The advantage probability of the
  evaluator is the share of (rater, transcript) pairs where it is at least as close as the left-out
  rater, and conversely for the rater. Non-inferior when the one-sided 95% bootstrap bound of
  (rater's - evaluator's advantage) is below epsilon; the bootstrap resamples raters and transcripts
  (crossed). With several draws (I, P), the advantages are averaged over the draws.
* Spearman correlation between the label and the mean 7-point rating of each transcript; paired
  bootstrap over transcripts and draws for differences between evaluators.
* Human ceiling: Spearman-Brown reliability of the mean rating, sqrt of it.

Used by ``examples/rq3_replace_rater.ipynb``.
"""

import krippendorff
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y = x[keep], y[keep]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(spearmanr(x, y)[0])


#%% Leave-one-rater-out pairs

def rater_pairs(ratings, transcripts_in_scope, value="rating_3pt"):
    """One row per rating of a transcript in scope with at least two ratings: the rater, the
    transcript, the rater's value and the mean value of the OTHER raters of the transcript; the
    human distance |rating - rest mean|."""
    r = ratings[ratings["transcript_id"].isin(transcripts_in_scope)].copy()
    g = r.groupby("transcript_id")[value]
    n = g.transform("count")
    r = r[n >= 2].copy()
    n = r.groupby("transcript_id")[value].transform("count")
    r["rest_mean"] = (r.groupby("transcript_id")[value].transform("sum") - r[value]) / (n - 1)
    r["d_human"] = (r[value] - r["rest_mean"]).abs()
    return r[["participant_id", "transcript_id", value, "rest_mean", "d_human"]].reset_index(drop=True)


def bootstrap_weights(pairs, n_boot, seed):
    """(n_boot x pairs) weights of a crossed bootstrap: raters and transcripts resampled with
    replacement; a pair enters (draws of its rater) x (draws of its transcript) times."""
    rng = np.random.default_rng(seed)
    p_codes, raters = pd.factorize(pairs["participant_id"])
    t_codes, transcripts = pd.factorize(pairs["transcript_id"])
    W = np.empty((n_boot, len(pairs)), dtype=np.float32)
    for b in range(n_boot):
        wp = np.bincount(rng.integers(0, len(raters), len(raters)), minlength=len(raters))
        wt = np.bincount(rng.integers(0, len(transcripts), len(transcripts)), minlength=len(transcripts))
        W[b] = wp[p_codes] * wt[t_codes]
    return W


def advantage(pairs, labels_by_draw, weights, epsilon=0.1, level=0.05):
    """Pooled alt-test of one evaluator. ``labels_by_draw``: {draw: Series transcript_id -> label}
    (one entry for a single run); a pair counts in a draw if its transcript has a label there.
    Returns a dict: rho_aut and rho_hum (mean over draws), diff = rho_hum - rho_aut, its one-sided
    upper bound, the bootstrap p of diff >= epsilon, non_inferior, pairs per draw."""
    d_h = pairs["d_human"].to_numpy(float)
    W_a, W_h, M = [], [], []
    for _, labels in sorted(labels_by_draw.items(), key=lambda kv: str(kv[0])):
        lab = pairs["transcript_id"].map(labels).to_numpy(float)
        mask = ~np.isnan(lab)
        d_a = np.abs(lab - pairs["rest_mean"].to_numpy(float))
        W_a.append(np.where(mask, d_a <= d_h, 0.0))
        W_h.append(np.where(mask, d_h <= d_a, 0.0))
        M.append(mask.astype(float))
    W_a, W_h, M = np.array(W_a), np.array(W_h), np.array(M)          # draws x pairs
    with np.errstate(invalid="ignore", divide="ignore"):
        rho_a = (W_a.sum(1) / M.sum(1))
        rho_h = (W_h.sum(1) / M.sum(1))
        den = weights @ M.T                                             # boot x draws
        boot_a = np.nanmean((weights @ W_a.T) / den, axis=1)
        boot_h = np.nanmean((weights @ W_h.T) / den, axis=1)
    diff_boot = boot_h - boot_a
    upper = float(np.nanpercentile(diff_boot, 100 * (1 - level)))
    return {"rho_aut": float(np.nanmean(rho_a)), "rho_hum": float(np.nanmean(rho_h)),
            "diff": float(np.nanmean(rho_h) - np.nanmean(rho_a)), "diff upper": upper,
            "p": float(np.nanmean(diff_boot >= epsilon)), "non_inferior": bool(upper < epsilon),
            "rho_aut low": float(np.nanpercentile(boot_a, 2.5)), "rho_aut high": float(np.nanpercentile(boot_a, 97.5)),
            "pairs per draw": float(M.sum(1).mean()), "draws": len(labels_by_draw)}


def winning_rate(pairs, labels, epsilon=0.1, q=0.05, min_instances=5):
    """Per-rater alt-test (annex option): for each rater with at least ``min_instances`` transcripts,
    one-sided Wilcoxon test that mean(W_hum - W_aut) < epsilon over the rater's transcripts;
    Benjamini-Yekutieli correction; omega = share of raters for which the null is rejected.
    ``labels``: Series transcript_id -> label (one draw)."""
    from agreement import by_procedure
    lab = pairs["transcript_id"].map(labels).to_numpy(float)
    keep = ~np.isnan(lab)
    p = pairs[keep].assign(d_a=np.abs(lab[keep] - pairs.loc[keep, "rest_mean"].to_numpy(float)))
    p["diff"] = (p["d_human"] <= p["d_a"]).astype(float) - (p["d_a"] <= p["d_human"]).astype(float)
    rows = []
    for rater, part in p.groupby("participant_id"):
        if len(part) < min_instances:
            continue
        shifted = part["diff"].to_numpy() - epsilon
        pv = wilcoxon(shifted, alternative="less").pvalue if np.any(shifted != 0) else 1.0
        rows.append({"rater": rater, "instances": len(part), "p": pv})
    rows = pd.DataFrame(rows)
    if rows.empty:
        return np.nan, rows
    rejected = by_procedure(rows["p"].to_numpy(), q)
    rows["wins"] = [k in rejected for k in range(len(rows))]
    return float(rows["wins"].mean()), rows


#%% Correlation with the mean rating

def rho_mean_rating(labels_by_draw, mean_rating):
    """Spearman(label, mean 7-point rating) per draw over the transcripts labeled in that draw."""
    out = {}
    for draw, labels in labels_by_draw.items():
        common = labels.dropna().index.intersection(mean_rating.index)
        out[draw] = spearman(labels.loc[common], mean_rating.loc[common])
    return out


def paired_rho_difference(labels_a, labels_b, mean_rating, n_boot, seed):
    """Difference rho(a) - rho(b) (means over draws) with a paired bootstrap: the transcripts are
    resampled (the same for both evaluators) and the draws of each evaluator are resampled."""
    rng = np.random.default_rng(seed)
    transcripts = mean_rating.index.to_numpy()
    point = np.nanmean(list(rho_mean_rating(labels_a, mean_rating).values())) - \
        np.nanmean(list(rho_mean_rating(labels_b, mean_rating).values()))
    draws_a, draws_b = list(labels_a), list(labels_b)
    boot = np.empty(n_boot)
    for k in range(n_boot):
        sample = transcripts[rng.integers(0, len(transcripts), len(transcripts))]
        m = mean_rating.loc[sample].to_numpy(float)
        values = []
        for labels, draws in ((labels_a, draws_a), (labels_b, draws_b)):
            chosen = [draws[i] for i in rng.integers(0, len(draws), len(draws))]
            rs = [spearman(labels[d].reindex(sample).to_numpy(float), m) for d in chosen]
            values.append(np.nanmean(rs) if not np.all(np.isnan(rs)) else np.nan)
        boot[k] = values[0] - values[1]
    low, high = np.nanpercentile(boot, [2.5, 97.5])
    return point, low, high, float(np.nanmean(boot <= 0))


#%% Human ceiling

def human_ceiling(ratings, transcripts_in_scope, value="likert_mean", k_mean="harmonic"):
    """Interval Krippendorff's alpha of the ratings (raters x transcripts), the mean number of
    ratings per transcript k (harmonic or arithmetic), the Spearman-Brown reliability of the mean
    rating and the highest attainable correlation sqrt(reliability)."""
    r = ratings[ratings["transcript_id"].isin(transcripts_in_scope)]
    table = r.pivot_table(index="participant_id", columns="transcript_id", values=value, aggfunc="mean")
    table = table.loc[:, table.notna().sum() >= 2]
    alpha = float(krippendorff.alpha(reliability_data=table.to_numpy(float), level_of_measurement="interval"))
    n = table.notna().sum().to_numpy(float)
    k_h, k_a = len(n) / (1 / n).sum(), n.mean()
    k = k_h if k_mean == "harmonic" else k_a
    reliability = k * alpha / (1 + (k - 1) * alpha) if alpha > 0 else np.nan
    return {"alpha": alpha, "k (harmonic)": k_h, "k (arithmetic)": k_a, "k used": k, "transcripts": table.shape[1],
            "reliability": reliability, "ceiling": float(np.sqrt(reliability)) if reliability > 0 else np.nan}
