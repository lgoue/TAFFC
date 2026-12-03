# -*- coding: utf-8 -*-
"""
RQ2 (paper "Graphs as a Judge", section VI.B): does each automatic evaluator reach the same
verdict as the humans on whether each generator produces distinct levels (Low / Medium / High)?

A cell is (generator, dimension, pair of requested levels), the pairs being L-M, M-H and L-H
(18 cells). In each cell, Cliff's delta between the observations at the two requested levels
(humans: one observation = one rating; automatic: one observation = one transcript's label)
gives the verdict "distinguished" when delta >= 0.33.

Used by ``examples/rq2_verdicts.ipynb``.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

LEVELS = (1, 2, 3)
PAIRS = (("L-M", 1, 2), ("M-H", 2, 3), ("L-H", 1, 3))
THRESHOLD = 0.33


#%% Reusable statistics

def cliffs_delta(x_low, x_high):
    """Cliff's delta P(X_high > X_low) - P(X_high < X_low) over all pairs (one value of each
    group); positive when the higher requested level is perceived or labeled higher. NaN when a
    group is empty. O((n + m) log n) with sorting, so that it can be bootstrapped."""
    a = np.sort(np.asarray(x_low, float))
    b = np.asarray(x_high, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    below = np.searchsorted(a, b, side="left")           # values of a strictly below each b
    above = len(a) - np.searchsorted(a, b, side="right")  # values of a strictly above each b
    return float((below.sum() - above.sum()) / (len(a) * len(b)))


def verdict(delta, thr=THRESHOLD):
    """'distinguished' when delta >= thr, 'not distinguished' otherwise; NaN when delta is NaN."""
    if delta is None or pd.isna(delta):
        return np.nan
    return "distinguished" if delta >= thr else "not distinguished"


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y = x[keep], y[keep]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(spearmanr(x, y)[0])


def bootstrap_ci(statistic, n_units, n_boot, seed, level=0.95):
    """Percentile CI of ``statistic(indices)`` over ``n_boot`` resamples (with replacement) of
    ``n_units`` units. Returns (low, high, the bootstrap values)."""
    rng = np.random.default_rng(seed)
    values = np.array([statistic(rng.integers(0, n_units, n_units)) for _ in range(n_boot)], float)
    tail = 100 * (1 - level) / 2
    finite = values[~np.isnan(values)]
    low, high = np.percentile(finite, [tail, 100 - tail]) if len(finite) else (np.nan, np.nan)
    return low, high, values


def fmt(value, signed=False, minus="-"):
    """.44 / -.05 (two decimals, no leading zero); '--' for NaN."""
    if value is None or pd.isna(value):
        return "--"
    text = f"{value:.2f}"
    negative = text.startswith("-")
    text = text.lstrip("-")
    if text.startswith("0."):
        text = text[1:]
    if negative and text.strip(".0") != "":
        return minus + text
    return ("+" if signed and value > 0 else "") + text


#%% Human side

def human_cells(ratings, generators, value_columns):
    """delta^Hum per cell and rho^Hum per (generator, dimension), for each value column (e.g.
    rating_3pt and likert_mean), on the individual ratings. ``ratings``: generator, dimension,
    instructed_level and the value columns, one row per rating."""
    cells, rhos = [], []
    for dimension, part in ratings.groupby("dimension"):
        for g in generators:
            sub = part[part["generator"] == g]
            for column in value_columns:
                for name, a, b in PAIRS:
                    x_a = sub.loc[sub["instructed_level"] == a, column]
                    x_b = sub.loc[sub["instructed_level"] == b, column]
                    d = cliffs_delta(x_a, x_b)
                    cells.append({"generator": g, "dimension": dimension, "pair": name, "scale": column, "delta": d,
                                  "verdict": verdict(d), "n_low": int(x_a.notna().sum()), "n_high": int(x_b.notna().sum()),
                                  "transcripts": sub.loc[sub["instructed_level"].isin([a, b]), "transcript_id"].nunique()})
                rhos.append({"generator": g, "dimension": dimension, "scale": column,
                             "rho": spearman(sub["instructed_level"], sub[column]), "n_ratings": len(sub)})
    return pd.DataFrame(cells), pd.DataFrame(rhos)


def human_bootstrap(ratings, generators, value_columns, n_boot, seed):
    """Two-level bootstrap per dimension: participants AND transcripts are resampled with
    replacement (crossed); a rating enters as many times as (draws of its participant) x (draws of
    its transcript). Returns the 95% CIs of every delta and rho (DataFrames keyed like
    ``human_cells``)."""
    cell_rows, rho_rows = [], []
    for d_index, (dimension, part) in enumerate(ratings.groupby("dimension")):
        part = part.reset_index(drop=True)
        p_codes, participants = pd.factorize(part["participant_id"])
        t_codes, transcripts = pd.factorize(part["transcript_id"])
        gen = part["generator"].to_numpy()
        lvl = part["instructed_level"].to_numpy()
        values = {c: part[c].to_numpy(float) for c in value_columns}
        rng = np.random.default_rng([seed, d_index])
        keys = [(g, c, name) for g in generators for c in value_columns for name, _, _ in PAIRS]
        boot_d = {k: np.empty(n_boot) for k in keys}
        boot_r = {(g, c): np.empty(n_boot) for g in generators for c in value_columns}
        masks = {(g, l): (gen == g) & (lvl == l) for g in generators for l in LEVELS}
        for b in range(n_boot):
            wp = np.bincount(rng.integers(0, len(participants), len(participants)), minlength=len(participants))
            wt = np.bincount(rng.integers(0, len(transcripts), len(transcripts)), minlength=len(transcripts))
            w = wp[p_codes] * wt[t_codes]
            for g in generators:
                in_g = gen == g
                for c in value_columns:
                    v = values[c]
                    for name, a, hi in PAIRS:
                        boot_d[(g, c, name)][b] = cliffs_delta(np.repeat(v[masks[(g, a)]], w[masks[(g, a)]]),
                                                               np.repeat(v[masks[(g, hi)]], w[masks[(g, hi)]]))
                    boot_r[(g, c)][b] = spearman(np.repeat(lvl[in_g], w[in_g]), np.repeat(v[in_g], w[in_g]))
        for (g, c, name), vals in boot_d.items():
            low, high = _pct(vals)
            cell_rows.append({"generator": g, "dimension": dimension, "pair": name, "scale": c,
                              "delta low": low, "delta high": high})
        for (g, c), vals in boot_r.items():
            low, high = _pct(vals)
            rho_rows.append({"generator": g, "dimension": dimension, "scale": c, "rho low": low, "rho high": high})
    return pd.DataFrame(cell_rows), pd.DataFrame(rho_rows)


def _pct(values, level=0.95):
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    tail = 100 * (1 - level) / 2
    return tuple(np.percentile(values, [tail, 100 - tail])) if len(values) else (np.nan, np.nan)


#%% Automatic side

def auto_draw_cells(labels, generators):
    """delta^Aut per (evaluator, draw, cell) and rho^Aut per (evaluator, draw, generator, dimension),
    one observation = one transcript. ``labels``: evaluator, draw (NaN for U), transcript_id,
    generator, dimension, instructed_level, label."""
    labels = labels.assign(draw=labels["draw"].fillna(-1))
    cells, rhos = [], []
    for (evaluator, dimension, draw), part in labels.groupby(["evaluator", "dimension", "draw"]):
        for g in generators:
            sub = part[part["generator"] == g]
            for name, a, b in PAIRS:
                x_a = sub.loc[sub["instructed_level"] == a, "label"]
                x_b = sub.loc[sub["instructed_level"] == b, "label"]
                d = cliffs_delta(x_a, x_b)
                cells.append({"evaluator": evaluator, "dimension": dimension, "draw": draw, "generator": g, "pair": name,
                              "delta": d, "verdict": verdict(d), "n_low": int(x_a.notna().sum()),
                              "n_high": int(x_b.notna().sum())})
            rhos.append({"evaluator": evaluator, "dimension": dimension, "draw": draw, "generator": g,
                         "rho": spearman(sub["instructed_level"], sub["label"]), "n_transcripts": int(sub["label"].notna().sum())})
    return pd.DataFrame(cells), pd.DataFrame(rhos)


def aggregate_draws(draw_cells, draw_rhos):
    """Mean over the draws, 95% CI = percentiles 2.5 / 97.5 over the draws (NaN with one run),
    verdict of the mean delta and share of the draws with 'distinguished'."""
    keys = ["evaluator", "dimension", "generator", "pair"]
    g = draw_cells.groupby(keys)
    cells = g["delta"].agg(delta="mean", draws="count").reset_index()
    cells["delta low"] = g["delta"].quantile(0.025).to_numpy()
    cells["delta high"] = g["delta"].quantile(0.975).to_numpy()
    cells.loc[cells["draws"] < 2, ["delta low", "delta high"]] = np.nan
    cells["share distinguished"] = g["verdict"].agg(lambda v: (v == "distinguished").mean()).to_numpy()
    cells["verdict"] = cells["delta"].map(verdict)
    r = draw_rhos.groupby(["evaluator", "dimension", "generator"])
    rhos = r["rho"].agg(rho="mean", draws="count").reset_index()
    rhos["rho low"] = r["rho"].quantile(0.025).to_numpy()
    rhos["rho high"] = r["rho"].quantile(0.975).to_numpy()
    rhos.loc[rhos["draws"] < 2, ["rho low", "rho high"]] = np.nan
    return cells, rhos


def transcript_bootstrap(labels, generators, n_boot, seed):
    """CI of the mean-over-draws delta and rho of ONE evaluator, resampling the transcripts (the same
    resample for every draw). Returns (cells CI, rho CI)."""
    labels = labels.assign(draw=labels["draw"].fillna(-1))
    out_c, out_r = [], []
    for d_index, (dimension, part) in enumerate(labels.groupby("dimension")):
        t_codes, transcripts = pd.factorize(part["transcript_id"])
        part = part.assign(t=t_codes)
        draws = sorted(part["draw"].unique())
        groups = {(dr, g): part[(part["draw"] == dr) & (part["generator"] == g)] for dr in draws for g in generators}
        arrays = {k: (v["t"].to_numpy(), v["instructed_level"].to_numpy(), v["label"].to_numpy(float))
                  for k, v in groups.items()}
        rng = np.random.default_rng([seed, d_index])
        boot_d = {(g, n): np.empty(n_boot) for g in generators for n, _, _ in PAIRS}
        boot_r = {g: np.empty(n_boot) for g in generators}
        for b in range(n_boot):
            w = np.bincount(rng.integers(0, len(transcripts), len(transcripts)), minlength=len(transcripts))
            for g in generators:
                ds = {n: [] for n, _, _ in PAIRS}
                rs = []
                for dr in draws:
                    t, lvl, lab = arrays[(dr, g)]
                    ww = w[t]
                    for n, a, hi in PAIRS:
                        ds[n].append(cliffs_delta(np.repeat(lab[lvl == a], ww[lvl == a]), np.repeat(lab[lvl == hi], ww[lvl == hi])))
                    rs.append(spearman(np.repeat(lvl, ww), np.repeat(lab, ww)))
                for n in ds:
                    boot_d[(g, n)][b] = np.nanmean(ds[n]) if not np.all(np.isnan(ds[n])) else np.nan
                boot_r[g][b] = np.nanmean(rs) if not np.all(np.isnan(rs)) else np.nan
        for (g, n), vals in boot_d.items():
            low, high = _pct(vals)
            out_c.append({"dimension": dimension, "generator": g, "pair": n, "delta low (transcripts)": low,
                          "delta high (transcripts)": high})
        for g, vals in boot_r.items():
            low, high = _pct(vals)
            out_r.append({"dimension": dimension, "generator": g, "rho low (transcripts)": low, "rho high (transcripts)": high})
    return pd.DataFrame(out_c), pd.DataFrame(out_r)


#%% Agreement with the humans

def agreement(auto_cells, human_ref, generators, keys=("dimension", "generator", "pair")):
    """Per evaluator: Agr_all (/18) and Agr_<generator> (/6) of ``auto_cells`` (one verdict per
    cell) with ``human_ref`` (human verdicts per cell); r_delta (Spearman between delta^Hum and
    delta^Aut over the cells), |Delta delta| (mean |delta^Hum - delta^Aut|) and the signed bias
    (mean delta^Aut - delta^Hum)."""
    keys = list(keys)
    ref = human_ref[keys + ["delta", "verdict"]].rename(columns={"delta": "delta_hum", "verdict": "verdict_hum"})
    m = auto_cells.merge(ref, on=keys, how="inner")
    m["agree"] = (m["verdict"] == m["verdict_hum"]) & m["verdict"].notna() & m["verdict_hum"].notna()
    rows = []
    for evaluator, part in m.groupby("evaluator", sort=False):
        row = {"evaluator": evaluator, "cells": len(part), "Agr_all": int(part["agree"].sum())}
        for g in generators:
            row[f"Agr_{g}"] = int(part.loc[part["generator"] == g, "agree"].sum())
        row["r_delta"] = spearman(part["delta_hum"], part["delta"])
        row["abs_delta_diff"] = float((part["delta_hum"] - part["delta"]).abs().mean())
        row["bias"] = float((part["delta"] - part["delta_hum"]).mean())
        rows.append(row)
    return pd.DataFrame(rows), m


def agreement_per_draw(draw_cells, human_ref, generators):
    """Agr_all and Agr_<generator> for every draw of every evaluator, then mean and SD over draws."""
    per = []
    for (evaluator, draw), part in draw_cells.groupby(["evaluator", "draw"]):
        a, _ = agreement(part.assign(evaluator=evaluator), human_ref, generators)
        per.append(a.assign(draw=draw)[["evaluator", "draw", "Agr_all", *[f"Agr_{g}" for g in generators]]])
    per = pd.concat(per, ignore_index=True)
    stats = per.groupby("evaluator")[["Agr_all", *[f"Agr_{g}" for g in generators]]].agg(["mean", "std"])
    return per, stats
