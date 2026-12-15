# -*- coding: utf-8 -*-
"""
Table ``tab:manip`` of the paper "Graphs as a Judge": manipulation check by the humans (RQ1,
left: CLMM coefficients, rho^Hum, delta^Hum) and by the main automatic evaluator (RQ2, right:
rho^Aut, delta^Aut, agreement of the verdicts).

The CLMM (cumulative link mixed model, R package ``ordinal``) is fitted by ``Rscript`` in a
subprocess, one model per (dimension, generator):

    rating (ordered) ~ level + <random effects>,   level: Low (reference), Medium, High

Used by ``examples/manip_table.ipynb``.
"""

import os
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd

from rq2 import PAIRS, fmt, verdict

LEVEL_NAMES = {1: "Low", 2: "Medium", 3: "High"}

R_SCRIPT = r"""
suppressPackageStartupMessages(library(ordinal))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1], stringsAsFactors = FALSE)
out <- NULL
for (key in unique(d$group)) {
  s <- d[d$group == key, ]
  s$y <- factor(s$response, levels = sort(unique(s$response)), ordered = TRUE)
  s$level <- factor(s$level, levels = c("Low", "Medium", "High"))
  s$participant_id <- factor(s$participant_id)
  s$transcript_id <- factor(s$transcript_id)
  warn <- ""
  fit <- withCallingHandlers(
    tryCatch(clmm(as.formula(paste("y ~ level +", args[3])), data = s, link = args[4], nAGQ = as.integer(args[5])),
             error = function(e) { warn <<- paste("ERROR:", conditionMessage(e)); NULL }),
    warning = function(w) { warn <<- paste(warn, conditionMessage(w)); invokeRestart("muffleWarning") })
  for (term in c("levelMedium", "levelHigh")) {
    if (is.null(fit)) {
      row <- data.frame(group = key, term = term, beta = NA, se = NA, z = NA, p = NA)
    } else {
      cf <- summary(fit)$coefficients
      row <- data.frame(group = key, term = term, beta = cf[term, 1], se = cf[term, 2], z = cf[term, 3], p = cf[term, 4])
    }
    row$n_ratings <- nrow(s); row$n_participants <- nlevels(s$participant_id)
    row$n_transcripts <- nlevels(s$transcript_id); row$warnings <- trimws(warn)
    out <- rbind(out, row)
  }
}
write.csv(out, args[2], row.names = FALSE)
"""


def rscript_path(rscript="Rscript"):
    return shutil.which(rscript)


def fit_clmm(ratings, response, random="(1|participant_id) + (1|transcript_id)", link="logit", n_agq=1,
             rscript="Rscript"):
    """One CLMM per (dimension, generator). ``ratings``: participant_id, transcript_id, dimension,
    generator, instructed_level (1-3) and the ``response`` column (ordered; its distinct values are
    the categories, e.g. the 13 values 1, 1.5, ..., 7 of the mean of two 7-point items).
    Returns one row per (dimension, generator, term) with beta, se, z, p and R's warnings."""
    exe = rscript_path(rscript)
    if exe is None:
        raise FileNotFoundError(f"{rscript} not found: install R and the package 'ordinal' "
                                "(install.packages('ordinal')), or give CLMM_FILE")
    data = ratings.dropna(subset=[response]).copy()
    data["group"] = data["dimension"] + "|" + data["generator"]
    data["level"] = data["instructed_level"].map(LEVEL_NAMES)
    data["response"] = data[response].astype(float)
    with tempfile.TemporaryDirectory() as tmp:
        data_file, out_file, script = (os.path.join(tmp, n) for n in ("data.csv", "out.csv", "clmm.R"))
        data[["group", "participant_id", "transcript_id", "level", "response"]].to_csv(data_file, index=False)
        open(script, "w").write(R_SCRIPT)
        run = subprocess.run([exe, script, data_file, out_file, random, link, str(n_agq)],
                             capture_output=True, text=True)
        if run.returncode != 0:
            raise RuntimeError(f"Rscript failed:\n{run.stderr}")
        out = pd.read_csv(out_file, keep_default_na=True)
    out[["dimension", "generator"]] = out["group"].str.split("|", expand=True)
    out["term"] = out["term"].map({"levelMedium": "Medium", "levelHigh": "High"})
    out["warnings"] = out["warnings"].fillna("")
    return out.drop(columns="group")[["dimension", "generator", "term", "beta", "se", "z", "p", "n_ratings",
                                      "n_participants", "n_transcripts", "warnings"]]


def stars(p):
    if pd.isna(p):
        return ""
    return "$^{***}$" if p < .001 else "$^{**}$" if p < .01 else "$^{*}$" if p < .05 else ""


def fmt_beta(value, p):
    if pd.isna(value):
        return "--"
    text = f"{value:.2f}"
    return (text.replace("-", "$-$") if value < 0 else text) + stars(p)


def bold_delta(value, threshold, minus="-"):
    text = fmt(value, minus=minus)
    return rf"\textbf{{{text}}}" if not pd.isna(value) and value >= threshold else text


def rho_ci(rho, low, high, minus="-"):
    return f"{fmt(rho, minus=minus)} [{fmt(low, minus=minus)},{fmt(high, minus=minus)}]"


def manip_rows(dimensions, generators, clmm, human_c, human_r, auto_c, auto_r, threshold):
    """One row per (dimension, generator) with every number of the table; Agr = number of level pairs
    where the human verdict (on the scale of ``human_c``) equals the automatic one."""
    rows = []
    for dimension in dimensions:
        for g in generators:
            row = {"dimension": dimension, "generator": g}
            for term in ("Medium", "High"):
                c = clmm[(clmm["dimension"] == dimension) & (clmm["generator"] == g) & (clmm["term"] == term)] \
                    if clmm is not None else pd.DataFrame()
                row[f"beta {term}"] = c["beta"].iloc[0] if len(c) else np.nan
                row[f"p {term}"] = c["p"].iloc[0] if len(c) else np.nan
            hr = human_r[(human_r["dimension"] == dimension) & (human_r["generator"] == g)]
            ar = auto_r[(auto_r["dimension"] == dimension) & (auto_r["generator"] == g)]
            for side, frame in (("hum", hr), ("aut", ar)):
                for col in ("rho", "rho low", "rho high"):
                    row[f"{col} {side}"] = frame[col].iloc[0] if len(frame) and col in frame else np.nan
            agree = 0
            for name, _, _ in PAIRS:
                hc = human_c[(human_c["dimension"] == dimension) & (human_c["generator"] == g) & (human_c["pair"] == name)]
                ac = auto_c[(auto_c["dimension"] == dimension) & (auto_c["generator"] == g) & (auto_c["pair"] == name)]
                dh = hc["delta"].iloc[0] if len(hc) else np.nan
                da = ac["delta"].iloc[0] if len(ac) else np.nan
                row[f"delta hum {name}"], row[f"delta aut {name}"] = dh, da
                agree += int(not pd.isna(dh) and not pd.isna(da) and verdict(dh, threshold) == verdict(da, threshold))
            row["Agr"] = agree
            rows.append(row)
    return pd.DataFrame(rows)


def manip_latex(rows, dimensions, evaluator, caption, label="tab:manip", threshold=0.33, minus="-"):
    pairs = [n for n, _, _ in PAIRS]
    lines = [r"\begin{table*}[t]", r"  \centering", rf"  \caption{{{caption}}}", rf"  \label{{{label}}}",
             r"  \setlength{\tabcolsep}{3pt}", r"  \small", r"  \begin{tabular}{l ccc ccc c ccc c}", r"    \toprule",
             rf"    & \multicolumn{{6}}{{c}}{{Humans (RQ1)}} & & \multicolumn{{3}}{{c}}{{{evaluator} (RQ2)}} & \\",
             r"    \cmidrule(lr){2-7}\cmidrule(lr){9-11}",
             r"    Generator & $\beta_{\textsc{M}}$ & $\beta_{\textsc{H}}$ & $\rho^{\Hum}$",
             "      & " + " & ".join(rf"$\delta^{{\Hum}}_{{\textsc{{{p}}}}}$" for p in pairs),
             r"      & $\rho^{\Aut}$",
             "      & " + " & ".join(rf"$\delta^{{\Aut}}_{{\textsc{{{p}}}}}$" for p in pairs),
             r"      & Agr. \\", r"    \midrule"]
    for k, dimension in enumerate(dimensions):
        if k:
            lines.append(r"    \midrule")
        lines.append(rf"    \multicolumn{{12}}{{l}}{{\textit{{{dimension.capitalize()}}}}} \\")
        for _, r in rows[rows["dimension"] == dimension].iterrows():
            left = [fmt_beta(r["beta Medium"], r["p Medium"]), fmt_beta(r["beta High"], r["p High"]),
                    rho_ci(r["rho hum"], r["rho low hum"], r["rho high hum"], minus)]
            left += [bold_delta(r[f"delta hum {p}"], threshold, minus) for p in pairs]
            right = [rho_ci(r["rho aut"], r["rho low aut"], r["rho high aut"], minus)]
            right += [bold_delta(r[f"delta aut {p}"], threshold, minus) for p in pairs]
            lines.append(f"    {r['generator']} & " + " & ".join(left))
            lines.append("            & " + " & ".join(right) + f" & {int(r['Agr'])} \\\\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table*}"]
    return "\n".join(lines)
