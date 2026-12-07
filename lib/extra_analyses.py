# -*- coding: utf-8 -*-
"""
Complementary analyses of "Graphs as a Judge" (used by ``examples/extra_analyses.ipynb``):

0. diagnosis of the LLM judge (label distributions, parsing, id alignment, consistency test);
1. transcript-level human reference of RQ2;
2. within-level correlation for RQ3;
3. ablation of the modalities (text filters keeping the temporal structure of the other cues);
4. invalid tags (cues absent from the libraries) and their cleaning;
5. helpers for the cues of GPT in benevolence.
"""

import difflib
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact, rankdata, spearmanr

from rq2 import PAIRS, cliffs_delta, verdict

LEVEL_NAMES = {1: "Low", 2: "Medium", 3: "High"}


def norm_text(text):
    return " ".join(str(text).split())


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y = x[keep], y[keep]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(spearmanr(x, y)[0])


#%% 0. LLM judge

def read_llm_records(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return pd.DataFrame(rows)


def prompt_blocks(prompt, id_prefix="ID: ", text_prefix="Transcript: "):
    """[(local id, text)] of the transcripts of a batch prompt written with the template
    'ID: {id}\\nTranscript: {text}' (the text runs until the next 'ID: T<k>' block)."""
    pattern = re.compile(re.escape(id_prefix) + r"(T\d+)\s*\n" + re.escape(text_prefix) + r"(.*?)(?=\n\s*\n"
                         + re.escape(id_prefix) + r"T\d+\s*\n|\Z)", re.DOTALL)
    return [(m.group(1), m.group(2)) for m in pattern.finditer(prompt)]


def json_keys_kind(response):
    """How the answer identifies the transcripts: 'ids' (T1... keys or id fields), 'order' (a list
    without ids), 'none' (no JSON)."""
    if not response:
        return "none"
    text = re.sub(r"```(?:json)?", "", re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL))
    if re.search(r'"?T\d+"?\s*:', text) or re.search(r'"(id|transcript_id)"\s*:', text):
        return "ids"
    if re.search(r"\[[\s\d,\"]+\]", text):
        return "order"
    return "none" if "{" not in text and "[" not in text else "other"


def alignment_rows(record, texts, parse):
    """One row per transcript of a batch record: the transcript id sent, the local id, whether the text
    in the prompt is that transcript's text, the level returned for that local id (by id), and the
    kind of identification used by the answer."""
    blocks = dict(prompt_blocks(record["prompt"]))
    sent = record.get("transcript_ids") or []
    expected = [f"T{k + 1}" for k in range(len(sent))]
    try:
        labels = parse(record.get("response"), expected)
        error = None
    except Exception as e:
        labels, error = {}, str(e)
    kind = json_keys_kind(record.get("response"))
    rows = []
    for local, tid in zip(expected, sent):
        block = norm_text(blocks.get(local, ""))
        truth = norm_text(texts.get(tid, ""))
        rows.append({"batch": record.get("batch"), "setting": record.get("setting"), "dimension": record.get("dimension"),
                     "draw": record.get("draw"), "attempt": record.get("attempt"), "local id": local,
                     "transcript_id": tid, "text in prompt = transcript text": bool(truth) and truth in block,
                     "label returned (by id)": labels.get(local, np.nan), "answer identifies by": kind,
                     "parse error": error})
    return rows


def consistency_sample(human, n_per_level=15, min_share=1.0, min_ratings=2, seed=0):
    """Transcripts with a consensual extreme perceived level: perceived Low or High, at least
    ``min_ratings`` ratings, share of ratings equal to it >= ``min_share``; ``n_per_level`` of each
    (fewer if not available), drawn with ``seed``. ``human``: transcript_id, perceived_level,
    n_ratings, share."""
    rng = np.random.default_rng(seed)
    out = []
    for level in (1, 3):
        pool = human[(human["perceived_level"] == level) & (human["n_ratings"] >= min_ratings)
                     & (human["share"] >= min_share)].sort_values("transcript_id")
        take = min(n_per_level, len(pool))
        out.append(pool.iloc[rng.choice(len(pool), take, replace=False)] if take else pool.iloc[:0])
    return pd.concat(out)


def accuracy_test(labels, truth, chance=1 / 3):
    """Accuracy of labels against truth (NaN labels left out) and the one-sided binomial p-value
    against ``chance``."""
    keep = ~pd.isna(labels)
    n = int(keep.sum())
    k = int((np.asarray(labels)[keep] == np.asarray(truth)[keep]).sum())
    p = binomtest(k, n, chance, alternative="greater").pvalue if n else np.nan
    return {"n": n, "correct": k, "accuracy": k / n if n else np.nan, "p (vs chance)": p}


#%% 1. Transcript-level human reference

def transcript_means(ratings):
    """mean_3pt, mean_7pt and n_ratings per transcript (both renderings pooled)."""
    g = ratings.groupby("transcript_id")
    return pd.DataFrame({"mean_3pt": g["rating_3pt"].mean(), "mean_7pt": g["likert_mean"].mean(),
                         "n_ratings": g["rating_3pt"].count()})


def transcript_cells(frame, generators, value_columns, n_boot, seed):
    """delta^Hum per (generator, dimension, pair) with one observation per transcript, for each value
    column, with a 95% CI from a bootstrap of the transcripts (within each cell's two levels)."""
    rows = []
    rng = np.random.default_rng(seed)
    for dimension, part in frame.groupby("dimension"):
        for g in generators:
            sub = part[part["generator"] == g]
            for column in value_columns:
                for name, a, b in PAIRS:
                    xa = sub.loc[sub["instructed_level"] == a, column].dropna().to_numpy()
                    xb = sub.loc[sub["instructed_level"] == b, column].dropna().to_numpy()
                    d = cliffs_delta(xa, xb)
                    boot = [cliffs_delta(xa[rng.integers(0, len(xa), len(xa))], xb[rng.integers(0, len(xb), len(xb))])
                            for _ in range(n_boot)] if len(xa) and len(xb) else []
                    low, high = (np.percentile(boot, [2.5, 97.5]) if len(boot) else (np.nan, np.nan))
                    rows.append({"generator": g, "dimension": dimension, "pair": name, "scale": column, "delta": d,
                                 "delta low": low, "delta high": high, "verdict": verdict(d),
                                 "transcripts low": len(xa), "transcripts high": len(xb)})
    return pd.DataFrame(rows)


#%% 2. Within-level correlation

def within_level(labels, frame):
    """rho per requested level of Spearman(label, mean_7pt), their mean rho_w (NaN levels left out of
    the mean and reported), the partial Spearman correlation controlling for the requested level
    (ranks residualized on the level dummies), and the R^2 gain of label over the level factor in an
    OLS of mean_7pt. ``labels``: Series transcript_id -> label; ``frame``: instructed_level, mean_7pt."""
    data = frame.assign(label=labels.reindex(frame.index).to_numpy()).dropna(subset=["label", "mean_7pt", "instructed_level"])
    out = {"n": len(data)}
    rhos = []
    for level in (1, 2, 3):
        part = data[data["instructed_level"] == level]
        r = spearman(part["label"], part["mean_7pt"])
        out[f"rho {LEVEL_NAMES[level]}"], out[f"n {LEVEL_NAMES[level]}"] = r, len(part)
        out[f"constant label {LEVEL_NAMES[level]}"] = bool(len(part) and part["label"].nunique() == 1)
        rhos.append(r)
    out["rho_w"] = float(np.nanmean(rhos)) if not np.all(np.isnan(rhos)) else np.nan
    out["levels with NaN"] = int(np.sum(np.isnan(rhos)))
    if len(data) < 5:
        return {**out, "partial rho": np.nan, "R2 levels": np.nan, "R2 levels + label": np.nan, "delta R2": np.nan}
    dummies = pd.get_dummies(data["instructed_level"].astype(int), drop_first=True).to_numpy(float)
    X0 = np.column_stack([np.ones(len(data)), dummies])

    def residual(y, X):
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        return y - X @ beta

    rx, ry = residual(rankdata(data["label"]), X0), residual(rankdata(data["mean_7pt"]), X0)
    # a label constant within every level (e.g. Instr) has no residual: NaN, not 0
    out["partial rho"] = float(np.corrcoef(rx, ry)[0, 1]) if np.std(rx) > 1e-9 and np.std(ry) > 1e-9 else np.nan
    y = data["mean_7pt"].to_numpy(float)
    X1 = np.column_stack([X0, data["label"].to_numpy(float)])
    tss = ((y - y.mean()) ** 2).sum()
    r2_0 = 1 - (residual(y, X0) ** 2).sum() / tss
    r2_1 = 1 - (residual(y, X1) ** 2).sum() / tss
    out.update({"R2 levels": r2_0, "R2 levels + label": r2_1, "delta R2": r2_1 - r2_0})
    return out


def paired_metric_difference(labels_a, labels_b, frame, metric, n_boot, seed):
    """Difference metric(a) - metric(b) (means over draws) with a paired bootstrap: transcripts resampled
    (the same for both) and the draws of each evaluator resampled. ``metric(labels, frame)`` -> float."""
    rng = np.random.default_rng(seed)
    ids = frame.index.to_numpy()

    def value(labels_by_draw, sub, draws):
        vals = [metric(labels_by_draw[d], sub) for d in draws]   # sub may repeat transcripts (bootstrap)
        return np.nanmean(vals) if not np.all(np.isnan(vals)) else np.nan

    point = value(labels_a, frame, list(labels_a)) - value(labels_b, frame, list(labels_b))
    boot = []
    for _ in range(n_boot):
        sample = ids[rng.integers(0, len(ids), len(ids))]
        sub = frame.loc[sample]
        da = [list(labels_a)[i] for i in rng.integers(0, len(labels_a), len(labels_a))]
        db = [list(labels_b)[i] for i in rng.integers(0, len(labels_b), len(labels_b))]
        boot.append(value(labels_a, sub, da) - value(labels_b, sub, db))
    low, high = np.nanpercentile(boot, [2.5, 97.5])
    return point, low, high


#%% 3. Modality ablation (text filters)

MODALITY_PATTERNS = {"t": r"\{t:[^}]*\}", "g": r"\{g:[^}]*\}", "f": r"\{f:[^}]*\}", "i": r"\[[^\]]*\]"}


def keep_modalities(text, keep):
    """The transcript with only the cues of the modalities in ``keep`` ('g', 'f', 'i' audio, 't'). Tags
    are not words, so the word positions and the temporal structure of the remaining cues are unchanged."""
    for modality, pattern in MODALITY_PATTERNS.items():
        if modality not in keep:
            text = re.sub(r"\s*" + pattern, " ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


#%% 4. Invalid tags

TAG_REGEX = re.compile(r"\{([gf]):\s*([^}]*)\}|\[([^\]]*)\]")


def tags_of(text):
    """The set of (modality, value) of the {g:}, {f:} and [audio] tags of a text."""
    return {(m.group(1), m.group(2).strip()) if m.group(1) else ("i", m.group(3).strip()) for m in TAG_REGEX.finditer(text)}


def tag_inventory(texts, generators):
    """Every {g:}, {f:} and [audio] tag of the texts: modality, value, count of transcripts per generator."""
    rows = []
    for text, generator in zip(texts, generators):
        found = set()
        for m in re.finditer(r"\{([gf]):\s*([^}]*)\}|\[([^\]]*)\]", text):
            modality, value = (m.group(1), m.group(2).strip()) if m.group(1) else ("i", m.group(3).strip())
            found.add((modality, value))
        rows += [{"modality": mod, "value": val, "generator": generator} for mod, val in found]
    inv = pd.DataFrame(rows, columns=["modality", "value", "generator"])
    if inv.empty:
        return pd.DataFrame(index=pd.MultiIndex.from_tuples([], names=["modality", "value"]))
    return inv.groupby(["modality", "value", "generator"]).size().unstack("generator", fill_value=0)


def closest_entries(value, library, encoder=None, library_vectors=None, top=3, weight_edit=0.5):
    """Closest library entries to an invalid value: edit similarity (difflib ratio, case and spaces
    ignored) and, with an encoder, the cosine similarity of the embeddings; score = weighted mean."""
    key = lambda s: re.sub(r"\s+", "", s).lower()
    edit = np.array([difflib.SequenceMatcher(None, key(value), key(e)).ratio() for e in library])
    if encoder is not None and library_vectors is not None:
        v = np.asarray(encoder.encode(value), float)
        V = library_vectors
        cos = V @ v / (np.linalg.norm(V, axis=1) * np.linalg.norm(v) + 1e-12)
        score = weight_edit * edit + (1 - weight_edit) * cos
    else:
        cos, score = np.full(len(library), np.nan), edit
    order = np.argsort(-score)[:top]
    return [(library[i], float(score[i]), float(edit[i]), float(cos[i])) for i in order]


def clean_text(text, replacements, drop):
    """Applies {(modality, value): new value} and removes the tags in ``drop`` ({(modality, value)})."""
    def fix(m):
        modality, value = (m.group(1), m.group(2).strip()) if m.group(1) else ("i", m.group(3).strip())
        if (modality, value) in drop:
            return " "
        if (modality, value) in replacements:
            new = replacements[(modality, value)]
            return f"[{new}]" if modality == "i" else f"{{{modality}: {new}}}"
        return m.group(0)
    return re.sub(r"\s+", " ", re.sub(r"\{([gf]):\s*([^}]*)\}|\[([^\]]*)\]", fix, text)).strip()


#%% 5. Cue frequencies between two levels

def cue_change_table(sets_a, sets_b, top=10):
    """Cues whose frequency changes most between two groups of transcripts (sets of cue labels):
    share in each group, difference, Fisher exact test p-value; the ``top`` largest |differences|."""
    cues = sorted(set().union(*sets_a, *sets_b))
    rows = []
    for cue in cues:
        a, b = sum(cue in s for s in sets_a), sum(cue in s for s in sets_b)
        p = fisher_exact([[a, len(sets_a) - a], [b, len(sets_b) - b]])[1]
        rows.append({"cue": cue, "share A": a / len(sets_a), "share B": b / len(sets_b),
                     "difference B - A": b / len(sets_b) - a / len(sets_a), "p (Fisher)": p})
    table = pd.DataFrame(rows)
    return table.reindex(table["difference B - A"].abs().sort_values(ascending=False).index).head(top)
