# -*- coding: utf-8 -*-
"""
RQ5: do the evaluators generalize to cues never seen in their examples?

Splits of the examples (setting P: examples labeled with the perceived level) such that the
transcripts to label contain cues absent from every example:

* cross-task: the examples come from one task (e.g. navigation) and the evaluator labels the
  transcripts of the other task (QA); the cues proper to the test task are unseen;
* leave-cue-out: for a cue c, the examples come from the transcripts WITHOUT c and the evaluator
  labels the transcripts WITH c.

Each split is compared with the standard draws of ``auto_labels.ipynb`` (examples from both tasks,
any cue), on the same test transcripts and the same draw index: the drop = standard - split.

Used by ``examples/rq5_generalization.ipynb``; the methods themselves (FGW barycenters and
distances, embeddings, random forest on the cue counts) are those of ``auto_labels``.
"""

import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import auto_labels as al

LEVELS = al.LEVELS


#%% Cues

def cue_sets(texts, modalities=("f", "g", "t", "i")):
    """{transcript_id: set of its cues} (``al.cue_counts``)."""
    return {t: set(al.cue_counts(text, modalities)) for t, text in texts.items()}


def unseen_share(targets, examples, cues, counts):
    """Share of the cue occurrences of ``targets`` whose cue appears in no example, and share of
    the targets with at least one such cue."""
    seen = set().union(*[cues[t] for ids in examples.values() for t in ids]) if examples else set()
    total = unseen = with_unseen = 0
    for t in targets:
        c = counts[t]
        total += sum(c.values())
        u = sum(n for cue, n in c.items() if cue not in seen)
        unseen += u
        with_unseen += u > 0
    return (unseen / total if total else np.nan), (with_unseen / len(targets) if targets else np.nan)


#%% Draws

def draw_examples(pool, level_column, n_per_level, strata_columns, rng):
    """{level: [transcript_id]}: ``n_per_level`` examples per level from ``pool``, spread as evenly as
    possible over the strata (``strata_columns``, e.g. ["generator", "task"]): round-robin over the
    strata in random order, a stratum that runs out is skipped (the others complete it). Returns the
    examples and the levels with fewer than ``n_per_level`` candidates ({level: available})."""
    examples, short = {}, {}
    for level in LEVELS:
        part = pool[pool[level_column] == level]
        groups = [list(rng.permutation(g["transcript_id"].to_numpy()))
                  for _, g in part.groupby(strata_columns)] if len(part) else []
        groups = [groups[k] for k in rng.permutation(len(groups))]
        chosen = []
        while len(chosen) < n_per_level and any(groups):
            for g in groups:
                if g and len(chosen) < n_per_level:
                    chosen.append(g.pop())
        if len(chosen) < n_per_level:
            short[level] = len(chosen)
        examples[level] = [int(t) if isinstance(t, (np.integer,)) else t for t in chosen]
    return examples, short


def cross_task_jobs(study, pool, dimensions, tasks, n_draws, n_per_level, strata_columns, seed):
    """Jobs (protocol, dimension, split, draw, examples, targets) of the cross-task protocol: examples
    from the reliable transcripts of task a, targets = every study transcript of task b."""
    jobs, shortages = [], []
    for d_index, dimension in enumerate(dimensions):
        for k, (train, test) in enumerate([(a, b) for a in tasks for b in tasks if a != b]):
            candidates = pool[(pool["dimension"] == dimension) & (pool["task"] == train)]
            targets = list(study.index[(study["dimension"] == dimension) & (study["task"] == test)])
            for draw in range(n_draws):
                examples, short = draw_examples(candidates, "perceived_level", n_per_level, strata_columns,
                                                np.random.default_rng([seed, d_index, k, draw]))
                shortages += [{"protocol": "cross-task", "dimension": dimension, "split": f"{train} -> {test}",
                               "draw": draw, "level": lv, "available": n} for lv, n in short.items()]
                jobs.append({"protocol": "cross-task", "dimension": dimension, "split": f"{train} -> {test}",
                             "draw": draw, "examples": examples, "targets": targets})
    return jobs, pd.DataFrame(shortages)


def leave_cue_out_jobs(study, pool, cues, dimensions, n_draws, n_per_level, strata_columns, min_reliable_with,
                       seed, candidate_cues=None):
    """Jobs of the leave-cue-out protocol: for each cue c present in at least ``min_reliable_with``
    reliable transcripts of the dimension (or the cues of ``candidate_cues``), examples from the reliable
    transcripts without c, targets = every study transcript of the dimension with c."""
    jobs, shortages, chosen = [], [], []
    for d_index, dimension in enumerate(dimensions):
        ids = list(study.index[study["dimension"] == dimension])
        candidates_pool = pool[pool["dimension"] == dimension]
        reliable_ids = set(candidates_pool["transcript_id"])
        all_cues = sorted(set().union(*[cues[t] for t in ids]))
        for c_index, cue in enumerate(all_cues):
            with_cue = [t for t in ids if cue in cues[t]]
            n_rel = sum(t in reliable_ids for t in with_cue)
            if candidate_cues is not None:
                if cue not in candidate_cues.get(dimension, []):
                    continue
            elif n_rel < min_reliable_with:
                continue
            chosen.append({"dimension": dimension, "cue": cue, "transcripts with cue": len(with_cue),
                           "reliable with cue": n_rel})
            without = candidates_pool[~candidates_pool["transcript_id"].isin(with_cue)]
            for draw in range(n_draws):
                examples, short = draw_examples(without, "perceived_level", n_per_level, strata_columns,
                                                np.random.default_rng([seed, 100 + d_index, c_index, draw]))
                shortages += [{"protocol": "leave-cue-out", "dimension": dimension, "split": cue, "draw": draw,
                               "level": lv, "available": n} for lv, n in short.items()]
                jobs.append({"protocol": "leave-cue-out", "dimension": dimension, "split": cue, "draw": draw,
                             "examples": examples, "targets": with_cue})
    return jobs, pd.DataFrame(shortages), pd.DataFrame(chosen)


#%% Metrics

def paired_scores(rq5, reference, perceived, mean_rating, reliable_ids, by_split=False):
    """Per (protocol, dimension, method, draw): the scores of the split and of the standard draw with the
    same index, on the same test transcripts (reliable, labeled by both; in leave-cue-out the (cue,
    transcript) pairs of every cue are pooled). ``rq5``: protocol, dimension, split, draw, method,
    transcript_id, label. ``reference``: auto_labels rows of the standard setting (method, dimension,
    draw, transcript_id, label). ``by_split``: one row per split (e.g. per held-out cue) instead."""
    ref = reference.set_index(["method", "dimension", "draw", "transcript_id"])["label"]
    rows = []
    keys_ = ["protocol", "dimension", "method", "draw"] + (["split"] if by_split else [])
    for key, part in rq5.groupby(keys_):
        protocol, dimension, method, draw = key[:4]
        part = part[part["transcript_id"].isin(reliable_ids)]
        keys = pd.MultiIndex.from_arrays([[method] * len(part), [dimension] * len(part), [float(draw)] * len(part),
                                          part["transcript_id"]])
        ref_labels = pd.Series(ref.reindex(keys).to_numpy(), index=part.index)
        keep = ref_labels.notna() & part["label"].notna()
        if not keep.any():
            continue
        tids = part.loc[keep, "transcript_id"].to_numpy()
        # pooled over the splits: index = position, perceived / mean rating looked up by transcript_id
        s_lab = pd.Series(part.loc[keep, "label"].to_numpy(), index=tids)
        r_lab = pd.Series(ref_labels[keep].to_numpy(), index=tids)
        split = _scores(s_lab, perceived, mean_rating)
        standard = _scores(r_lab, perceived, mean_rating)
        rows.append({"protocol": protocol, "dimension": dimension, "method": method, "draw": draw, "n": len(tids),
                     **({"split": key[4]} if by_split else {"splits": part["split"].nunique()}),
                     "accuracy standard": standard["accuracy"], "accuracy split": split["accuracy"],
                     "rho standard": standard["rho"], "rho split": split["rho"]})
    out = pd.DataFrame(rows)
    if len(out):
        out["accuracy drop"] = out["accuracy standard"] - out["accuracy split"]
        out["rho drop"] = out["rho standard"] - out["rho split"]
    return out


def _scores(labels, perceived, mean_rating):
    # labels may repeat a transcript (leave-cue-out pooled over cues): look up by position
    per = perceived.reindex(labels.index).to_numpy()
    y = mean_rating.reindex(labels.index).to_numpy()
    lab = labels.to_numpy().astype(float)
    acc = float((lab == per).mean())
    rho = spearmanr(lab, y).correlation if len(np.unique(lab)) > 1 and len(np.unique(y)) > 1 else np.nan
    return {"accuracy": acc, "rho": float(rho)}


def summarize(scores, methods, quantiles=(0.025, 0.975)):
    """Mean over the draws and percentile interval (over the draws) of each score and drop, per
    (protocol, dimension, method)."""
    rows = []
    for (protocol, dimension, method), part in scores.groupby(["protocol", "dimension", "method"]):
        row = {"protocol": protocol, "dimension": dimension, "method": method, "draws": len(part),
               "n per draw": part["n"].mean()}
        for col in ["accuracy standard", "accuracy split", "accuracy drop", "rho standard", "rho split", "rho drop"]:
            v = part[col].dropna()
            row[col] = v.mean() if len(v) else np.nan
            row[f"{col} low"], row[f"{col} high"] = (v.quantile(quantiles[0]), v.quantile(quantiles[1])) if len(v) else (np.nan, np.nan)
        rows.append(row)
    out = pd.DataFrame(rows)
    order = {m: k for k, m in enumerate(methods)}
    return out.sort_values(["protocol", "dimension", "method"], key=lambda s: s.map(order) if s.name == "method" else s)


def compare_drops(scores, pairs, score="rho", quantiles=(0.025, 0.975)):
    """Paired difference of the drops (method a - method b) per draw, e.g. ("RF", "FGW"): positive when
    a loses more than b on unseen cues."""
    rows = []
    wide = scores.pivot_table(index=["protocol", "dimension", "draw"], columns="method", values=f"{score} drop")
    for (protocol, dimension), part in wide.groupby(level=["protocol", "dimension"]):
        for a, b in pairs:
            if a not in part or b not in part:
                continue
            diff = (part[a] - part[b]).dropna()
            if diff.empty:
                continue
            rows.append({"protocol": protocol, "dimension": dimension, "comparison": f"drop {a} - drop {b}",
                         "score": score, "difference": diff.mean(), "low": diff.quantile(quantiles[0]),
                         "high": diff.quantile(quantiles[1]), "P(difference <= 0)": float((diff <= 0).mean()),
                         "draws": len(diff)})
    return pd.DataFrame(rows)


def compare_methods(scores, a, b, score="rho", quantiles=(0.025, 0.975)):
    """Method ``a`` (e.g. FGW) against method ``b`` (e.g. RF), draw by draw, on the same test transcripts
    and the same examples: their score on the split (unseen cues) and on the standard draw, the advantage
    a - b on each, and the gain = advantage on the split - advantage on the standard draw (= drop of b -
    drop of a): positive when a's advantage grows when the cues are new."""
    rows = []
    for (protocol, dimension), part in scores.groupby(["protocol", "dimension"]):
        w = part.pivot_table(index="draw", columns="method", values=[f"{score} split", f"{score} standard"])
        if (f"{score} split", a) not in w or (f"{score} split", b) not in w:
            continue
        split = (w[(f"{score} split", a)] - w[(f"{score} split", b)]).dropna()
        standard = (w[(f"{score} standard", a)] - w[(f"{score} standard", b)]).dropna()
        gain = (split - standard).dropna()
        ci = lambda v: (v.quantile(quantiles[0]), v.quantile(quantiles[1])) if len(v) else (np.nan, np.nan)
        rows.append({"protocol": protocol, "dimension": dimension, "score": score, "draws": len(split),
                     f"{a} split": w[(f"{score} split", a)].mean(), f"{b} split": w[(f"{score} split", b)].mean(),
                     f"{a} - {b} split": split.mean(), "split low": ci(split)[0], "split high": ci(split)[1],
                     f"P({a} <= {b}) split": float((split <= 0).mean()),
                     f"{a} standard": w[(f"{score} standard", a)].mean(), f"{b} standard": w[(f"{score} standard", b)].mean(),
                     f"{a} - {b} standard": standard.mean(), "standard low": ci(standard)[0], "standard high": ci(standard)[1],
                     "gain": gain.mean(), "gain low": ci(gain)[0], "gain high": ci(gain)[1],
                     "P(gain <= 0)": float((gain <= 0).mean())})
    return pd.DataFrame(rows)


#%% Perturbations: renamed cues, shuffled timing

# A synonym for every cue of the perceptual study (key: "<modality>:<value>" as al.cue_counts, lower case).
# The new value replaces the old one in the tag: the random forest sees an unknown cue, FGW sees a node whose
# description is a slight rewording (and, for gestures, the table description with "character" -> "agent").
CUE_SYNONYMS = {
    # facial expressions
    "f:confidence": "self-assurance", "f:neutral": "impassive", "f:hapiness": "joy", "f:happiness": "joy",
    "f:confused": "puzzled", "f:bored": "uninterested", "f:scared": "frightened", "f:excitement": "enthusiasm",
    "f:concerned": "worried", "f:concern": "worry", "f:sad": "sorrowful", "f:playfulness": "mischief",
    # prosody
    "i:thoughtful": "pensive", "i:short pause": "brief pause", "i:happy": "cheerful", "i:excited": "enthusiastic",
    "i:annoyed": "irritated", "i:sighs": "sighing", "i:whisper": "hushed", "i:exhales sharply": "sharp exhale",
    "i:confident": "assured", "i:inhales deeply": "deep breath", "i:chuckles": "light laugh", "i:nervous": "anxious",
    "i:clears throat": "throat clearing",
    # linguistic markers
    "t:positive.emotion": "Positive.Affect", "t:impersonal.pronoun": "Impersonal.Pron",
    "t:first.person.single": "First.Person.Singular", "t:second.person": "Addressee.Pronoun",
    "t:conjunction.start": "Initial.Conjunction", "t:hedges": "Hedging", "t:negative.emotion": "Negative.Affect",
    "t:negation": "Negative.Particle", "t:third.person": "Third.Person.Pronoun",
    "t:contrast.conjunction": "Contrastive.Conjunction", "t:affirmation": "Agreement", "t:filler.pause": "Filled.Pause",
    "t:truth.intensifier": "Certainty.Booster", "t:first.person.plural": "First.Person.Plural.Pronoun",
    "t:please": "Politeness.Marker", "t:informal.title": "Casual.Address", "t:hello": "Greeting",
    "t:formal.title": "Formal.Address",
    # gestures
    "g:acknowledging": "Acknowledge", "g:talking 2": "Speaking 2", "g:talking 3": "Speaking 3", "g:talking": "Speaking",
    "g:pointing forward": "Point Ahead", "g:head nod yes": "Nod Yes", "g:arm gesture (left)": "Left Arm Gesture",
    "g:arm gesture (right)": "Right Arm Gesture", "g:shrugging": "Shrug", "g:dismissing gesture": "Dismissive Wave",
    "g:hard head nod": "Firm Nod", "g:agreeing 2": "Agree 2", "g:looking around": "Glancing Around",
    "g:look around": "Glance Around", "g:pointing": "Point", "g:lengthy head nod": "Long Nod",
    "g:pointing (right)": "Point Right", "g:pointing (left)": "Point Left", "g:thinking": "Pondering",
    "g:look nails": "Inspect Nails", "g:no": "Head Shake", "g:shaking head no": "Head Shake No",
    "g:fist pump": "Fist Raise", "g:nervously look around": "Anxiously Glance Around",
    "g:look away gesture (right)": "Glance Away Right", "g:look away gesture (left)": "Glance Away Left",
    "g:hands forward gesture": "Hands Forward", "g:thankful": "Grateful", "g:neutral idle": "Neutral Stand",
    "g:idle": "Stand", "g:telling a secret (right)": "Whisper Secret Right",
    "g:telling a secret (left)": "Whisper Secret Left", "g:wiping sweat": "Wipe Brow",
    "g:quick informal bow": "Small Bow", "g:arm stretching": "Stretch Arms", "g:waving": "Wave",
    "g:cocky head turn (right)": "Smug Head Turn Right", "g:look over shoulder (left)": "Glance Over Shoulder Left",
    "g:look over shoulder (right)": "Glance Over Shoulder Right",
}

_TAG = re.compile(r"\{([fgt]):\s*([^}]*)\}|\[([^\]]*)\]")


def _key(modality, value):
    return f"{modality}:{re.sub(r'\s+', ' ', value).strip().lower()}"


def rename_cues(text, renamed, synonyms=CUE_SYNONYMS):
    """The transcript with the cues of ``renamed`` (a set of keys "<modality>:<value>") written with their
    synonym; the other cues and the words are unchanged."""
    def one(match):
        if match.group(3) is not None:   # prosody; a tag inside it (rare) is kept inside, as al.cue_counts ignores it
            inner = re.findall(r"\{[^}]*\}", match.group(3))
            key = _key("i", re.sub(r"\{[^}]*\}", " ", match.group(3)))
            if key not in renamed or key not in synonyms:
                return match.group(0)
            return "[" + " ".join([synonyms[key]] + inner) + "]"
        modality, value = match.group(1), match.group(2)
        values = value.split(",") if modality == "t" else [value]
        new = [synonyms[_key(modality, v)] if _key(modality, v) in renamed and _key(modality, v) in synonyms
               else v.strip() for v in values]
        return match.group(0) if new == [v.strip() for v in values] else "{" + f"{modality}: " + ", ".join(new) + "}"
    return _TAG.sub(one, text)


def renamed_gesture_table(source, target, synonyms=CUE_SYNONYMS):
    """Writes ``target``: the gesture table ``source`` plus one row per renamed gesture (new name, its
    description with "character" -> "agent", same duration). Returns the number of rows added."""
    table = pd.read_csv(source, decimal=",")
    keys = {re.sub(r"\s+", "", n).lower(): k for k, n in zip(table.index, table["Name"])}
    rows = []
    for cue, new in synonyms.items():
        if cue.startswith("g:") and re.sub(r"\s+", "", cue[2:]) in keys:
            row = table.loc[keys[re.sub(r"\s+", "", cue[2:])]].copy()
            row["Name"] = new
            row["Description"] = re.sub(r"\bcharacter\b", "agent", str(row["Description"]))
            rows.append(row)
    pd.concat([table, pd.DataFrame(rows)], ignore_index=True).to_csv(target, index=False, decimal=",")
    return len(rows)


def shuffle_cue_slots(text, rng):
    """The transcript with its cue tags permuted among their places in the text: the words, the cues and the set
    of places are kept, which cue sits where is random (the timing of the cues is destroyed)."""
    tags = [m.group(0) for m in _TAG.finditer(text)]
    if len(tags) < 2:
        return text
    order = rng.permutation(len(tags))
    parts = _TAG.split(text)
    # re.split with 3 groups: text, g1, g2, g3, text, ...; rebuild with the permuted tags
    texts = parts[::4]
    out = [texts[0]]
    for k, t in enumerate(texts[1:]):
        out += [tags[order[k]], t]
    return "".join(out)
