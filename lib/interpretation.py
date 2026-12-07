# -*- coding: utf-8 -*-
"""
Interpretation of the graphs (paper "Graphs as a Judge", section VII): barycenters of levels mapped
to the closest library cues, distances between levels per generator and their transport plans,
barycenters per dimension, level and task (MDS), and what the temporal structure adds.

Used by ``examples/interpretation.ipynb``. Graphs, barycenters and FGW distances come from
``graph_multimodalsentence`` and ``ot_distances``, unchanged.
"""

import hashlib
import json
import math
import os
import pickle
import re
from collections import Counter

import numpy as np
import pandas as pd

from graph_multimodalsentence import (START_DESCRIPTION, STRUCTURE_SCALE, TAG_PATTERN, compute_barycenter,
                                      corpus_descriptions, feature_scale, load_gesture_table, parse_cues)
from ot_distances import Fused_Gromov_Wasserstein_distance

MODALITY_NAMES = {"g": "Gesture", "f": "Face", "i": "Audio", "t": "Text", "start": "start"}


def short_hash(*parts):
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]


#%% Cue library

def cue_library(encoder):
    """Every node description that can occur (corpus cues, gesture table, start node) with its
    modality, short name and scaled embedding (the node features of the graphs)."""
    gestures = gesture_names()
    rows = []
    norm = math.sqrt(feature_scale(encoder))
    for description in corpus_descriptions():
        if description == START_DESCRIPTION:
            modality, name = "start", "start"
        elif description.startswith("Use a facial expression "):
            modality, name = "f", description[len("Use a facial expression "):]
        elif description.startswith("Talk with a ") and description.endswith(" intonation"):
            modality, name = "i", description[len("Talk with a "):-len(" intonation")]
        elif description.startswith("Use a linguistic feature "):
            modality, name = "t", description[len("Use a linguistic feature "):]
        else:
            modality, name = "g", gestures.get(description, description)
        rows.append({"description": description, "modality": modality, "name": name,
                     "vector": np.asarray(encoder.encode(description), float) / norm})
    return pd.DataFrame(rows)


def gesture_names():
    """{gesture key in the table: readable name} (the table is keyed by lowercase names without spaces)."""
    table = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "gestures.csv"), decimal=",")
    return dict(zip(table["Description"], table["Name"]))


def map_barycenter(graph, library):
    """Each barycenter node mapped to the closest library cue (squared Euclidean distance in the
    scaled feature space, at most 1 between two cues). The start node is the node closest to the
    start description; the onset of a node is its structure distance to the start node, in words
    (C x STRUCTURE_SCALE). Returns the nodes ordered by onset, the start node left out."""
    X = np.asarray(graph.all_matrix_attr(), float)
    V = np.stack(library["vector"].to_numpy())
    d = ((X[:, None, :] - V[None, :, :]) ** 2).sum(axis=2)
    nearest = d.argmin(axis=1)
    start_lib = int(np.flatnonzero(library["modality"].to_numpy() == "start")[0])
    start = int(d[:, start_lib].argmin())
    C = np.asarray(graph.C, float)
    rows = []
    for i in range(len(X)):
        if i == start:
            continue
        cue = library.iloc[nearest[i]]
        rows.append({"node": i, "cue": cue["name"], "modality": cue["modality"], "distance": float(d[i, nearest[i]]),
                     "onset (words)": float(C[start, i] * STRUCTURE_SCALE), "weight": 1 / len(X)})
    return pd.DataFrame(rows).sort_values("onset (words)").reset_index(drop=True)


def modality_shares(mapped):
    """Share (%) of the barycenter's cue nodes in each modality (Gesture / Face / Audio / Text)."""
    counts = mapped["modality"].map(MODALITY_NAMES).value_counts()
    total = counts.sum()
    return {m: 100 * counts.get(m, 0) / total if total else np.nan for m in ["Gesture", "Face", "Audio", "Text"]}


#%% Barycenters and distances (cached)

def cached_barycenter(graphs, ids, alpha, max_iter, seed, cache_dir, tag=""):
    """FGW barycenter of the graphs ``ids`` (compute_barycenter: number of nodes = median, uniform
    weights), with a seeded initialization; cached in ``cache_dir`` under a key of the ids, alpha,
    max_iter, seed and the texts."""
    ids = sorted(ids, key=str)
    texts = [graphs[i].sentence for i in ids]
    path = os.path.join(cache_dir, f"bary_{tag}_{short_hash(ids, texts, alpha, max_iter, seed)}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    np.random.seed(seed)
    graph = compute_barycenter([graphs[i] for i in ids], alpha=alpha, max_iter=max_iter)
    with open(path, "wb") as f:
        pickle.dump(graph, f)
    return graph


def fgw(graph1, graph2, alpha):
    """(FGW distance, transport plan) between two graphs (temporal structure, squared Euclidean features)."""
    distance = Fused_Gromov_Wasserstein_distance(alpha=alpha, features_metric="sqeuclidean", method="temporal")
    value = distance.graph_d(graph1, graph2)
    return float(value), distance.transp


def split_half_distance(graphs, ids, alpha, max_iter, seed, cache_dir, n_splits=3, tag=""):
    """Noise floor of the distance between barycenters: the FGW distance between the barycenters of
    two random halves of the same group, averaged over ``n_splits`` splits."""
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(ids, key=str), dtype=object)
    values = []
    for s in range(n_splits):
        order = rng.permutation(len(ids))
        a, b = ids[order[: len(ids) // 2]], ids[order[len(ids) // 2:]]
        if len(a) < 2 or len(b) < 2:
            continue
        ba = cached_barycenter(graphs, a, alpha, max_iter, seed + 1000 * s + 1, cache_dir, tag + "_half")
        bb = cached_barycenter(graphs, b, alpha, max_iter, seed + 1000 * s + 2, cache_dir, tag + "_half")
        values.append(fgw(ba, bb, alpha)[0])
    return float(np.mean(values)) if values else np.nan, values


def transport_table(mapped_a, mapped_b, plan, top=15):
    """The largest couplings of a transport plan between two mapped barycenters: cue of a, cue of b,
    mass (share of the total), same cue or not. ``mapped_*`` are indexed by barycenter node."""
    a = mapped_a.set_index("node")
    b = mapped_b.set_index("node")
    rows = []
    for i, j in zip(*np.unravel_index(np.argsort(plan, axis=None)[::-1], plan.shape)):
        if i not in a.index or j not in b.index:
            continue   # start nodes
        rows.append({"cue A": a.loc[i, "cue"], "onset A": a.loc[i, "onset (words)"], "cue B": b.loc[j, "cue"],
                     "onset B": b.loc[j, "onset (words)"], "mass": float(plan[i, j] / plan.sum()),
                     "same cue": a.loc[i, "cue"] == b.loc[j, "cue"]})
        if len(rows) >= top:
            break
    return pd.DataFrame(rows)


#%% Cues of the transcripts themselves

def transcript_cues(text, gesture_table=None):
    """The set of cue labels of a transcript (e.g. 'g:Nodding', 'f:confident', 'i:excited', 't:Negation')."""
    table = gesture_table or load_gesture_table()
    cues, _ = parse_cues(text, table)
    return {cue.label for cue in cues}


def cue_enrichment(texts, levels, top=8, min_share=0.1):
    """Cues over-represented at each level: share of the level's transcripts containing the cue, share
    in the other levels, and the log odds ratio (with 0.5 added to every count). Returns, per level,
    the ``top`` cues with the highest log odds ratio among those present in at least ``min_share``
    of the level's transcripts."""
    sets = [transcript_cues(t) for t in texts]
    levels = np.asarray(levels)
    rows = []
    for level in sorted(set(levels)):
        inside = [s for s, l in zip(sets, levels) if l == level]
        outside = [s for s, l in zip(sets, levels) if l != level]
        counts_in = Counter(c for s in inside for c in s)
        counts_out = Counter(c for s in outside for c in s)
        for cue, n_in in counts_in.items():
            n_out = counts_out.get(cue, 0)
            share_in, share_out = n_in / len(inside), n_out / max(len(outside), 1)
            if share_in < min_share:
                continue
            lor = math.log(((n_in + .5) / (len(inside) - n_in + .5)) / ((n_out + .5) / (len(outside) - n_out + .5)))
            rows.append({"level": level, "cue": cue, "share at level": share_in, "share elsewhere": share_out,
                         "log odds ratio": lor})
    table = pd.DataFrame(rows)
    return table.sort_values(["level", "log odds ratio"], ascending=[True, False]).groupby("level").head(top)


#%% Temporal structure

def move_cue(text, pattern, words_later):
    """The transcript with the first cue tag matching ``pattern`` (regex on the tag, e.g. r'\\{g: ?Nod')
    moved ``words_later`` words to the right (same cues, different placement). None if no match."""
    tags = list(TAG_PATTERN.finditer(text))
    match = next((m for m in tags if re.search(pattern, m.group(0), flags=re.IGNORECASE)), None)
    if match is None:
        return None
    rest = text[:match.start()] + text[match.end():]
    # words outside the tags only (a word inside "{t: First.Person.Single}" is not a word of the sentence)
    tags_rest = [(m.start(), m.end()) for m in re.finditer(r"\{[^}]*\}|\[[^\]]*\]", rest)]
    words = [w for w in re.finditer(r"\w+(?:['’]\w+)*", rest) if not any(a <= w.start() < b for a, b in tags_rest)]
    later = [w for w in words if w.start() >= match.start()]
    if not later:
        return None
    anchor = later[min(words_later, len(later)) - 1].end()
    return rest[:anchor] + " " + match.group(0) + rest[anchor:]


def same_cues_pairs(texts, min_jaccard=0.8):
    """Pairs of transcripts (indices) whose sets of cue labels have a Jaccard index >= min_jaccard,
    with the index: candidates for 'same cues, different placement'."""
    sets = [transcript_cues(t) for t in texts]
    rows = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            union = sets[i] | sets[j]
            if union:
                jac = len(sets[i] & sets[j]) / len(union)
                if jac >= min_jaccard:
                    rows.append((i, j, jac))
    return pd.DataFrame(rows, columns=["i", "j", "jaccard"])
