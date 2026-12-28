# -*- coding: utf-8 -*-
"""
Temporal patterns read from the sentence graphs (examples/graph_patterns.ipynb).

* Prototypes: FGW barycenters of the sentences of one level. Each barycenter node is named by the cues
  that the FGW plans of the sentences send to it (``label_mass``), its position is its gap to the start
  node, and the gaps of its structure matrix C give the typical relations between cues (``close_pairs``).
* Structure-cost decomposition: the Gromov-Wasserstein term of FGW between a sentence and a barycenter is
  a sum over the pairs of cues of the sentence (``pair_mismatch``); ``relation_support`` compares, for each
  pair of cue types, the mismatch with the barycenter of the sentence's own level and with the others.
* Empirical pairs: ``ordered_pairs`` lists, for every sentence, the pairs of cues (first, second) with
  their gap; ``pair_statistics`` gives, per level, the share of sentences that contain a pair and its gaps
  (frequency and timing mixed); ``pair_timing`` separates the timing: among the sentences with both cues,
  how often B follows A closely, against the onsets permuted within each sentence.
* Dictionary: FGW dictionary learning (Vincent-Cuaz et al., ICML 2021, POT): D atoms (small graphs with
  features and structure) such that each sentence is close to a convex combination of them;
  ``describe_atom`` names each atom node by the cues whose features are nearest (the atoms share the same
  node order, so the plans of the sentences cannot tell the atoms apart).

Gaps are in words. ``gaps_from_C`` inverts the structure ("temporal": C * STRUCTURE_SCALE, "temporal_exp":
-EXP_TAU * log(1 - C)); for a barycenter or an atom, C is an average of structures, so the gap read is a
typical gap, not an observed one.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal

import graph_multimodalsentence as gm

START = "start"
# Gaps read from an exponential structure saturate: beyond about 4 * EXP_TAU words, C is about 1 and the
# gap cannot be read back; gaps_from_C caps them at MAX_READ_GAP words ("far").
MAX_READ_GAP = 25


#%% Nodes and gaps

def node_labels(graph):
    """Cue labels of the nodes of a sentence graph, in node order ("f:smile", ..., "start")."""
    return [cue.label for cue in graph.node_cues()]


def gaps_from_C(C, structure="temporal_exp"):
    """Gaps in words from a structure matrix ("temporal" or "temporal_exp"), at most MAX_READ_GAP."""
    C = np.clip(np.asarray(C, dtype=float), 0, None)
    if structure == "temporal":
        return np.minimum(C * gm.STRUCTURE_SCALE, MAX_READ_GAP)
    if structure == "temporal_exp":
        return np.minimum(np.abs(-gm.EXP_TAU * np.log(np.clip(1 - C, 1e-12, None))), MAX_READ_GAP)
    raise ValueError(f"gaps_from_C: structure '{structure}' not supported")


def shuffle_time(graph, rng, structure="temporal_exp"):
    """Control: permutes the rows and columns of C among the cue nodes (the start node, last, keeps its
    place); features and the set of gaps are unchanged, each cue takes the temporal position of another."""
    C = graph.distance_matrix(method=structure)
    n = len(C) - 1
    order = np.concatenate([rng.permutation(n), [n]])
    graph.C = C[np.ix_(order, order)]
    graph.name_struct_dist = structure
    return graph


#%% Naming the nodes of a prototype (barycenter or atom)

def label_mass(labels_list, plans, n_target, weights=None):
    """Mass of each cue label sent to each target node by the FGW plans.

    labels_list : list (one per sentence) of the node labels of the sentence
    plans : list of plans T (n_nodes_sentence, n_target)
    weights : optional weight per sentence (e.g. its weight on an atom)
    Returns a DataFrame (node, label, mass, share), share = mass / total mass of the node."""
    rows = {}
    for k, (labels, T) in enumerate(zip(labels_list, plans)):
        w = 1.0 if weights is None else weights[k]
        if w == 0:
            continue
        T = np.asarray(T)
        for i, label in enumerate(labels):
            for j in range(n_target):
                if T[i, j] > 0:
                    rows[(j, label)] = rows.get((j, label), 0.0) + w * T[i, j]
    out = pd.DataFrame([{"node": j, "label": l, "mass": m} for (j, l), m in rows.items()])
    if out.empty:
        return pd.DataFrame(columns=["node", "label", "mass", "share"])
    out["share"] = out["mass"] / out.groupby("node")["mass"].transform("sum")
    return out.sort_values(["node", "share"], ascending=[True, False]).reset_index(drop=True)


def describe_prototype(C, masses, structure="temporal_exp", top=3):
    """One row per node of a prototype: main label and its share, the `top` labels, the modality shares,
    the node mass and its position (gap to the start node, the node that receives most start mass).
    Sorted by position. ``masses``: output of ``label_mass``."""
    gaps = gaps_from_C(C, structure)
    node_mass = masses.groupby("node")["mass"].sum()
    start_share = masses[masses["label"] == START].set_index("node")["share"]
    start_node = start_share.idxmax() if len(start_share) else None
    rows = []
    for node in range(len(C)):
        m = masses[masses["node"] == node]
        if m.empty:
            rows.append({"node": node, "main_label": None, "main_share": 0.0, "top_labels": "", "mass": 0.0,
                         "position": np.nan})
            continue
        modality = m.assign(mod=m["label"].map(lambda l: l.split(":")[0])).groupby("mod")["share"].sum()
        rows.append({
            "node": node,
            "main_label": m.iloc[0]["label"],
            "main_share": m.iloc[0]["share"],
            "top_labels": ", ".join(f"{l} ({s:.0%})" for l, s in zip(m["label"][:top], m["share"][:top])),
            "modalities": ", ".join(f"{k} {v:.0%}" for k, v in modality.sort_values(ascending=False).items()),
            "mass": node_mass.get(node, 0.0),
            "position": gaps[start_node, node] if start_node is not None else np.nan,
        })
    out = pd.DataFrame(rows)
    out["mass"] = out["mass"] / out["mass"].sum()
    return out.sort_values("position").reset_index(drop=True)


def close_pairs(C, table, structure="temporal_exp", max_gap=3.0):
    """Pairs of prototype nodes (start node excluded) whose typical gap is at most ``max_gap`` words,
    named by their main labels, the earlier node first. ``table``: output of ``describe_prototype``."""
    gaps = gaps_from_C(C, structure)
    info = table.set_index("node")
    nodes = [n for n in info.index if info.loc[n, "main_label"] not in (None, START)]
    rows = []
    for a in range(len(nodes)):
        for b in range(a + 1, len(nodes)):
            i, k = nodes[a], nodes[b]
            if gaps[i, k] <= max_gap:
                first, second = (i, k) if info.loc[i, "position"] <= info.loc[k, "position"] else (k, i)
                rows.append({"first": info.loc[first, "main_label"], "second": info.loc[second, "main_label"],
                             "gap": gaps[i, k],
                             "first_position": info.loc[first, "position"],
                             "second_position": info.loc[second, "position"],
                             "min_share": min(info.loc[i, "main_share"], info.loc[k, "main_share"])})
    return pd.DataFrame(rows, columns=["first", "second", "gap", "first_position", "second_position", "min_share"])


#%% Decomposition of the structure cost

def pair_mismatch(C1, C2, T):
    """Mismatch of each pair (i, k) of nodes of graph 1 with graph 2 under the plan T:
    sum_jl (C1_ik - C2_jl)^2 T_ij T_kl / (p_i p_k), i.e. the mean squared difference between the
    structure of the pair and the structure of the pairs it is sent to. The Gromov-Wasserstein term of FGW
    is sum_ik p_i p_k mismatch_ik."""
    C1, C2, T = np.asarray(C1), np.asarray(C2), np.asarray(T)
    p = T.sum(axis=1)
    contrib = (C1 ** 2) * np.outer(p, p) - 2 * C1 * (T @ C2 @ T.T) + T @ (C2 ** 2) @ T.T
    denom = np.outer(p, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 0, contrib / denom, np.nan)


def ordered_key(graph, i, k):
    """(first label, second label) of the cues i and k of a sentence graph: the earlier onset first,
    then alphabetical order; the start node is always first."""
    cues = graph.node_cues()
    a, b = cues[i], cues[k]
    if b.label == START or (a.label != START and (b.onset, b.label) < (a.onset, a.label)):
        a, b = b, a
    return a.label, b.label


def relation_support(graphs, levels, barycenters, alpha, structure="temporal_exp", sentence_ids=None):
    """For each sentence and each pair of its cues, the mismatch of the pair with the barycenter of its own
    level and the mean mismatch with the barycenters of the other levels (``pair_mismatch``, under the FGW
    plans). support = other - own: > 0 when the temporal relation of the pair is closer to the prototype of
    the sentence's level than to the others.

    barycenters : {level: [barycenter Graph, ...]} (several repeats are averaged)
    sentence_ids : optional id of each sentence (default: its index in ``graphs``)
    Returns one row per (sentence, pair)."""
    from ot_distances import Fused_Gromov_Wasserstein_distance
    fgw = Fused_Gromov_Wasserstein_distance(alpha=alpha, features_metric="sqeuclidean", method=structure)
    rows = []
    for s, (graph, level) in enumerate(zip(graphs, levels)):
        C1 = graph.distance_matrix(method=structure)
        mismatch = {}
        for lev, bars in barycenters.items():
            ms = []
            for b in bars:
                fgw.graph_d(graph, b)
                ms.append(pair_mismatch(C1, b.distance_matrix(method=structure), fgw.transp))
            mismatch[lev] = np.mean(ms, axis=0)
        own = mismatch[level]
        other = np.mean([m for lev, m in mismatch.items() if lev != level], axis=0)
        n = len(C1)
        for i in range(n):
            for k in range(i + 1, n):
                first, second = ordered_key(graph, i, k)
                rows.append({"sentence": s if sentence_ids is None else sentence_ids[s], "level": level,
                             "first": first, "second": second,
                             "own": own[i, k], "other": other[i, k], "support": other[i, k] - own[i, k]})
    return pd.DataFrame(rows)


def summarize_support(support, min_sentences=20, n_boot=2000, seed=0):
    """Mean support per (level, first, second) over sentences (a pair counted once per sentence: mean of its
    occurrences), with a bootstrap 95% interval over sentences; pairs seen in fewer than ``min_sentences``
    sentences of the level are dropped."""
    rng = np.random.default_rng(seed)
    per_sentence = support.groupby(["level", "first", "second", "sentence"])["support"].mean().reset_index()
    rows = []
    for (level, first, second), part in per_sentence.groupby(["level", "first", "second"]):
        values = part["support"].to_numpy()
        if len(values) < min_sentences:
            continue
        boots = rng.choice(values, (n_boot, len(values))).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"level": level, "first": first, "second": second, "n_sentences": len(values),
                     "support": values.mean(), "low": lo, "high": hi})
    return pd.DataFrame(rows).sort_values(["level", "support"], ascending=[True, False]).reset_index(drop=True)


#%% Empirical pairs

def ordered_pairs(graph, max_gap=None):
    """Pairs of cues of a sentence graph (start node excluded): (first, second) labels, onset difference
    (words) and gap (words, 0 if they overlap). Several occurrences of a pair in a sentence are all listed."""
    cues = graph.cues
    rows = []
    for i in range(len(cues)):
        for k in range(i + 1, len(cues)):
            a, b = cues[i], cues[k]
            if (b.onset, b.label) < (a.onset, a.label):
                a, b = b, a
            gap = gm.temporal_gap(a, b)
            if max_gap is None or gap <= max_gap:
                rows.append({"first": a.label, "second": b.label, "onset_diff": b.onset - a.onset, "gap": gap})
    return rows


def pair_statistics(graphs, levels, level_order, max_gap=3, min_sentences=30):
    """Per ordered pair of cue types (first, second): for each level, the share of sentences where
    ``second`` occurs within ``max_gap`` words after ``first`` (gap <= max_gap), and the median onset
    difference; chi-square test of presence x level (3 x 2 table); max_ratio = (largest share + .01) /
    (smallest share + .01). Pairs present in fewer than
    ``min_sentences`` sentences in total are dropped. The p-values are corrected with Benjamini-Hochberg
    (column ``q``)."""
    level_counts = pd.Series(levels).value_counts()
    rows = []
    for s, (graph, level) in enumerate(zip(graphs, levels)):
        for r in ordered_pairs(graph, max_gap=max_gap):
            rows.append({"sentence": s, "level": level, **r})
    pairs = pd.DataFrame(rows)
    if pairs.empty:
        return pairs
    present = pairs.groupby(["first", "second", "level"])["sentence"].nunique().unstack("level", fill_value=0)
    onset = pairs.groupby(["first", "second", "level"])["onset_diff"].median().unstack("level")
    out = []
    for key, counts in present.iterrows():
        if counts.sum() < min_sentences:
            continue
        row = {"first": key[0], "second": key[1], "n_sentences": int(counts.sum())}
        table = []
        for level in level_order:
            c = int(counts.get(level, 0))
            n = int(level_counts.get(level, 0))
            row[f"share_{level}"] = c / n if n else np.nan
            row[f"onset_diff_{level}"] = onset.loc[key].get(level, np.nan)
            table.append([c, n - c])
        table = np.array(table)
        row["p"] = chi2_contingency(table)[1] if (table.sum(axis=0) > 0).all() else np.nan
        shares = [row[f"share_{l}"] for l in level_order]
        row["max_ratio"] = (max(shares) + 0.01) / (min(shares) + 0.01)
        out.append(row)
    out = pd.DataFrame(out)
    out["q"] = benjamini_hochberg(out["p"].to_numpy())
    return out.sort_values("p").reset_index(drop=True)


def _close_keys(cues, onsets, max_gap):
    """Set of (first, second) labels of the pairs of cues at most max_gap words apart, the earlier first."""
    keys = set()
    n = len(cues)
    for i in range(n):
        for k in range(i + 1, n):
            a, b = (i, k) if (onsets[i], cues[i].label) <= (onsets[k], cues[k].label) else (k, i)
            gap = max(0, max(onsets[a], onsets[b]) - min(onsets[a] + cues[a].duration, onsets[b] + cues[b].duration))
            if gap <= max_gap:
                keys.add((cues[a].label, cues[b].label))
    return keys


def pair_timing(graphs, levels, level_order, max_gap=3, min_both=30, n_perm=20, seed=0):
    """Timing of the pairs of cue types, separated from their frequency.

    For each ordered pair (A, B), among the sentences that contain both A and B ("both"), the share where B
    starts at most ``max_gap`` words after A ("close"), compared with the same share when the onsets are
    permuted among the cues of each sentence (``n_perm`` permutations; each cue keeps its duration):
    ``lift`` = close / expected (> 1: B tends to follow A closely, < 1: they keep apart), ``z`` = (observed
    count - mean permuted count) / sd, over all levels. ``p_level``: chi-square test of close x level among
    the sentences with both (does the timing of the pair change with the level?). q = Benjamini-Hochberg.
    Pairs with fewer than ``min_both`` sentences with both are dropped."""
    from collections import Counter, defaultdict
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    both = defaultdict(Counter)
    observed = defaultdict(Counter)
    permuted = defaultdict(Counter)                   # summed over the permutations, per level
    permuted_total = defaultdict(lambda: np.zeros(n_perm))
    for graph, level in zip(graphs, levels):
        cues = graph.cues
        if len(cues) < 2:
            continue
        counts = Counter(c.label for c in cues)
        for a in counts:
            for b in counts:
                if a != b or counts[a] >= 2:
                    both[a, b][level] += 1
        onsets = np.array([c.onset for c in cues])
        for key in _close_keys(cues, onsets, max_gap):
            observed[key][level] += 1
        for p in range(n_perm):
            for key in _close_keys(cues, rng.permutation(onsets), max_gap):
                permuted[key][level] += 1
                permuted_total[key][p] += 1
    rows = []
    for key, by_level in both.items():
        n_both = sum(by_level.values())
        if n_both < min_both:
            continue
        row = {"first": key[0], "second": key[1], "n_both": n_both}
        table = []
        for level in level_order:
            nb, ob, pe = by_level.get(level, 0), observed[key].get(level, 0), permuted[key].get(level, 0) / n_perm
            row[f"both_{level}"] = nb
            row[f"close_{level}"] = ob / nb if nb else np.nan
            row[f"expected_{level}"] = pe / nb if nb else np.nan
            if nb >= 5:
                table.append([ob, nb - ob])
        obs_total = sum(observed[key].values())
        perm = permuted_total[key]
        row["close"] = obs_total / n_both
        row["expected"] = perm.mean() / n_both
        row["lift"] = row["close"] / row["expected"] if row["expected"] > 0 else np.nan
        row["z"] = (obs_total - perm.mean()) / max(perm.std(), 0.5)
        row["p_timing"] = 2 * norm.sf(abs(row["z"]))
        table = np.array(table)
        row["p_level"] = (chi2_contingency(table)[1]
                          if len(table) >= 2 and (table.sum(axis=0) > 0).all() else np.nan)
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["q_timing"] = benjamini_hochberg(out["p_timing"].to_numpy())
    out["q_level"] = benjamini_hochberg(out["p_level"].to_numpy())
    return out.sort_values("z", ascending=False).reset_index(drop=True)


def benjamini_hochberg(p):
    """Benjamini-Hochberg adjusted p-values (NaN kept)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = np.minimum(ranked, 1)
    q[ok] = out
    return q


#%% Dictionary

def init_atoms(graphs, n_atoms, n_nodes, rng, structure="temporal_exp"):
    """Initial atoms: n_atoms training graphs with at least n_nodes nodes, each reduced to n_nodes nodes
    (random cues, the start node kept). POT's default initialization (random features of scale 1) is far
    from the scaled embeddings (norm about 0.7) and the learning then diverges."""
    big = [g for g in graphs if len(g.nodes()) >= n_nodes]
    if len(big) < n_atoms:
        raise ValueError(f"fewer than {n_atoms} graphs with at least {n_nodes} nodes")
    Cs, Ys = [], []
    for k in rng.choice(len(big), n_atoms, replace=False):
        g = big[k]
        n = len(g.nodes())
        idx = np.sort(np.concatenate([rng.choice(n - 1, n_nodes - 1, replace=False), [n - 1]]))
        Cs.append(g.distance_matrix(method=structure)[np.ix_(idx, idx)])
        Ys.append(g.all_matrix_attr()[idx])
    return np.array(Cs), np.array(Ys)


def cue_vocabulary(graphs):
    """{label: feature} of the cues (and the start node) of a list of sentence graphs."""
    vocab = {}
    for g in graphs:
        for label, feature in zip(node_labels(g), g.all_matrix_attr()):
            vocab.setdefault(label, feature)
    return vocab


def describe_atom(C, Y, vocab, structure="temporal_exp", top=3):
    """One row per node of an atom, named by the cues whose features are nearest to the node feature
    (squared distance, the FGW feature cost): main label, its distance, the `top` nearest; position = gap to
    the node nearest to the start node. Sorted by position."""
    labels = list(vocab)
    F = np.array([vocab[l] for l in labels])
    D = ((Y[:, None, :] - F[None, :, :]) ** 2).sum(axis=2)
    gaps = gaps_from_C(C, structure)
    start_node = int(np.argmin(D[:, labels.index(START)])) if START in labels else None
    rows = []
    for node in range(len(C)):
        order = np.argsort(D[node])
        rows.append({"node": node, "main_label": labels[order[0]], "distance": D[node, order[0]],
                     "nearest": ", ".join(f"{labels[o]} ({D[node, o]:.2f})" for o in order[:top]),
                     "position": gaps[start_node, node] if start_node is not None else np.nan})
    return pd.DataFrame(rows).sort_values("position").reset_index(drop=True)


def atom_pairs(C, table, structure="temporal_exp", max_gap=3.0, max_distance=None):
    """Pairs of atom nodes (start node excluded) at most ``max_gap`` words apart, named by their nearest
    cues, the earlier first; nodes farther than ``max_distance`` from any cue are left out."""
    gaps = gaps_from_C(C, structure)
    info = table.set_index("node")
    nodes = [n for n in info.index if info.loc[n, "main_label"] != START
             and (max_distance is None or info.loc[n, "distance"] <= max_distance)]
    rows = []
    for a in range(len(nodes)):
        for b in range(a + 1, len(nodes)):
            i, k = nodes[a], nodes[b]
            if gaps[i, k] <= max_gap:
                first, second = (i, k) if info.loc[i, "position"] <= info.loc[k, "position"] else (k, i)
                rows.append({"first": info.loc[first, "main_label"], "second": info.loc[second, "main_label"],
                             "gap": gaps[i, k], "first_position": info.loc[first, "position"]})
    return pd.DataFrame(rows, columns=["first", "second", "gap", "first_position"]).sort_values("gap").reset_index(drop=True)


def unmix(graphs, Cdict, Ydict, alpha, structure="temporal_exp"):
    """FGW linear unmixing of each graph on the dictionary: weights (n_graphs, D), plans, reconstruction
    errors."""
    import ot
    weights, plans, errors = [], [], []
    for graph in graphs:
        w, _, _, T, err = ot.gromov.fused_gromov_wasserstein_linear_unmixing(
            graph.distance_matrix(method=structure), graph.all_matrix_attr(), Cdict, Ydict, alpha=alpha)
        weights.append(np.asarray(w))
        plans.append(np.asarray(T))
        errors.append(float(err))
    return np.array(weights), plans, np.array(errors)


def weights_by_level(weights, levels, level_order):
    """Mean weight of each atom per level and Kruskal-Wallis test of the weight across levels
    (Benjamini-Hochberg ``q`` over the atoms)."""
    levels = np.asarray(levels)
    rows = []
    for d in range(weights.shape[1]):
        groups = [weights[levels == l, d] for l in level_order]
        row = {"atom": d, **{f"mean_{l}": g.mean() for l, g in zip(level_order, groups)}}
        row["p"] = kruskal(*groups).pvalue if all(len(g) for g in groups) and weights[:, d].std() > 0 else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    out["q"] = benjamini_hochberg(out["p"].to_numpy())
    return out


#%% LaTeX

def _latex_label(label):
    """A cue label for LaTeX: inner {t: ...} tags removed, special characters escaped."""
    import re
    label = re.sub(r"\{[^}]*\}", "", label)
    label = re.sub(r"\s+", " ", label).strip()
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("$", r"\$"), ("{", r"\{"), ("}", r"\}")]:
        label = label.replace(a, b)
    return label


def atoms_latex(atom_nodes, weights, accuracy, level_order, max_distance=0.5, max_nodes=5,
                caption=None, label="tab:atoms"):
    """LaTeX table of the dictionary atoms: for each dimension and atom, its named nodes (cue within
    ``max_distance``, start node and far nodes left out, sorted by position, at most ``max_nodes``) with their
    position in words, the mean weight per level (the largest in bold when q < .05) and q.

    atom_nodes : atom_nodes.csv; weights : {dimension: atom_weights_<dimension>.csv};
    accuracy : dictionary_accuracy.csv (for the caption)."""
    def fmt(x):
        return f"{x:.2f}".replace("0.", ".", 1) if x < 1 else f"{x:.2f}"

    def fmt_q(q):
        if pd.isna(q):
            return "--"
        return "$<$.001" if q < .001 else f"{q:.3f}".replace("0.", ".", 1)

    lines = [r"\begin{table*}[t]", r"\centering", r"\small"]
    if caption is None:
        acc = accuracy.set_index(["dimension", "graphs"])["accuracy"]
        parts = [f"{d}: {fmt(acc[d, 'original'])}" + (f" ({fmt(acc[d, 'time-shuffled'])} with the onsets shuffled)"
                                                       if (d, "time-shuffled") in acc.index else "")
                 for d in weights]
        caption = ("FGW dictionary atoms (6 atoms per dimension, learned on the generated sentences of all levels). "
                   "Pattern: the cues nearest to the atom nodes, at their position (words from the start of the "
                   "sentence; start node and nodes far from the start left out). Low/Med/High: mean weight of the "
                   "atom in the sentences of each instructed level (held-out sentences; the weights of a sentence "
                   "sum to 1); $q$: Kruskal-Wallis test, Benjamini-Hochberg correction. Accuracy of a logistic "
                   "regression predicting the level from the weights (5-fold, chance = .33): " + "; ".join(parts) + ".")
    lines += [rf"\caption{{{caption}}}", rf"\label{{{label}}}",
              r"\begin{tabular}{l c p{9.5cm} ccc c}", r"\toprule",
              r"Dim. & Atom & Pattern (cue @ word) & " + " & ".join("Med" if l == "Medium" else l for l in level_order)
              + r" & $q$ \\", r"\midrule"]
    for k, (dimension, w) in enumerate(weights.items()):
        if k:
            lines.append(r"\midrule")
        nodes = atom_nodes[atom_nodes["dimension"] == dimension]
        w = w.set_index("atom")
        for i, atom in enumerate(w.index):
            part = nodes[(nodes["atom"] == atom) & (nodes["distance"] <= max_distance)
                         & (nodes["main_label"] != START) & (nodes["position"] < MAX_READ_GAP)]
            part = part.sort_values("position").drop_duplicates("main_label").head(max_nodes)
            pattern = ", ".join(rf"\texttt{{{_latex_label(l)}}} @{p:.0f}" for l, p in zip(part["main_label"], part["position"]))
            means = [w.loc[atom, f"mean_{l}"] for l in level_order]
            best = int(np.argmax(means))
            cells = [rf"\textbf{{{fmt(m)}}}" if j == best and w.loc[atom, "q"] < .05 else fmt(m)
                     for j, m in enumerate(means)]
            first = dimension.capitalize() if i == 0 else ""
            lines.append(f"{first} & {atom} & {pattern or '--'} & " + " & ".join(cells) + f" & {fmt_q(w.loc[atom, 'q'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def atoms_compare_latex(atom_nodes, weights_a, weights_b, level_order, name_a="Instructed", name_b="Perceived",
                        max_distance=0.5, max_nodes=4, caption="", label="tab:atoms_compare"):
    """LaTeX table: the same atoms (named from ``atom_nodes``) with their mean weight per level in two label
    sets (e.g. instructed levels of the generated corpus and perceived levels of the rated transcripts), each
    with its q; the largest weight in bold when q < .05.
    weights_a, weights_b : {dimension: atom_weights DataFrame}."""
    def fmt(x):
        return f"{x:.2f}".replace("0.", ".", 1)

    def fmt_q(q):
        return "--" if pd.isna(q) else ("$<$.001" if q < .001 else f"{q:.3f}".replace("0.", ".", 1))

    def cells(w, atom):
        means = [w.loc[atom, f"mean_{l}"] for l in level_order]
        best = int(np.argmax(means))
        out = [rf"\textbf{{{fmt(m)}}}" if j == best and w.loc[atom, "q"] < .05 else fmt(m) for j, m in enumerate(means)]
        return out + [fmt_q(w.loc[atom, "q"])]

    heads = ["Med" if l == "Medium" else l for l in level_order]
    n = len(level_order) + 1
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{l c p{6.5cm} " + "c" * n + " " + "c" * n + "}", r"\toprule",
             rf" & & & \multicolumn{{{n}}}{{c}}{{{name_a}}} & \multicolumn{{{n}}}{{c}}{{{name_b}}} \\",
             rf"\cmidrule(lr){{4-{3 + n}}} \cmidrule(lr){{{4 + n}-{3 + 2 * n}}}",
             "Dim. & Atom & Pattern (cue @ word) & " + " & ".join(heads + ["$q$"] + heads + ["$q$"]) + r" \\",
             r"\midrule"]
    for k, dimension in enumerate(weights_a):
        if k:
            lines.append(r"\midrule")
        nodes = atom_nodes[atom_nodes["dimension"] == dimension]
        wa, wb = weights_a[dimension].set_index("atom"), weights_b[dimension].set_index("atom")
        for i, atom in enumerate(wa.index):
            part = nodes[(nodes["atom"] == atom) & (nodes["distance"] <= max_distance)
                         & (nodes["main_label"] != START) & (nodes["position"] < MAX_READ_GAP)]
            part = part.sort_values("position").drop_duplicates("main_label").head(max_nodes)
            pattern = ", ".join(rf"\texttt{{{_latex_label(l)}}} @{p:.0f}" for l, p in zip(part["main_label"], part["position"]))
            first = dimension.capitalize() if i == 0 else ""
            lines.append(f"{first} & {atom} & {pattern or '--'} & " + " & ".join(cells(wa, atom) + cells(wb, atom)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)
