# -*- coding: utf-8 -*-
"""
Automatic labels of the perceptual-study transcripts (paper "Graphs as a Judge", section VI.A).

Twelve evaluators label every transcript Low = 1, Medium = 2 or High = 3: four methods (FGW,
FGW0 = FGW with alpha = 0, Emb = sentence embedding, LLM) times three settings, plus the RF
baseline (random forest on the number of occurrences of each cue; settings I and P only):

* I (instructed): 10 examples per level, labeled with the level asked of the generator;
* P (perceived): 10 examples per level, labeled with the level perceived by the participants;
* U (unsupervised): no example; FGW / Emb cluster the transcripts (K = 3) and the clusters are
  named with the Hungarian algorithm against the perceived level of the reliable transcripts;
  the LLM is zero-shot.

The unit is the transcript: its two renderings (female and male agent) share the graph and
their ratings are pooled. Everything is done separately for each dimension.

The functions are used by ``examples/auto_labels.ipynb``; the graphs, barycenters and FGW
distances are those of ``graph_multimodalsentence`` and ``ot_distances``, unchanged.
"""

import hashlib
import json
import math
import os
import pickle
import platform
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import carbon

LEVELS = [1, 2, 3]
LEVEL_NAMES = {1: "Low", 2: "Medium", 3: "High"}
NAME_TO_LEVEL = {"low": 1, "medium": 2, "med": 2, "high": 3}


#%% Small helpers

LEVEL_KEYS = ("level", "label", "rating", "score", "value", "prediction", "predicted_level", "answer")


def to_level(value):
    """1, 2, 3 from a number, a level name (Low / Medium / High, any case, e.g. "Level 2" or "High."),
    a one-element list, or an object with a level key ({"level": 2}); NaN otherwise."""
    if value is None or isinstance(value, bool):
        return np.nan
    if isinstance(value, dict):
        key = next((k for k in value if str(k).lower() in LEVEL_KEYS), None)
        return to_level(value[key]) if key is not None else np.nan
    if isinstance(value, (list, tuple)):
        return to_level(value[0]) if len(value) == 1 else np.nan
    if isinstance(value, str):
        text = value.strip().lower()
        if text in NAME_TO_LEVEL:
            return NAME_TO_LEVEL[text]
        words = re.findall(r"low|medium|high|\d+(?:\.\d+)?", text)
        if len(words) != 1:
            return np.nan
        word = words[0]
        if word in NAME_TO_LEVEL:
            return NAME_TO_LEVEL[word]
        value = word
    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan
    if math.isnan(value):
        return np.nan
    return int(value) if value in (1.0, 2.0, 3.0) else np.nan


def round_half_up(x):
    return int(math.floor(x + 0.5))


def likert_to_3(mean_likert, low=1, high=7):
    """Mean Likert rating brought back to three levels: the [low, high] scale is mapped linearly
    onto [1, 3] (low -> 1, middle -> 2, high -> 3), then rounded half up. On a 1-7 scale:
    below 2.5 -> 1 (Low), 2.5 to below 5.5 -> 2 (Medium), 5.5 and above -> 3 (High)."""
    return round_half_up(1 + 2 * (mean_likert - low) / (high - low))


def to_native(value):
    """numpy scalars (e.g. int64 transcript ids) as plain Python values, for JSON."""
    return value.item() if isinstance(value, np.generic) else value


def spearman_or_nan(x, y):
    """Spearman correlation ignoring NaN; NaN when fewer than 3 values or a constant variable."""
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y = x[keep], y[keep]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(spearmanr(x, y)[0])


def short_hash(*parts):
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]


def strip_t_tags(text):
    """The transcript without its linguistic markers {t: ...} (the other cues are kept)."""
    return re.sub(r"\s*\{t:[^}]*\}", "", text)


def hardware_description():
    """CPU (and GPU when torch sees one) of this machine, for cost.csv."""
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            names = [line.split(":", 1)[1].strip() for line in f if line.startswith("model name")]
        if names:
            cpu = names[0]
    except OSError:
        pass
    text = f"{cpu} ({os.cpu_count()} logical cores), {platform.system()} {platform.release()}"
    try:
        import torch
        if torch.cuda.is_available():
            text += f", GPU {torch.cuda.get_device_name(0)}"
    except ImportError:
        pass
    return text


#%% Step 1: human labels

def human_labels(transcripts, ratings, min_ratings=2, reliable_generators=("Gemma", "Mistral"),
                 likert_range=(1, 7)):
    """Perceived level of each transcript of the perceptual study, from the ratings of its two
    renderings, on its manipulated dimension only.

    ``transcripts``: transcript_id, generator, dimension. ``ratings``: transcript_id,
    rated_dimension, likert_mean, rating_3pt (after exclusions).

    Rule: perceived_level = the most frequent rating_3pt; if two or three levels are tied, the
    mean likert_mean of the transcript brought back to three levels (``likert_to_3``).
    reliable = generator in ``reliable_generators`` and n_ratings >= ``min_ratings``.
    """
    dims = transcripts[["transcript_id", "dimension", "generator"]]
    r = ratings.merge(dims, on="transcript_id", how="inner")
    r = r[r["rated_dimension"].str.lower() == r["dimension"].str.lower()]
    r = r.dropna(subset=["rating_3pt"])
    rows = []
    for (tid, dimension, generator), part in r.groupby(["transcript_id", "dimension", "generator"]):
        counts = part["rating_3pt"].astype(int).value_counts()
        top = counts[counts == counts.max()].index.tolist()
        tie = len(top) > 1
        mean_likert = part["likert_mean"].mean()
        level = likert_to_3(mean_likert, *likert_range) if tie else int(top[0])
        rows.append({"transcript_id": tid, "dimension": dimension, "generator": generator,
                     "perceived_level": level, "n_ratings": len(part), "mean_likert": mean_likert,
                     "tie_broken_by_likert": tie})
    out = pd.DataFrame(rows)
    out["reliable"] = out["generator"].isin(reliable_generators) & (out["n_ratings"] >= min_ratings)
    return out


#%% Step 2: draws of the examples

def make_draws(pool, level_column, setting, dimension, n_draws, base_seed, strata, patterns):
    """Example sets of the draws of one setting and dimension.

    ``pool``: the candidate examples (transcript_id, generator, task, ``level_column``).
    ``strata``: the (generator, task) strata, e.g. [("Gemma", "navigation"), ("Gemma", "qa"),
    ("Mistral", "navigation"), ("Mistral", "qa")]; ``patterns``: the number of examples per
    stratum and level, alternating from one draw to the next, e.g. [(3, 2, 2, 3), (2, 3, 3, 2)].
    Draw d uses the seed ``base_seed + d`` (the same for every method).

    A stratum with too few transcripts is NOT completed from another one: all its transcripts are
    taken and the shortage is reported.

    Returns (draws: setting, dimension, draw, level, transcript_id, generator, task;
    shortages: setting, dimension, draw, level, generator, task, wanted, available).
    """
    rows, shortages = [], []
    pool = pool.sort_values("transcript_id")
    for draw in range(n_draws):
        rng = np.random.default_rng(base_seed + draw)
        pattern = patterns[draw % len(patterns)]
        for level in LEVELS:
            for (generator, task), wanted in zip(strata, pattern):
                candidates = pool.loc[(pool["generator"] == generator) & (pool["task"] == task)
                                      & (pool[level_column] == level), "transcript_id"].to_numpy()
                take = min(wanted, len(candidates))
                if take < wanted:
                    shortages.append({"setting": setting, "dimension": dimension, "draw": draw, "level": level,
                                      "generator": generator, "task": task, "wanted": wanted,
                                      "available": len(candidates)})
                for tid in rng.choice(candidates, take, replace=False):
                    rows.append({"setting": setting, "dimension": dimension, "draw": draw, "level": level,
                                 "transcript_id": tid, "generator": generator, "task": task})
    return pd.DataFrame(rows), pd.DataFrame(shortages)


#%% Cost records

class CostLog:
    """Rows of cost.csv: one per (method, setting, phase) block, with wall-clock time and energy
    (CodeCarbon through ``carbon.measure``). The cost of a cached block is saved with the cache
    and read back, so that cost.csv stays complete when results come from the cache."""

    def __init__(self, hardware):
        self.rows = []
        self.hardware = hardware

    def add(self, method, setting, phase, n_items, cost, dimension=None, draw=None, tokens_in=np.nan,
            tokens_out=np.nan, hardware=None, cached=False):
        cost = cost or {}
        self.rows.append({"method": method, "setting": setting, "dimension": dimension, "draw": draw,
                          "phase": phase, "n_items": n_items, "time_s": cost.get("seconds", np.nan),
                          "energy_Wh": 1000 * cost.get("energy_kwh", np.nan),
                          "co2_g": 1000 * cost.get("emissions_kg", np.nan),
                          "hardware": hardware or self.hardware, "tokens_in": tokens_in, "tokens_out": tokens_out,
                          "from_cache": cached})

    def frame(self):
        return pd.DataFrame(self.rows)


def cached_block(path, compute, log, method, setting, phase, n_items_of, dimension=None, draw=None):
    """Runs ``compute()`` (measured) unless ``path`` exists; the result is pickled to ``path`` and
    its cost to ``path + '.cost.json'``. Adds the cost row to ``log`` either way."""
    cost_file = path + ".cost.json"
    if os.path.exists(path):
        with open(path, "rb") as f:
            result = pickle.load(f)
        cost = json.load(open(cost_file)) if os.path.exists(cost_file) else None
        cached = True
    else:
        result, cost = carbon.measure(compute)
        with open(path, "wb") as f:
            pickle.dump(result, f)
        with open(cost_file, "w") as f:
            json.dump(cost, f)
        cached = False
    log.add(method, setting, phase, n_items_of(result), cost, dimension, draw, cached=cached)
    return result


#%% FGW: barycenters, distances, k-means

def fgw_barycenters_of_draw(graphs, examples, alpha, max_iter, seed, structure="temporal"):
    """{level: barycenter Graph} of one draw: one FGW barycenter per level from its examples
    (``compute_barycenter``: number of nodes = median of the examples, the same alpha as the
    classification). The random initialization is seeded with (seed, level)."""
    from graph_multimodalsentence import compute_barycenter
    out = {}
    for level, ids in examples.items():
        np.random.seed([seed, level])
        out[level] = compute_barycenter([graphs[i] for i in ids], alpha=alpha, max_iter=max_iter, structure=structure)
    return out


def barycenter_record(graph):
    """Features X, structure C and weights of a barycenter Graph (for barycenters.pkl)."""
    X = np.asarray(graph.all_matrix_attr())
    return {"X": X, "C": np.asarray(graph.C), "weights": np.ones(len(X)) / len(X)}


def fgw_distances(graphs, targets, centers, alpha, n_jobs=1, structure="temporal"):
    """DataFrame (transcript_id, d_<level>) of the FGW distances of ``targets`` to ``centers``
    ({level or cluster: Graph}). ``structure``: 'temporal' (C = gap / STRUCTURE_SCALE), 'temporal_exp'
    (C = 1 - exp(-gap / EXP_TAU)) or another variant of ``graph_multimodalsentence.STRUCTURE_BASES``
    ('temporal_rel', '_signed', '+dur' node masses...); the structure matrices are computed here, before any
    parallel worker (a worker would see the default EXP_TAU / REL_TAU of the module)."""
    from ot_distances import Fused_Gromov_Wasserstein_distance

    for g in [graphs[t] for t in targets] + list(centers.values()):
        g.distance_matrix(method=structure)

    def one(tid):
        fgw = Fused_Gromov_Wasserstein_distance(alpha=alpha, features_metric="sqeuclidean", method=structure)
        return {"transcript_id": tid, **{f"d_{k}": fgw.graph_d(graphs[tid], c) for k, c in centers.items()}}

    if n_jobs == 1:
        rows = [one(t) for t in targets]
    else:
        from joblib import Parallel, delayed
        rows = Parallel(n_jobs=n_jobs)(delayed(one)(t) for t in targets)
    return pd.DataFrame(rows)


def fgw_kmeans(graphs, ids, alpha, n_init, max_iter, barycenter_max_iter, seed, n_jobs=1, structure="temporal"):
    """FGW k-means (K = 3): centroids are FGW barycenters of their members; each of the ``n_init``
    initializations starts from 3 transcripts drawn at random; the one with the lowest inertia
    (sum of the FGW distances to the centroid) is kept. Returns (centroids {0, 1, 2: Graph},
    inertia, iterations of the kept run)."""
    from graph_multimodalsentence import compute_barycenter
    best = (None, np.inf, 0)
    for init in range(n_init):
        rng = np.random.default_rng([seed, init])
        centers = {c: graphs[t] for c, t in enumerate(rng.choice(ids, 3, replace=False))}
        assignment = None
        for iteration in range(max_iter):
            d = fgw_distances(graphs, ids, centers, alpha, n_jobs, structure).set_index("transcript_id")
            new = d.to_numpy().argmin(axis=1)
            if assignment is not None and np.array_equal(new, assignment):
                break
            assignment = new
            for c in range(3):
                members = [t for t, a in zip(ids, assignment) if a == c]
                if not members:  # empty cluster: restart it from the transcript farthest from its centroid
                    members = [ids[int(d.to_numpy().min(axis=1).argmax())]]
                np.random.seed([seed, init, iteration, c])
                centers[c] = compute_barycenter([graphs[t] for t in members], alpha=alpha,
                                                max_iter=barycenter_max_iter, structure=structure)
        d = fgw_distances(graphs, ids, centers, alpha, n_jobs, structure).set_index("transcript_id")
        inertia = float(d.to_numpy().min(axis=1).sum())
        if inertia < best[1]:
            best = (centers, inertia, iteration + 1)
    return best


def hungarian_mapping(clusters, perceived, reliable):
    """{cluster: level} maximizing the agreement between the clusters and the perceived level,
    computed on the reliable transcripts only (never the instructed level: RQ2 would become
    circular). ``clusters``, ``perceived``, ``reliable``: Series indexed by transcript_id."""
    keep = reliable[reliable].index.intersection(clusters.index).intersection(perceived.dropna().index)
    counts = np.zeros((3, 3))
    for t in keep:
        counts[int(clusters[t]), int(perceived[t]) - 1] += 1
    rows, cols = linear_sum_assignment(-counts)
    return {int(r): int(c) + 1 for r, c in zip(rows, cols)}, int(counts[rows, cols].sum()), len(keep)


#%% Random forest on cue counts

CUE_PATTERN = re.compile(r"\{([fgt]):\s*([^}]*)\}|\[([^\]]*)\]")   # the cues of graph_multimodalsentence


def cue_counts(text, modalities=("f", "g", "t", "i")):
    """{cue: number of occurrences in the transcript}. Cues: facial expressions {f: ...}, gestures {g: ...},
    linguistic markers {t: A, B} (each marker of a tag counted apart) and prosody [ ... ] (modality i), as in
    the graphs of FGW. A cue is named "<modality>:<value>", lower case, spaces normalized (e.g. "g:pointing forward",
    "t:hedges", "i:short pause")."""
    counts = {}
    for modality, value, prosody in CUE_PATTERN.findall(text):
        if prosody:
            modality, values = "i", [re.sub(r"\{[^}]*\}", " ", prosody)]
        else:
            values = value.split(",") if modality == "t" else [value]
        if modality not in modalities:
            continue
        for v in values:
            v = re.sub(r"\s+", " ", v).strip().lower()
            if v:
                key = f"{modality}:{v}"
                counts[key] = counts.get(key, 0) + 1
    return counts


#%% LLM judge

def format_examples(examples, texts, template, separator, level_names, rng):
    """The examples of a draw (list of (transcript_id, level)) written with ``template``
    ({text}, {level}), in a seeded random order."""
    order = rng.permutation(len(examples))
    return separator.join(template.replace("{text}", texts[examples[k][0]])
                          .replace("{level}", level_names[examples[k][1]]) for k in order)


def _local_id(key, expected_ids):
    """'T3', 't3', 'ID: T3', 3 or '3' -> 'T3' when it is one of the expected ids (else None)."""
    text = str(key).strip()
    if text in expected_ids:
        return text
    match = re.search(r"(\d+)", text)
    if match and f"T{int(match.group(1))}" in expected_ids:
        return f"T{int(match.group(1))}"
    return None


def _json_candidates(text):
    """Every JSON object or array that can be decoded from a position of ``text``, in order."""
    decoder, out, position = json.JSONDecoder(), [], 0
    while True:
        starts = [i for i in (text.find("{", position), text.find("[", position)) if i >= 0]
        if not starts:
            return out
        start = min(starts)
        try:
            data, length = decoder.raw_decode(text[start:])
            out.append(data)
            position = start + max(length, 1)
        except ValueError:
            position = start + 1


def _labels_from_json(data, expected_ids, allow_order):
    def from_list(items):
        out = {}
        for k, item in enumerate(items):
            if isinstance(item, dict) and len(item) == 1 and _local_id(next(iter(item)), expected_ids):
                (key, value), = item.items()                  # [{"T1": 2}, {"T2": 3}]
                out[_local_id(key, expected_ids)] = to_level(value)
            elif isinstance(item, dict):
                id_key = next((key for key in item if str(key).lower() in ("id", "transcript_id", "transcript", "t")), None)
                if id_key is not None:
                    local = _local_id(item[id_key], expected_ids)
                elif allow_order and k < len(expected_ids):
                    local = expected_ids[k]
                else:
                    local = None                                # no id: the order is never used by default
                if local is not None:
                    out[local] = to_level(item)
            elif allow_order and k < len(expected_ids):
                out[expected_ids[k]] = to_level(item)
        return out

    if isinstance(data, list):
        return from_list(data)
    if isinstance(data, dict):
        direct = {_local_id(k, expected_ids): v for k, v in data.items()}
        direct = {k: to_level(v) for k, v in direct.items() if k is not None}
        if direct:
            return direct
        lists = [v for v in data.values() if isinstance(v, list) and len(v) > 0]
        return from_list(lists[0]) if lists else {}
    return {}


def parse_llm_labels(text, expected_ids, allow_order=False):
    """{local id: level 1-3} from the LLM's answer. Every JSON object / array of the answer is read
    (an answer may first repeat the format of the prompt) and the one giving a level to the most
    expected ids is kept (the last one on ties). Accepted shapes: {"T1": 2}; {"T1": "High"};
    {"T1": {"level": 2}}; {"T1": [2]}; {"<any key>": [{"id": "T1", "level": 2}, ...]};
    [{"id": "T1", "level": 2}, ...]; [{"T1": 2}, ...]. Ids may be written T1, 1 or "ID: T1".
    Labels given without an id (e.g. [2, 3, 1]) are matched by ORDER only with ``allow_order=True``.
    Raises ValueError when no level can be read."""
    if text is None:
        raise ValueError("empty answer")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"```(?:json)?", "", text).strip()
    candidates = _json_candidates(text)
    if not candidates:
        raise ValueError("no JSON in the answer")
    best = {}
    for data in candidates:
        labels = {k: v for k, v in _labels_from_json(data, expected_ids, allow_order).items()
                  if k in expected_ids and not pd.isna(v)}
        if len(labels) >= len(best) and labels:
            best = labels
    if not best:
        raise ValueError("no level with an expected id in the JSON")
    return best


class LLMJudge:
    """Batched LLM labelling through an OpenAI-compatible chat API, temperature 0, JSON output.

    ``prompt_template``: the prompt of the paper's appendix for the dimension, containing
    ``{examples}`` (replaced by the examples, or by ``no_examples_text`` in zero-shot) and
    ``{transcripts}`` (the batch, one "ID: T<k>" block per transcript). Every request and answer
    is appended to ``raw_file`` (jsonl); an answer already saved for the same request is reused,
    never sent again.
    """

    def __init__(self, client, model, prompt_template, raw_file, batch_size, temperature=0.0,
                 json_mode=True, max_retries=2, max_workers=4, example_template="Transcript: {text}\nLevel: {level}",
                 example_separator="\n\n", transcript_template="ID: {id}\nTranscript: {text}",
                 no_examples_text="", level_names=LEVEL_NAMES, max_tokens=None,
                 retry_suffix="\n\nYour previous answer could not be read. Answer only with the JSON object, "
                              "one level (1, 2 or 3) for every ID."):
        self.client, self.model, self.template = client, model, prompt_template
        self.raw_file, self.batch_size, self.temperature = raw_file, batch_size, temperature
        self.json_mode, self.max_retries, self.max_workers = json_mode, max_retries, max_workers
        self.example_template, self.example_separator = example_template, example_separator
        self.transcript_template, self.no_examples_text = transcript_template, no_examples_text
        self.level_names, self.max_tokens, self.retry_suffix = level_names, max_tokens, retry_suffix
        if "{transcripts}" not in prompt_template:
            raise ValueError("the prompt template has no {transcripts} placeholder: the transcripts would never be sent "
                             f"(placeholders found: {sorted(set(re.findall(r'{[a-z_]+}', prompt_template)))})")
        self.has_examples_placeholder = "{examples}" in prompt_template
        self.saved = {}
        if os.path.exists(raw_file):
            with open(raw_file, encoding="utf-8") as f:
                for line in f:
                    record = json.loads(line)
                    self.saved[record["key"]] = record

    def prompt(self, examples_text, batch, texts):
        block = "\n\n".join(self.transcript_template.replace("{id}", local).replace("{text}", texts[tid])
                            for local, tid in batch)
        return self.template.replace("{examples}", examples_text).replace("{transcripts}", block)

    def _request(self, prompt, attempt, context):
        key = short_hash(self.model, self.temperature, self.json_mode, prompt, attempt)
        if key in self.saved:
            return self.saved[key], True
        kwargs = dict(model=self.model, messages=[{"role": "user", "content": prompt}], temperature=self.temperature)
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.max_tokens:
            kwargs["max_tokens"] = self.max_tokens
        start = time.perf_counter()
        try:
            response = self.client.chat.completions.create(**kwargs)
            text = response.choices[0].message.content if response.choices else None
            usage = response.usage
            record = {"key": key, **context, "attempt": attempt, "prompt": prompt, "response": text,
                      "served_by": getattr(response, "model", self.model),
                      "tokens_in": getattr(usage, "prompt_tokens", None), "tokens_out": getattr(usage, "completion_tokens", None),
                      "latency_s": time.perf_counter() - start, "error": None}
        except Exception as error:  # not saved: retried at the next run
            return {"key": key, **context, "attempt": attempt, "prompt": prompt, "response": None,
                    "error": f"{type(error).__name__}: {error}", "tokens_in": None, "tokens_out": None,
                    "latency_s": time.perf_counter() - start}, False
        return record, False

    def _save(self, record):
        self.saved[record["key"]] = record
        with open(self.raw_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=to_native) + "\n")

    def label(self, targets, texts, examples, seed, context, debug_batches=0):
        """Labels ``targets`` (transcript ids) in shuffled batches of ``batch_size``. ``examples``:
        list of (transcript_id, level), or None for zero-shot. Returns (labels {transcript_id:
        level or NaN}, stats: requests, answers reused, parse failures, tokens). With ``debug_batches``,
        stats["debug"] holds, for the first batches, the prompt, the ids sent, the raw answers and the
        labels read."""
        if examples is not None and not self.has_examples_placeholder:
            raise ValueError("examples are given but the prompt template has no {examples} placeholder")
        rng = np.random.default_rng(seed)
        examples_text = (self.no_examples_text if examples is None else
                         format_examples(examples, texts, self.example_template, self.example_separator,
                                         self.level_names, np.random.default_rng([seed, 1])))
        order = list(rng.permutation(targets))
        batches = [order[k:k + self.batch_size] for k in range(0, len(order), self.batch_size)]
        stats = {"requests": 0, "reused": 0, "failed_batches": 0, "missing_labels": 0, "tokens_in": 0, "tokens_out": 0,
                 "latency_s": 0.0, "records": []}

        def run(b_index):
            batch = [(f"T{k + 1}", tid) for k, tid in enumerate(batches[b_index])]
            expected = [local for local, _ in batch]
            prompt = self.prompt(examples_text, batch, texts)
            labels, records = {}, []
            for attempt in range(self.max_retries + 1):
                # a retry repeats the request with a reminder of the format (at temperature 0 the very same
                # prompt would give the very same answer)
                record, reused = self._request(prompt + (self.retry_suffix if attempt else ""), attempt,
                                               {**context, "batch": b_index,
                                                                 "transcript_ids": [to_native(t) for _, t in batch]})
                try:
                    parsed = parse_llm_labels(record.get("response"), expected)
                    labels.update({k: v for k, v in parsed.items() if not pd.isna(v)})
                    record["parse_error"] = None
                except Exception as error:   # any unexpected answer: counted as a parse failure, retried
                    record["parse_error"] = str(error)
                record["missing"] = [e for e in expected if e not in labels]
                records.append((record, reused))
                if not record["missing"]:
                    break
            debug = None
            if b_index < debug_batches:
                debug = {"batch": b_index, "prompt": prompt, "sent": batch,
                         "answers": [(r.get("attempt"), r.get("response"), r.get("parse_error"), r.get("error")) for r, _ in records],
                         "labels": dict(labels)}
            return batch, labels, records, debug

        with ThreadPoolExecutor(self.max_workers) as pool:
            results = list(pool.map(run, range(len(batches))))
        out = {}
        stats["debug"] = [r[3] for r in results if r[3] is not None]
        for batch, labels, records, _ in results:
            for record, reused in records:
                stats["reused" if reused else "requests"] += 1
                stats["tokens_in"] += record.get("tokens_in") or 0
                stats["tokens_out"] += record.get("tokens_out") or 0
                stats["latency_s"] += record.get("latency_s") or 0.0
                stats["records"].append({k: record.get(k) for k in ["served_by", "tokens_in", "tokens_out", "latency_s"]})
                if not reused and record.get("error") is None:
                    self._save(record)
            if any(local not in labels for local, _ in batch):
                stats["failed_batches"] += 1
            for local, tid in batch:
                out[tid] = labels.get(local, np.nan)
                stats["missing_labels"] += local not in labels
        return out, stats


def print_debug(debug, texts, describe=None, prompt_chars=(1200, 600), text_chars=90):
    """Prints the debug records of ``LLMJudge.label``: the prompt (beginning and end), each transcript
    sent (local id, transcript_id, ``describe(transcript_id)``, start of its text and whether that text
    is in the prompt), the raw answers and the labels read for each transcript."""
    for d in debug:
        prompt = d["prompt"]
        head, tail = prompt_chars
        print(f"\n===== batch {d['batch']}: prompt of {len(prompt)} characters")
        print(prompt if len(prompt) <= head + tail else prompt[:head] + "\n[...]\n" + prompt[-tail:])
        print("----- transcripts sent")
        for local, tid in d["sent"]:
            text = " ".join(str(texts.get(tid, "")).split())
            in_prompt = text[:200] in " ".join(prompt.split())
            extra = f" | {describe(tid)}" if describe else ""
            print(f"  {local} -> transcript {tid}{extra} | text in prompt: {in_prompt} | {text[:text_chars]}")
        for attempt, response, parse_error, error in d["answers"]:
            print(f"----- answer (attempt {attempt})" + (f" PARSE ERROR: {parse_error}" if parse_error else "")
                  + (f" REQUEST ERROR: {error}" if error else ""))
            print(str(response)[:1500])
        print("----- labels read: " + ", ".join(f"{local} (transcript {tid}): {d['labels'].get(local, 'NaN')}"
                                               for local, tid in d["sent"]))


#%% Checks

def check_outputs(auto, draws, max_share=0.8):
    """The controls of the notebook. Returns a dict of DataFrames (empty = fine)."""
    checks = {}
    ex = draws[["setting", "dimension", "draw", "transcript_id"]].assign(is_ex=True)
    labeled = auto[auto["setting"] != "U"].merge(ex, on=["setting", "dimension", "draw", "transcript_id"], how="inner")
    checks["example also evaluated in its draw"] = labeled
    checks["GPT transcript among the examples"] = draws[draws["generator"].str.lower() == "gpt"]
    checks["more than one row per (evaluator, dimension, draw, transcript)"] = (
        auto.assign(draw=auto["draw"].fillna(-1))
        .groupby(["evaluator", "dimension", "draw", "transcript_id"]).size().loc[lambda s: s > 1].reset_index(name="rows"))
    dist = (auto.dropna(subset=["label"]).groupby(["evaluator", "dimension", "generator"])["label"]
            .value_counts(normalize=True).rename("share").reset_index())
    checks["label share above threshold"] = dist[dist["share"] > max_share]
    return checks
