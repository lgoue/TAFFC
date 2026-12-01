# -*- coding: utf-8 -*-
"""
Energy and CO2 of the classification methods.

Local computations (graphs, embeddings, FGW barycenters and distances, k-means) are measured with
CodeCarbon (``pip install codecarbon``): CPU, GPU and RAM power of this machine over the time of
the computation, times the carbon intensity of ``COUNTRY``'s electricity. Without CodeCarbon only
the duration is recorded.

Results cached by ``per_model`` keep their cost in a ``.carbon.json`` file next to the cache, so the
totals stay right when a later run reads the cache instead of computing again.

Every measured step is a record (method, step, classifications, seconds, energy_kwh, emissions_kg);
``save_carbon`` writes the records of a method to ``carbon_<method>_<dimension>.csv`` and
``compare_carbon`` puts the methods side by side, per classification. Requests to an LLM API are
estimated from the answers with EcoLogits in the LLM notebook and recorded with ``record``.
"""

import json
import logging
import os
import time
import warnings
from contextlib import contextmanager

import pandas as pd

COUNTRY = "FRA"     # ISO code of the country whose electricity mix is used (e.g. "FRA", "USA")
RECORDS = []        # every record of this session


def _tracker():
    try:
        from codecarbon import OfflineEmissionsTracker
    except ImportError:
        return None
    logging.getLogger("codecarbon").setLevel(logging.ERROR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return OfflineEmissionsTracker(country_iso_code=COUNTRY, log_level="error", save_to_file=False,
                                           measure_power_secs=1, tracking_mode="process")
        except Exception as error:  # e.g. no permission to read the power counters
            print("CodeCarbon unavailable:", error)
            return None


def measure(fn):
    """Runs ``fn()`` and returns (its result, cost dict: seconds, energy_kwh, emissions_kg)."""
    tracker = _tracker()
    start = time.perf_counter()
    if tracker is not None:
        tracker.start()
    try:
        result = fn()
    finally:
        cost = {"seconds": time.perf_counter() - start, "energy_kwh": float("nan"), "emissions_kg": float("nan")}
        if tracker is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    emissions = tracker.stop()
                    cost["energy_kwh"] = float(tracker.final_emissions_data.energy_consumed)
                    cost["emissions_kg"] = float(emissions)
                except Exception:
                    pass
    return result, cost


def cost_path(cache_path):
    return os.path.splitext(cache_path)[0] + ".carbon.json"


def save_cost(cache_path, cost):
    with open(cost_path(cache_path), "w") as f:
        json.dump(cost, f)


def load_cost(cache_path):
    """The cost saved with a cached result, or None (cache made before the tracker existed)."""
    path = cost_path(cache_path)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def record(method, step, classifications, cost, **keys):
    """Adds one record (``cost``: dict with seconds, energy_kwh, emissions_kg; None: unknown)."""
    cost = cost or {"seconds": float("nan"), "energy_kwh": float("nan"), "emissions_kg": float("nan")}
    identity = repr((method, step, sorted(keys.items(), key=lambda kv: kv[0])))
    RECORDS[:] = [r for r in RECORDS if r["id"] != identity]   # a cell run again replaces its records
    RECORDS.append({"id": identity, "method": method, "step": step, "classifications": classifications, **keys,
                    **{k: cost.get(k, float("nan")) for k in
                       ["seconds", "energy_kwh", "emissions_kg", "energy_kwh_low", "energy_kwh_high",
                        "emissions_kg_low", "emissions_kg_high"]}})


@contextmanager
def section(method, step, classifications=0, **keys):
    """Measures a block of code (e.g. building the graphs) as one record of ``method``."""
    tracker = _tracker()
    start = time.perf_counter()
    if tracker is not None:
        tracker.start()
    try:
        yield
    finally:
        cost = {"seconds": time.perf_counter() - start, "energy_kwh": float("nan"), "emissions_kg": float("nan")}
        if tracker is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    emissions = tracker.stop()
                    cost["energy_kwh"] = float(tracker.final_emissions_data.energy_consumed)
                    cost["emissions_kg"] = float(emissions)
                except Exception:
                    pass
        record(method, step, classifications, cost, **keys)


def carbon_table(method=None):
    """Records of this session (of one method), summed per step, with the cost per 1,000 classifications."""
    records = pd.DataFrame(RECORDS)
    if records.empty:
        return records
    if method is not None:
        records = records[records["method"] == method]
    table = records.groupby(["method", "step"], sort=False)[
        ["classifications", "seconds", "energy_kwh", "emissions_kg"]].sum(min_count=1).reset_index()
    per = table["classifications"].where(table["classifications"] > 0) / 1000
    table["Wh per 1,000 classifications"] = 1000 * table["energy_kwh"] / per
    table["g CO2e per 1,000 classifications"] = 1000 * table["emissions_kg"] / per
    return table


def save_carbon(method, dimension, output_dir):
    """Writes the records of ``method`` to ``carbon_<method>_<dimension>.csv`` and returns its summary."""
    records = pd.DataFrame([{k: v for k, v in r.items() if k != "id"} for r in RECORDS if r["method"] == method])
    if records.empty:
        print(f"no carbon record for {method}")
        return records
    records.to_csv(os.path.join(output_dir, f"carbon_{method}_{dimension}.csv"), index=False)
    return carbon_table(method)


def compare_carbon(output_dir, dimension):
    """The methods already run, side by side: energy and CO2 per classification (setup steps, which
    are done once whatever the number of classifications, are reported apart)."""
    rows = []
    for name in sorted(os.listdir(output_dir)):
        if name.startswith("carbon_") and name.endswith(f"_{dimension}.csv"):
            records = pd.read_csv(os.path.join(output_dir, name))
            for method, part in records.groupby("method"):
                setup = part[part["classifications"] == 0]
                work = part[part["classifications"] > 0]
                n = work["classifications"].sum()
                rows.append({"method": method, "classifications": n,
                             "setup kWh": setup["energy_kwh"].sum(min_count=1),
                             "classification kWh": work["energy_kwh"].sum(min_count=1),
                             "classification kg CO2e": work["emissions_kg"].sum(min_count=1),
                             "Wh per classification": 1000 * work["energy_kwh"].sum(min_count=1) / n if n else float("nan"),
                             "mg CO2e per classification": 1e6 * work["emissions_kg"].sum(min_count=1) / n if n else float("nan"),
                             "seconds per classification": work["seconds"].sum() / n if n else float("nan")})
    return pd.DataFrame(rows)
