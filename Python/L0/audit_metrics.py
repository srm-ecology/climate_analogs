"""
Pure-numpy metrics behind audit_climate_data.py. No xarray, so they can be tested
directly. Kept separate from the file reading for exactly that reason.
"""
import warnings

import numpy as np


def audit_series(arr, min_years=3, rtol=1e-6):
    """
    One variable's annual series. arr is (M, T, n_cells) for the ensemble-member file,
    or (T, n_cells) for an ensemble mean.

    Percentages are of the variable's OWN domain -- the cells where it has any data at
    all -- so a land-only variable is not scored down for missing the ocean. Domain size
    itself is reported separately as pct_grid.

    "usable years" follows pool_members(): a year counts at a cell only when EVERY
    member is finite there. That is the number that decides whether a cell survives,
    which is why pct_min_years matters more than pct_complete.
    """
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 2:
        arr = arr[None]
    n_mem, n_yr, n = arr.shape
    fin = np.isfinite(arr)
    domain = fin.any(axis=(0, 1))
    nd = int(domain.sum())
    out = {"grid_cells": n, "domain_cells": nd,
           "pct_grid": 100 * nd / n if n else 0.0,
           "n_members": n_mem, "n_years": n_yr}
    if nd == 0:
        out.update(pct_complete=0.0, pct_min_years=0.0, pct_no_variability=0.0,
                   median_usable_years=0.0, dead_years=[], dead_members=[],
                   year_nan_pct=np.full(n_yr, 100.0),
                   member_nan_pct=np.full(n_mem, 100.0))
        return out

    f = fin[:, :, domain]                         # (M, T, nd)
    sub = arr[:, :, domain]
    year_ok = f.all(axis=0)                       # (T, nd) year usable at this cell
    usable = year_ok.sum(axis=0)                  # (nd,)
    enough = usable >= min_years

    with warnings.catch_warnings():               # all-NaN columns are expected here
        warnings.simplefilter("ignore", RuntimeWarning)
        flat = sub.reshape(n_mem * n_yr, nd)
        sd = np.nanstd(flat, axis=0, ddof=1)
        mu = np.nanmean(flat, axis=0)
    varies = np.isfinite(sd) & (sd > rtol * np.maximum(np.abs(mu), 1.0))

    out.update(pct_complete=100 * f.all(axis=(0, 1)).mean(),
               pct_min_years=100 * enough.mean(),
               pct_no_variability=100 * (enough & ~varies).mean(),
               median_usable_years=float(np.median(usable)),
               dead_years=np.flatnonzero(~year_ok.any(axis=1)).tolist(),
               dead_members=np.flatnonzero(~f.any(axis=(1, 2))).tolist(),
               year_nan_pct=100 * (1 - f.mean(axis=(0, 2))),
               member_nan_pct=100 * (1 - f.mean(axis=(1, 2))))
    return out


def audit_field(arr):
    """One period-mean field, (n_cells,). Coverage plus the value range."""
    arr = np.asarray(arr, dtype=float).ravel()
    fin = np.isfinite(arr)
    nd = int(fin.sum())
    if nd == 0:
        return {"cells": 0, "min": np.nan, "median": np.nan, "max": np.nan}
    v = arr[fin]
    return {"cells": nd, "min": float(v.min()),
            "median": float(np.median(v)), "max": float(v.max())}


def classify(row, min_years=3, coverage_tol=1.0, novar_tol=1.0):
    """
    Turn the numbers into a status and a short note, so a 54-row table can be scanned
    by eye. FAIL = cannot be used for ICV at all; WARN = usable but something is off.
    """
    row = dict(row)
    row.setdefault("dead_year_labels", row.get("dead_years", []))
    row.setdefault("dead_member_labels", row.get("dead_members", []))
    notes = []
    if row["domain_cells"] == 0:
        return "FAIL", "no data anywhere in the ICV file"
    if row["pct_min_years"] == 0:
        notes.append(f"no cell has >={min_years} usable years")
    if row["dead_members"]:
        # a missing member makes every year unusable, so naming the member is the whole
        # story; listing all the years as well would just be noise
        notes.append(f"member(s) {row['dead_member_labels']} entirely missing")
    elif row["dead_years"]:
        notes.append(f"year(s) {row['dead_year_labels']} missing everywhere")
    if row["pct_complete"] < 99 and not row["dead_years"] and not row["dead_members"]:
        notes.append(f"scattered gaps ({row['pct_complete']:.0f}% of cells complete)")
    if row["pct_no_variability"] > novar_tol:
        notes.append(f"{row['pct_no_variability']:.0f}% of usable cells never vary")
    miss = row.get("pct_future_coverage_gap")
    if miss is not None and miss > coverage_tol:
        notes.append(f"{miss:.0f}% of present cells lack a future value")
    unusable = row["pct_min_years"] == 0 or row["pct_no_variability"] >= 99.99
    status = "FAIL" if unusable else ("WARN" if notes else "OK")
    return status, "; ".join(notes)