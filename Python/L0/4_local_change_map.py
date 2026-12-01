r"""
make_local_change_maps.py -- per-pixel sigma dissimilarity between each cell's OWN
present climate and its OWN future climate, for one or more scenarios.

This is a DIFFERENT question from the analog maps:

    analog map  (3_calculate_mahalanobis_distance.py)
        one focal cell's FUTURE  vs  every cell's PRESENT
        -> "where on Earth today looks like Toolik's future?"

    local change map (this script)
        every cell's FUTURE  vs  that SAME cell's PRESENT
        -> "how far does each place move away from itself?"

Both use the Mahony et al. 2017 yardstick: the step is measured in units of that cell's
own interannual variability, rotated onto the ICV's principal components and truncated
the same way, then converted to sigma. The difference is only what is compared.

Because every cell needs its own ICV, this reads the FULL grid of the reference-period
annual files, not a single cell. See --icv-mode for the memory trade-off.

Usage (point out_dir at the same run folder your analogs went into, so one variable
combination keeps all its outputs together):

    python 4_local_change_map.py \
        /mnt/research/nasabio/data/climate/L1/analog_data \
        /mnt/research/nasabio/data/climate/L1/analog_results/temp_precip_cloud \
        --variables TSMX_high_frequency TSMX_high_max_intensity PRECT_PRCPTOT CONCLD_mean \
        --scenarios SSP245 ARISE_SAI_1p5 ARISE_SAI_1p0
        --year-policy per-cell
        --continuous

Writes, in out_dir:
    local_change_<scenario>.csv    lat, lon, lon180, distance, sigma, n_pcs
    local_change_summary.csv       one row per scenario: % of cells per sigma class
    local_change_maps.png          the 1 x N figure
"""
import argparse
import difflib
import warnings
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import detrend

from novelty import local_sigma, local_sigma_ragged, icv_varies
from mapping import sigma_scale, plot_sigma_panel

PRESENT_SCENARIO = "SSP245"       # source of the present normals and the ICV
REF_YEARS = (2015, 2034)          # must match PERIODS["present"] in make_averages.py
SIGMA_BINS = [0, 1, 2, 3, 4, np.inf]
SIGMA_LABELS = ["0-1", "1-2", "2-3", "3-4", "4+"]

DEFAULT_SCENARIO_LABELS = {"SSP245": "SSP2-4.5",
                           "ARISE_SAI_1p5": "ARISE-SAI-1.5",
                           "ARISE_SAI_1p0": "ARISE-SAI-1.0"}


def check_vars(ds, var_ids, path):
    missing = [v for v in var_ids if v not in ds.data_vars]
    if missing:
        hints = {v: difflib.get_close_matches(v, list(ds.data_vars), n=2) for v in missing}
        raise ValueError(f"Variable(s) not found in {Path(path).name}. Closest matches: {hints}")


def to_lon180(lon):
    return ((lon + 180) % 360) - 180


def load_period_means(analog_dir, scenario, period, var_ids, transforms):
    """(n_cells x K) DataFrame of period means, indexed by (lat, lon)."""
    import xarray as xr

    path = Path(analog_dir) / "period_means" / f"{scenario}_{period}.nc"
    with xr.open_dataset(path) as ds:
        check_vars(ds, var_ids, path)
        df = ds[var_ids].to_dataframe()
    df = df[var_ids].astype(float)
    for v in var_ids:
        if v in transforms:
            df[v] = transforms[v](df[v])
    return df


def _cell_positions(ds, cell_index, path):
    """
    Integer (row, col) of every cell in cell_index within this file's lat/lon grid.

    Positional indexing, not label matching. A coordinate stored as float32 in one file
    and float64 in another never compares equal, and a label-based lookup would quietly
    hand back NaN for every cell -- which is exactly the kind of failure that produces an
    all-NaN map with no error. Values are rounded before matching, and any cell that
    fails to match raises instead of becoming a silent NaN.
    """
    lat_pos = {round(float(v), 5): i for i, v in enumerate(ds["lat"].values)}
    lon_pos = {round(float(v), 5): j for j, v in enumerate(ds["lon"].values)}
    rows = np.array([lat_pos.get(round(float(la), 5), -1) for la, _ in cell_index])
    cols = np.array([lon_pos.get(round(float(lo), 5), -1) for _, lo in cell_index])
    bad = int(((rows < 0) | (cols < 0)).sum())
    if bad:
        raise ValueError(f"{bad} of {len(cell_index)} cells have no matching lat/lon in "
                         f"{Path(path).name}: the period-mean grid and the ICV grid do "
                         f"not line up. Run diagnose_icv.py for details.")
    return rows, cols


def report_icv(raw, var_ids):
    """
    Per-variable coverage of the raw ICV block, BEFORE any year policy is applied.

    Deliberately NaN-tolerant: the job here is to spot a variable that is hopeless
    everywhere, not to judge individual cells. build_icv() does the cell accounting
    once the year policy is known. Returns the variables that cannot be used at all.

    raw : (M, T, n, K)
    """
    n_mem, n_yr, n, _ = raw.shape
    print(f"  ICV block: {n_mem} member(s) x {n_yr} years x {n} cells "
          f"x {len(var_ids)} variables")
    print(f"    {'variable':<34} {'% cells':>9} {'% values':>9} {'% cells':>9}")
    print(f"    {'':<34} {'w/ data':>9} {'finite':>9} {'varying':>9}")
    culprits = []
    for k, v in enumerate(var_ids):
        a = raw[:, :, :, k]
        fin = np.isfinite(a)
        any_data = fin.any(axis=(0, 1))                       # (n,) cells with some data
        with warnings.catch_warnings():                       # all-NaN cells are expected
            warnings.simplefilter("ignore", RuntimeWarning)
            flat = a.reshape(n_mem * n_yr, n)
            sd = np.nanstd(flat, axis=0, ddof=1)
            mu = np.nanmean(flat, axis=0)
        varying = np.isfinite(sd) & (sd > 1e-6 * np.maximum(np.abs(mu), 1.0))
        print(f"    {v:<34} {100 * any_data.mean():>8.1f}% {100 * fin.mean():>8.1f}% "
              f"{100 * varying.mean():>8.1f}%")
        if not any_data.any() or not varying.any():
            culprits.append(v)
    return culprits


def load_icv_raw(analog_dir, var_ids, cell_index, mode, transforms):
    """
    Read the reference-period annual values for EVERY cell, with no year filtering and
    no detrending yet: (M members, T years, n cells, K variables), plus the year labels.

    Filtering is deliberately NOT done here. Which years to keep is a data-quality
    decision (see build_icv), and mixing it into the reading made the old version throw
    away the whole grid because of one bad year.

    mode "members": every ensemble member, as stored.
    mode "ensmean": the ensemble-MEAN annual series, returned with a length-1 member
                    axis so everything downstream is shape-identical. Averaging members
                    damps year-to-year variability, so the ICV comes out too small and
                    every sigma too large -- a quick look, not a final figure.

    Cells are located by integer position (see _cell_positions), not by float label.
    Memory: one variable's full grid is held briefly, then collapsed to the cells needed.
    """
    import xarray as xr

    start, end = REF_YEARS
    if mode == "members":
        path = Path(analog_dir) / "reference_members" / f"{PRESENT_SCENARIO}_present_members.nc"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Rerun make_averages.py with "
                                    f"--save-reference-members, or use --icv-mode ensmean.")
        dims = ("member", "year", "lat", "lon")
    else:
        path = Path(analog_dir) / "annual_ensmean" / f"{PRESENT_SCENARIO}_annual_ensmean.nc"
        dims = ("year", "lat", "lon")

    with xr.open_dataset(path) as ds:
        check_vars(ds, var_ids, path)
        sub = ds[var_ids].sel(year=slice(start, end))
        if sub.sizes.get("year", 0) == 0:
            raise ValueError(f"No years between {start} and {end} in {path.name}; "
                             f"REF_YEARS does not match this file.")
        rows, cols = _cell_positions(ds, cell_index, path)
        years = sub["year"].values
        n_mem = sub.sizes.get("member", 1)
        print(f"  reading ICV: {n_mem} member(s) x {len(years)} years x "
              f"{len(cell_index)} cells x {len(var_ids)} variables")
        layers = []
        for v in var_ids:
            a = sub[v].transpose(*dims).values
            a = a[:, :, rows, cols] if a.ndim == 4 else a[None, :, rows, cols]
            layers.append(a.astype("float32"))
        raw = np.stack(layers, axis=3)                          # (M, T, n, K)
    return _apply_transforms(raw, var_ids, transforms), years


def year_usability(raw):
    """
    (T, n) boolean: is this year usable at this cell?

    A year counts only when EVERY member and EVERY variable is finite there -- the same
    test pool_members() applies, and the reason is the same. The ICV is a multivariate
    covariance, so all K variables have to come from the same years, and the members are
    detrended separately and then pooled, so they have to share the same years too.
    """
    return np.isfinite(raw).all(axis=(0, 3))


def _detrend_pool(block):
    """(M, T, K) at one cell -> (M*T, K), each member detrended, the grand mean added
    back so the values keep their units. Mirrors pool_members()."""
    grand = block.mean(axis=(0, 1))
    return np.vstack([detrend(block[m], axis=0, type="linear") + grand
                      for m in range(block.shape[0])])


def build_icv(raw, years, policy, min_years, drop_years=()):
    """
    Turn the raw block into each cell's ICV matrix, under an explicit year policy.

    The choice is a genuine trade-off, so it is a flag rather than a default buried in
    the code:

      "common"    every cell uses the SAME years, so one cell's ICV rests on the same
                  sample as its neighbour's and sigma is comparable across the map.
                  Years unusable everywhere are dropped for all cells; a cell that still
                  has a gap is dropped. Fewest cells, most comparable map.

      "per-cell"  what pool_members() does for a focal site: each cell keeps whatever
                  years it has, needing at least min_years. Most cells -- but a cell
                  resting on 4 years has a far noisier ICV than one resting on 19, and
                  ICV is the DENOMINATOR of sigma, so the map mixes well- and
                  poorly-estimated values. n_years is written to the CSV so you can see
                  which is which.

    Returns (C_all, n_years_per_cell, kept_year_labels).
    """
    n_mem, n_yr, n, K = raw.shape
    ok = year_usability(raw)                                   # (T, n)

    dead = set(int(years[t]) for t in np.flatnonzero(~ok.any(axis=1)))
    asked = set(int(y) for y in drop_years)
    drop = dead | asked
    keep_idx = np.array([t for t in range(n_yr) if int(years[t]) not in drop])
    if dead:
        print(f"  years unusable at every cell, dropped automatically: {sorted(dead)}")
    if asked - dead:
        print(f"  years dropped by --drop-years: {sorted(asked - dead)}")
    if len(keep_idx) < min_years:
        raise SystemExit(f"only {len(keep_idx)} years left after dropping {sorted(drop)}, "
                         f"but --min-years is {min_years}")
    kept_labels = [int(years[t]) for t in keep_idx]
    ok = ok[keep_idx]
    raw = raw[:, keep_idx]

    n_common = int(ok.all(axis=0).sum())
    n_percell = int((ok.sum(axis=0) >= min_years).sum())
    print(f"  {len(keep_idx)} candidate years: {kept_labels[0]}-{kept_labels[-1]}")
    print(f"    cells complete on all {len(keep_idx)} years   (policy 'common')   : {n_common}")
    print(f"    cells with >= {min_years} usable years        (policy 'per-cell') : {n_percell}")

    n_years = np.zeros(n, dtype=int)
    if policy == "common":
        cell_ok = ok.all(axis=0)
        C_all = np.full((n, n_mem * len(keep_idx), K), np.nan, dtype="float32")
        if cell_ok.any():
            good = raw[:, :, cell_ok, :]                       # (M, T', n_ok, K)
            grand = good.mean(axis=(0, 1))                     # (n_ok, K)
            det = detrend(good, axis=1, type="linear") + grand
            C_all[cell_ok] = det.transpose(2, 0, 1, 3).reshape(
                int(cell_ok.sum()), n_mem * len(keep_idx), K)
        n_years[cell_ok] = len(keep_idx)
        return C_all, n_years, kept_labels

    # per-cell: each cell gets its own years, so this has to loop
    C_all = np.full((n, n_mem * len(keep_idx), K), np.nan, dtype="float32")
    for i in range(n):
        yr = np.flatnonzero(ok[:, i])
        if len(yr) < min_years:
            continue
        pooled = _detrend_pool(raw[:, yr, i, :])               # (M*len(yr), K)
        C_all[i, :pooled.shape[0]] = pooled
        n_years[i] = len(yr)
    return C_all, n_years, kept_labels


def _apply_transforms(arr, var_ids, transforms):
    """Apply e.g. log1p; the LAST axis of arr is the variable axis."""
    arr = arr.astype("float32")
    for k, v in enumerate(var_ids):
        if v in transforms:
            arr[..., k] = transforms[v](arr[..., k])
    return arr


def bin_percent(sigma):
    """% of cells in each sigma class, ignoring cells that could not be computed."""
    s = sigma[np.isfinite(sigma) | np.isposinf(sigma)]
    s = np.where(np.isposinf(s), 1e6, s)
    binned = pd.cut(s, bins=SIGMA_BINS, labels=SIGMA_LABELS, right=False)
    counts = pd.Series(binned).value_counts(sort=False)
    return (100 * counts / len(s)).round(2)


def get_variables(args):
    if args.variables:
        return list(args.variables)
    if args.keep_from:
        idx = pd.read_csv(args.keep_from)
        flag = idx["keep"].astype(str).str.strip().str.lower()
        ids = idx.loc[flag.isin(["1", "1.0", "x", "y", "yes", "true"]), "var_id"].tolist()
        if not ids:
            raise SystemExit(f"No rows marked in the 'keep' column of {args.keep_from}")
        return ids
    raise SystemExit("Give --variables VAR ... or --keep-from variable_index.csv")


def main():
    ap = argparse.ArgumentParser(description="Per-pixel local climate change in sigma units")
    ap.add_argument("analog_dir", help="output folder of make_averages.py")
    ap.add_argument("out_dir", help="where to write the CSVs and figure")
    ap.add_argument("--variables", nargs="+")
    ap.add_argument("--keep-from", help="variable_index.csv; uses rows with 1 in its keep column")
    ap.add_argument("--scenarios", nargs="+",
                    default=["SSP245", "ARISE_SAI_1p5", "ARISE_SAI_1p0"])
    ap.add_argument("--labels", nargs="+", help="column labels, one per scenario")
    ap.add_argument("--icv-mode", choices=["members", "ensmean"], default="members")
    ap.add_argument("--year-policy", choices=["common", "per-cell"], default="common",
                    help="'common' (default): every cell uses the same years, so sigma "
                         "is comparable across the map. 'per-cell': each cell keeps its "
                         "own usable years (what pool_members does for the analog maps), "
                         "which saves cells but mixes well- and poorly-estimated ICV.")
    ap.add_argument("--min-years", type=int, default=10,
                    help="years a cell needs to be used (default 10). 3 is the bare "
                         "floor that avoids a crash, not a number that makes ICV good.")
    ap.add_argument("--drop-years", nargs="+", type=int, default=[],
                    help="years to exclude by hand, e.g. 2015. Years that are unusable "
                         "at every cell are dropped automatically anyway.")
    ap.add_argument("--log1p", nargs="+", default=[])
    ap.add_argument("--trunc-sd", type=float, default=0.1)
    ap.add_argument("--levels", nargs="+", type=float, default=[0, 1, 2, 3, 4],
                    help="sigma class boundaries (default 0 1 2 3 4). Local change under "
                         "SSP2-4.5 often exceeds 4 sigma, so try 0 2 4 6 8 as well")
    ap.add_argument("--cmap", default="viridis_r")
    ap.add_argument("--continuous", action="store_true",
                    help="smooth colour scale instead of flat 1-sigma classes; --levels "
                         "still sets the ends of the scale and the colorbar ticks")
    ap.add_argument("--over-color", default="lightgray")
    ap.add_argument("--extent", nargs=4, type=float, default=[-180, 180, -58, 84],
                    metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"))
    ap.add_argument("--fig-width", type=float, default=12.0)
    ap.add_argument("--outline", default="auto")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--no-stamp", action="store_true")
    ap.add_argument("--figure-name", default="local_change_maps.png")
    args = ap.parse_args()

    var_ids = get_variables(args)
    transforms = {v: np.log1p for v in args.log1p}
    unknown = [v for v in transforms if v not in var_ids]
    if unknown:
        raise SystemExit(f"--log1p names not in the variable list: {unknown}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outline = None if args.outline.lower() == "none" else args.outline
    K = len(var_ids)
    print(f"{K} variables: {var_ids}")

    # present normals; a cell needs every variable to be usable
    A_full = load_period_means(args.analog_dir, PRESENT_SCENARIO, "present", var_ids, transforms)
    A = A_full.dropna()
    if A.empty:
        raise SystemExit("No cell has data for all selected variables. Land-only variables "
                         "(TSMX, TSMN) and ocean-only variables (SST) never overlap.")
    print(f"{len(A)} cells have data for all {K} variables "
          f"({100 * len(A) / len(A_full):.1f}% of the grid)")

    # the ICV is read ONCE and reused for every scenario: it is always the present
    # period of SSP245, so it does not depend on which future we compare against
    raw, years = load_icv_raw(args.analog_dir, var_ids, A.index, args.icv_mode, transforms)
    culprits = report_icv(raw, var_ids)
    if culprits:
        raise SystemExit(
            f"These variables have no usable data anywhere in the reference period: "
            f"{culprits}.\nDrop them from --variables, or regenerate the ICV file for "
            f"them (make_averages.py --save-reference-members).")
    C_all, n_years, kept_years = build_icv(raw, years, args.year_policy,
                                           args.min_years, args.drop_years)
    del raw
    if not (n_years > 0).any():
        raise SystemExit(
            f"No cell survives the '{args.year_policy}' year policy with --min-years "
            f"{args.min_years}. The counts printed above show what each policy would "
            f"give; try --year-policy per-cell, a lower --min-years, or --drop-years "
            f"to exclude a bad year.")

    lats = A.index.get_level_values("lat").values
    lons = A.index.get_level_values("lon").values
    labels = args.labels or [DEFAULT_SCENARIO_LABELS.get(s, s) for s in args.scenarios]
    if len(labels) != len(args.scenarios):
        raise SystemExit("--labels must give one label per scenario")

    results, summary = {}, []
    for scenario in args.scenarios:
        B = load_period_means(args.analog_dir, scenario, "future", var_ids, transforms)
        B = B.reindex(A.index)[var_ids]                 # same cells, same order as A
        # "common" leaves every cell the same shape, so the batched version applies;
        # "per-cell" leaves ragged blocks padded with NaN and has to be looped
        if args.year_policy == "common":
            res = local_sigma(A.values, B.values, C_all, trunc_sd=args.trunc_sd)
            res["n_rows"] = np.where(n_years > 0, C_all.shape[1], 0)
        else:
            res = local_sigma_ragged(A.values, B.values, C_all,
                                     trunc_sd=args.trunc_sd, min_rows=args.min_years)
        sigma = res["sigma"]
        results[scenario] = sigma

        pd.DataFrame({"lat": lats, "lon": lons, "lon180": to_lon180(lons),
                      "distance": res["distance"], "sigma": sigma,
                      "n_pcs": res["n_pcs"], "n_years": n_years,
                      "n_icv_rows": res["n_rows"]}
                     ).to_csv(out_dir / f"local_change_{scenario}.csv", index=False)

        ok = np.isfinite(sigma)
        row = {"scenario": scenario, "n_variables": K, "variables": ";".join(var_ids),
               "icv_mode": args.icv_mode, "year_policy": args.year_policy,
               "min_years": args.min_years,
               "years_kept": f"{kept_years[0]}-{kept_years[-1]}",
               "years_dropped": ";".join(
                   str(y) for y in range(REF_YEARS[0], REF_YEARS[1] + 1)
                   if y not in set(kept_years)),
               "median_n_years": float(np.median(n_years[n_years > 0])) if (n_years > 0).any() else 0.0,
               "trunc_sd": args.trunc_sd,
               "cells": len(sigma), "cells_computed": int(ok.sum()),
               "median_sigma": float(np.nanmedian(sigma)),
               "mean_n_pcs": float(np.mean(res["n_pcs"][ok])) if ok.any() else np.nan}
        for label, pct in bin_percent(sigma).items():
            row[f"pct_cells_{label}_sigma"] = pct
        summary.append(row)
        print(f"  {scenario}: median sigma {row['median_sigma']:.2f}, "
              f"{row['cells_computed']} of {row['cells']} cells computed "
              f"(median {row['median_n_years']:.0f} years of ICV)")

    pd.DataFrame(summary).to_csv(out_dir / "local_change_summary.csv", index=False)

    # ---- figure: one row, one panel per scenario, one shared colorbar ----------------
    n_cols = len(args.scenarios)
    aspect = (args.extent[3] - args.extent[2]) / (args.extent[1] - args.extent[0])
    maps_w = args.fig_width - 0.25
    figsize = (args.fig_width, 0.40 + maps_w * aspect / n_cols + 0.95)
    cmap, norm = sigma_scale(args.levels, cmap=args.cmap,
                             over_color=args.over_color,
                             continuous=args.continuous)
    fig, axes = plt.subplots(1, n_cols, figsize=figsize, squeeze=False,
                             constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.015, wspace=0.0, hspace=0.02)

    mesh = None
    for ax, scenario, label in zip(axes[0], args.scenarios, labels):
        mesh = plot_sigma_panel(results[scenario], A.index, ax, cmap=cmap, norm=norm,
                                extent=tuple(args.extent), outline=outline)
        ax.set_title(label, fontsize=12, fontweight="bold", pad=5)

    cbar = fig.colorbar(mesh, ax=axes.ravel().tolist(), extend="max", ticks=args.levels,
                        orientation="horizontal", location="bottom",
                        shrink=0.45, aspect=38, pad=0.015)
    cbar.set_label("Dissimilarity of each cell's future climate from its own "
                   "present climate (σ)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    if not args.no_stamp:
        stamp = (f"local change vs {PRESENT_SCENARIO} {kept_years[0]}-{kept_years[-1]}"
                 f"   |   {K} variables: {', '.join(var_ids)}   |   ICV: "
                 f"{args.icv_mode}, {args.year_policy}, >={args.min_years} years")
        fig.text(0.006, 0.004, "\n".join(textwrap.wrap(stamp, 85)),
                 fontsize=5.5, color="0.35", ha="left", va="bottom")

    fig.savefig(out_dir / args.figure_name, dpi=args.dpi, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"\nWrote {out_dir / args.figure_name}, local_change_summary.csv "
          f"and one CSV per scenario.")


if __name__ == "__main__":
    main()