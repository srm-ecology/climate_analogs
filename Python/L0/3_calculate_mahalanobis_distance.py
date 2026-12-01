r"""
run_analogs.py -- climate analogs (sigma dissimilarity, Mahony et al. 2017) for one or
more focal locations, using the outputs of make_averages.py.

For each focal location and each future scenario it:
  1. takes the focal cell's FUTURE normals, b          period_means/<scenario>_future.nc
  2. compares b with the PRESENT normals of every cell, A
                                                       period_means/SSP245_present.nc
  3. scales the distance by the focal cell's interannual variability (ICV), C, with the
     PCA truncation from Mahony et al.                 reference_members/ or annual_ensmean/
  4. writes: a CSV of every candidate cell's dissimilarity, a global map, and one row in
     analog_summary.csv

Low sigma = a cell whose PRESENT climate resembles the focal cell's FUTURE climate.

Usage:
    python run_analogs.py <analog_dir> <out_dir> \
        --location "East Lansing" 42.73 -84.48 \
        --location "Addison IL" 41.93 -88.00 \
        --variables TSMX_high_frequency TSMX_high_max_intensity PRECT_PRCPTOT CONCLD_mean \
        --scenarios ARISE_SAI_1p0 ARISE_SAI_1p5 SSP245


    python 3_calculate_mahalanobis_distance.py \
        /mnt/research/nasabio/data/climate/L1/analog_data \
        /mnt/research/nasabio/data/climate/L1/analog_results \
        --location "Kellogg Biological Station (MI, USA)" 42.40 -85.40 \
        --location "La Selva Field Station (Costa Rica)" 10.43 -84.00 \
        --location "Toolik Lake LTER (AK, USA)" 68.63 -149.61 \
        --location "Luquillo LTER (Puerto Rico, USA)" 18.30 -65.80 \
        --location "Barro Colorado Island (Panama)" 9.15 -79.85 \
        --location "Mindo (Ecuador)" -0.05 -78.78 \
        --variables TSMX_high_frequency TSMX_high_max_intensity PRECT_PRCPTOT CONCLD_mean \
        --scenarios ARISE_SAI_1p0 ARISE_SAI_1p5 SSP245

  <analog_dir> is the output folder of make_averages.py (contains period_means/ etc.).
  Longitudes can be given as -180..180 or 0..360.
  Locations can also come from a CSV with columns name,lat,lon (--locations-csv).
  Variables can come from variable_index.csv instead of --variables: mark the ones you
  want in its "keep" column (put a 1) and use --keep-from variable_index.csv.

Inputs this script expects (made by make_averages.py):
    period_means/SSP245_present.nc, period_means/<scenario>_future.nc   (lat, lon)
    reference_members/SSP245_present_members.nc   (member, year, lat, lon)  [--icv-mode members]
    annual_ensmean/SSP245_annual_ensmean.nc       (year, lat, lon)          [--icv-mode ensmean]
"""
import argparse
import difflib
import hashlib
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # draw straight to files; no display needed on the HPCC
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import detrend

from novelty import analog_surface, detrend_keep_mean, icv_varies
from mapping import plot_sigma_map

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
PRESENT_SCENARIO = "SSP245"     # source of the analog pool (A) and the ICV (C)
REF_YEARS = (2015, 2034)        # reference period; matches PERIODS["present"] in make_averages.py
SIGMA_BINS = [0, 1, 2, 3, 4, np.inf]
SIGMA_LABELS = ["0-1", "1-2", "2-3", "3-4", "4+"]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def check_vars(ds, var_ids, path):
    """Stop with a helpful message (including near-matches) if a variable name is wrong."""
    missing = [v for v in var_ids if v not in ds.data_vars]
    if missing:
        hints = {v: difflib.get_close_matches(v, list(ds.data_vars), n=2) for v in missing}
        raise ValueError(f"Variable(s) not found in {Path(path).name}. Closest matches: {hints}")


def apply_transforms(arr, var_ids, transforms):
    """Apply e.g. log1p to the chosen variables. The LAST axis of arr is the variable axis."""
    for k, v in enumerate(var_ids):
        if v in transforms:
            arr[..., k] = transforms[v](arr[..., k])
    return arr


def to_lon180(lon):
    """0..360 -> -180..180"""
    return ((lon + 180) % 360) - 180


def nearest_cell(df, lat, lon):
    """Nearest grid cell to (lat, lon), from the (lat, lon) index of df. lon may be -180..180."""
    lat_vals = df.index.get_level_values("lat").unique().values
    lon_vals = df.index.get_level_values("lon").unique().values
    plat = lat_vals[np.abs(lat_vals - lat).argmin()]
    # wrap-safe longitude distance: 359.9 and 0.1 are 0.2 degrees apart, not 359.8
    dlon = np.abs((lon_vals - (lon % 360) + 180) % 360 - 180)
    plon = lon_vals[dlon.argmin()]
    return float(plat), float(plon)


# ---------------------------------------------------------------------------
# Reading the make_averages.py outputs
# ---------------------------------------------------------------------------
def load_period_means(analog_dir, scenario, period, var_ids, transforms):
    """(n_cells x K) DataFrame of period means. Index = (lat, lon), columns = var_ids."""
    import xarray as xr                       # imported here so the maths can be tested without it

    path = Path(analog_dir) / "period_means" / f"{scenario}_{period}.nc"
    with xr.open_dataset(path) as ds:
        check_vars(ds, var_ids, path)
        df = ds[var_ids].to_dataframe()       # one row per cell, one column per variable
    df = df[var_ids].astype(float)            # fixes the column order and drops any extra columns
    for v in var_ids:
        if v in transforms:
            df[v] = transforms[v](df[v])
    return df


def pool_members(arr):
    """
    arr: (M members, T years, K variables) at one cell.

    Detrend each member over time (this removes the forced warming trend that every member
    shares, leaving internal variability), then stack all members' years into one
    (M*T, K) matrix. Detrending also removes each member's own mean, so the all-member mean
    is added back to keep the original units.
    """
    ok_years = ~np.isnan(arr).any(axis=(0, 2))        # years complete for every member and variable
    arr = arr[:, ok_years, :]
    if arr.shape[1] < 3:
        raise ValueError("fewer than 3 complete reference years at the focal cell")
    grand_mean = arr.mean(axis=(0, 1))                # (K,)
    rows = [detrend(arr[m], axis=0, type="linear") + grand_mean for m in range(arr.shape[0])]
    return np.vstack(rows)


def load_icv(analog_dir, var_ids, plat, plon, mode, transforms):
    """
    The ICV matrix C (rows x K) at one cell for the reference years.
      mode "members": every ensemble member, each detrended separately, then stacked
      mode "ensmean": the ensemble-MEAN annual series, detrended (fewer rows, and the
                      year-to-year variability is smaller because members were averaged)
    """
    import xarray as xr

    start, end = REF_YEARS
    if mode == "members":
        path = Path(analog_dir) / "reference_members" / f"{PRESENT_SCENARIO}_present_members.nc"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Rerun make_averages.py with "
                                    f"--save-reference-members, or use --icv-mode ensmean.")
        with xr.open_dataset(path) as ds:
            check_vars(ds, var_ids, path)
            # selecting one cell first means only that cell's values are read from disk
            pt = ds[var_ids].sel(lat=plat, lon=plon, year=slice(start, end)).load()
        arr = np.stack([pt[v].transpose("member", "year").values for v in var_ids], axis=2)
        arr = apply_transforms(arr.astype(float), var_ids, transforms)      # (member, year, K)
        return pool_members(arr)

    path = Path(analog_dir) / "annual_ensmean" / f"{PRESENT_SCENARIO}_annual_ensmean.nc"
    with xr.open_dataset(path) as ds:
        check_vars(ds, var_ids, path)
        pt = ds[var_ids].sel(lat=plat, lon=plon, year=slice(start, end)).load()
    arr = np.stack([pt[v].values for v in var_ids], axis=1)                  # (year, K)
    arr = apply_transforms(arr.astype(float), var_ids, transforms)
    arr = arr[~np.isnan(arr).any(axis=1)]                                    # drop incomplete years
    if len(arr) < 3:
        raise ValueError("fewer than 3 complete reference years at the focal cell")
    return detrend_keep_mean(arr)


# ---------------------------------------------------------------------------
# Checks and summaries
# ---------------------------------------------------------------------------
def check_icv(C, var_ids):
    """A variable that never varies at the focal cell (e.g. convective cloud = 0 every year)
    has zero ICV, so it cannot be used to scale distances."""
    _, varies = icv_varies(C)          # same constant-variable test the grid maps use
    bad = [v for v, ok in zip(var_ids, varies) if not ok]
    if bad:
        raise ValueError(f"zero or undefined interannual variability at this cell for {bad}; "
                         f"drop these variables for this location")


def bin_percent(sigma):
    """% of candidate cells in each sigma class (your 0-1, 1-2, ... >4 table)."""
    s = np.where(np.isposinf(sigma), 1e6, sigma)             # inf = off the scale, so it is ">4"
    binned = pd.cut(s, bins=SIGMA_BINS, labels=SIGMA_LABELS, right=False)
    counts = pd.Series(binned).value_counts(sort=False)      # sort=False keeps the bin order
    return (100 * counts / len(s)).round(2)


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def run_key_for(var_ids, args):
    """
    The exact text that the automatic run_id is a fingerprint of: every setting that
    changes the NUMBERS. It is stored in runs.csv next to the id, so the id is never a
    black box - you can always see what produced it.

    Variables are sorted because Mahalanobis distance does not care what order the
    columns are in, so the same set typed in a different order is the same analysis and
    should land in the same folder.

    Scenarios and locations are deliberately absent: adding another location to an
    existing run just adds files to that folder, it does not change the cells already
    computed there.
    """
    return "|".join([";".join(sorted(var_ids)),
                     "log1p=" + ";".join(sorted(args.log1p)),
                     f"icv={args.icv_mode}",
                     f"trunc={args.trunc_sd}"])


def run_id_for(var_ids, args):
    """
    Short folder name for ONE analysis setup, so runs that would produce different
    numbers sit side by side instead of silently overwriting each other.

    Pass --run-id a readable name whenever you can ("temp_only", "temp_precip"). Without
    one, the name is v<K>_<fingerprint>: K variables, then 6 characters derived from
    run_key_for() above. Same settings always give the same name; any change to those
    settings gives a different one.
    """
    if args.run_id:
        return safe_name(args.run_id)
    digest = hashlib.md5(run_key_for(var_ids, args).encode()).hexdigest()[:6]
    return f"v{len(var_ids)}_{digest}"


def register_run(out_root, run_id, args, var_ids, locations):
    """
    Append one row to <out_dir>/runs.csv - the index of every run you have done, so you
    can answer "which variables made that figure?" without opening any of the outputs.

    Written BEFORE the analysis starts, so a run that dies part way through still leaves
    a record of what was attempted. Re-running the same run_id replaces its row instead
    of piling up duplicates.
    """
    row = {"run_id": run_id,
           "run_key": run_key_for(var_ids, args),
           "run_time": pd.Timestamp.now().isoformat(timespec="seconds"),
           "n_variables": len(var_ids),
           "variables": ";".join(var_ids),
           "scenarios": ";".join(args.scenarios),
           "present_scenario": PRESENT_SCENARIO,
           "ref_years": f"{REF_YEARS[0]}-{REF_YEARS[1]}",
           "icv_mode": args.icv_mode,
           "trunc_sd": args.trunc_sd,
           "log1p": ";".join(args.log1p),
           "n_locations": len(locations),
           "locations": ";".join(n for n, _, _ in locations)}
    path = Path(out_root) / "runs.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(old) and "run_id" in old.columns:
        old = old[old["run_id"].astype(str) != run_id]      # same id = redo, not a new row
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)
    return path


def get_locations(args):
    locs = [(n, float(la), float(lo)) for n, la, lo in (args.location or [])]
    if args.locations_csv:
        df = pd.read_csv(args.locations_csv)
        locs += [(str(r["name"]), float(r["lat"]), float(r["lon"])) for _, r in df.iterrows()]
    if not locs:
        raise SystemExit("Give at least one --location NAME LAT LON or --locations-csv")
    return locs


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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Climate analogs for focal locations")
    ap.add_argument("analog_dir", help="output folder of make_averages.py")
    ap.add_argument("out_dir", help="where to write maps, CSVs and the summary")
    ap.add_argument("--location", nargs=3, action="append", metavar=("NAME", "LAT", "LON"))
    ap.add_argument("--locations-csv", help="CSV with columns name,lat,lon")
    ap.add_argument("--variables", nargs="+", help="variable names, e.g. TSMX_high_frequency")
    ap.add_argument("--keep-from", help="variable_index.csv; uses rows with 1 in its keep column")
    ap.add_argument("--scenarios", nargs="+", default=["ARISE_SAI_1p0", "ARISE_SAI_1p5", "SSP245"],
                    help="future scenarios to compare with the SSP245 present")
    ap.add_argument("--run-id", help="name for this variable combination; becomes a "
                                     "subfolder of out_dir (default: derived from the "
                                     "variable list, e.g. v4_a3f1c2)")
    ap.add_argument("--icv-mode", choices=["members", "ensmean"], default="members")
    ap.add_argument("--log1p", nargs="+", default=[], help="variables to log(1+x) transform")
    ap.add_argument("--trunc-sd", type=float, default=0.1,
                    help="drop PCs of the ICV with SD below this (0.1 = variance 0.01, as in Mahony)")
    ap.add_argument("--vmax", type=float, default=4.0, help="top of the map's colour scale (sigma)")
    ap.add_argument("--cmap", default="viridis_r")
    ap.add_argument("--extent", nargs=4, type=float, metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"),
                    help="map extent (default: -180 180 -58 84, the world without Antarctica; "
                         "use -180 180 -90 90 for everything)")
    ap.add_argument("--continuous", action="store_true",
                    help="continuous colour scale instead of 1-sigma classes")
    ap.add_argument("--over-color", default="lightgray",
                    help="colour for cells above --vmax sigma (default lightgray)")
    args = ap.parse_args()

    var_ids = get_variables(args)
    locations = get_locations(args)
    transforms = {v: np.log1p for v in args.log1p}
    unknown = [v for v in transforms if v not in var_ids]
    if unknown:
        raise SystemExit(f"--log1p names not in the variable list: {unknown}")
    # one subfolder per variable combination, plus a row in out_dir/runs.csv. Without
    # this, a second run with different variables overwrites the first one's outputs.
    run_id = run_id_for(var_ids, args)
    out_root = Path(args.out_dir)
    out_dir = out_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    register_run(out_root, run_id, args, var_ids, locations)
    K = len(var_ids)
    print(f"run_id: {run_id}  ->  {out_dir}")
    print(f"{K} variables: {var_ids}")

    # --- Analog pool A: present normals for every cell ---------------------------
    A_full = load_period_means(args.analog_dir, PRESENT_SCENARIO, "present", var_ids, transforms)
    has_data = A_full.notna().sum()
    print(f"\nPresent normals: {len(A_full)} cells. Cells with data, per variable:")
    print(has_data.to_string())
    A = A_full.dropna()                    # a candidate analog needs a value for EVERY variable
    if A.empty:
        raise SystemExit("No cell has data for all selected variables. Land-only variables "
                         "(TSMX, TSMN) and ocean-only variables (SST) never overlap; see the "
                         "counts above and choose variables from one group.")
    print(f"{len(A)} candidate cells have data for all {K} variables "
          f"({100 * len(A) / len(A_full):.1f}% of the grid)")

    # --- Future normals, one table per scenario ---------------------------------
    futures = {s: load_period_means(args.analog_dir, s, "future", var_ids, transforms)
               for s in args.scenarios}

    summary = []
    for name, lat, lon in locations:
        plat, plon = nearest_cell(A_full, lat, lon)
        print(f"\n=== {name}: requested ({lat}, {lon}) -> grid cell ({plat}, {to_lon180(plon):.2f}) ===")
        base = {"location": name, "requested_lat": lat, "requested_lon": lon,
                "cell_lat": plat, "cell_lon": round(float(to_lon180(plon)), 4),
                "icv_mode": args.icv_mode, "n_variables": K, "variables": ";".join(var_ids)}

        try:
            C = load_icv(args.analog_dir, var_ids, plat, plon, args.icv_mode, transforms)
            check_icv(C, var_ids)
        except ValueError as err:
            print(f"  SKIPPED: {err}")
            summary += [dict(base, future_scenario=s, status=f"skipped: {err}") for s in args.scenarios]
            continue
        print(f"  ICV matrix: {C.shape[0]} rows x {K} variables")
        if C.shape[0] < K + 1:
            print(f"  NOTE: fewer rows than variables + 1, so some directions have no variance "
                  f"and the PCA truncation will remove them (expected; see n_pcs)")

        for scenario in args.scenarios:
            tag = f"{safe_name(name)}_{scenario}"
            try:
                b = futures[scenario].loc[(plat, plon), var_ids].values.astype(float)
                if np.isnan(b).any():
                    nan_vars = [v for v, x in zip(var_ids, b) if np.isnan(x)]
                    raise ValueError(f"future normals are NaN at this cell for {nan_vars}")
                surf = analog_surface(A.values, b, C, trunc_sd=args.trunc_sd)
            except (ValueError, KeyError) as err:
                print(f"  {scenario}: SKIPPED: {err}")
                summary.append(dict(base, future_scenario=scenario, status=f"skipped: {err}"))
                continue

            sigma, mahal = surf["sigma"], surf["mahalanobis"]
            best = int(np.nanargmin(mahal))
            best_lat, best_lon = A.index[best]
            print(f"  {scenario}: {surf['n_pcs']} PCs kept; best analog at "
                  f"({best_lat:.2f}, {to_lon180(best_lon):.2f}), sigma = {sigma[best]:.2f}")

            # CSV with every candidate cell's dissimilarity
            lats = A.index.get_level_values("lat")
            lons = A.index.get_level_values("lon")
            pd.DataFrame({"lat": lats, "lon": lons, "lon180": to_lon180(lons),
                          "mahalanobis": mahal, "sigma": sigma}
                         ).to_csv(out_dir / f"{tag}_surface.csv", index=False)

            # Global map. Default: 1-sigma colour classes, with everything beyond --vmax in
            # light gray so the close analogs stand out.
            levels = None if args.continuous else list(np.arange(0, args.vmax + 0.01, 1.0))
            fig, ax = plt.subplots(figsize=(13, 6))
            plot_sigma_map(sigma, A.index,
                           title=(f"{name}: {scenario} future vs {PRESENT_SCENARIO} present\n"
                                  f"{K} variables, {surf['n_pcs']} PCs, ICV mode: {args.icv_mode}"),
                           focal=None, cmap=args.cmap, vmax=args.vmax, alpha=0.9,
                           label=f"Dissimilarity to {name}'s future (σ)",
                           extent=args.extent or (-180, 180, -58, 84), ax=ax,
                           levels=levels, over_color=args.over_color)
            # markers are drawn here (not by plot_sigma_map) so they can carry legend labels
            ax.plot(to_lon180(plon), plat, marker="*", ms=20, mfc="red", mec="white", mew=1.3,
                    ls="none", zorder=6, label=f"{name} (focal location)")
            ax.plot(to_lon180(best_lon), best_lat, marker="o", ms=14, mfc="none", mec="red",
                    mew=2.5, ls="none", zorder=6, label=f"Best analog (σ = {sigma[best]:.2f})")
            ax.legend(loc="lower left", framealpha=0.95)
            fig.savefig(out_dir / f"{tag}_sigma_map.png", dpi=200, bbox_inches="tight")
            plt.close(fig)

            row = dict(base, future_scenario=scenario, status="ok", icv_rows=C.shape[0],
                       n_pcs=surf["n_pcs"], candidate_cells=len(A),
                       best_analog_lat=float(best_lat),
                       best_analog_lon=round(float(to_lon180(best_lon)), 4),
                       best_mahalanobis=float(mahal[best]), best_sigma=float(sigma[best]))
            for label, pct in bin_percent(sigma).items():
                row[f"pct_cells_{label}_sigma"] = pct
            summary.append(row)

    pd.DataFrame(summary).to_csv(out_dir / "analog_summary.csv", index=False)
    print(f"\nWrote {out_dir / 'analog_summary.csv'} and a map + CSV for each location/scenario.")
    print(f"Run recorded in {out_root / 'runs.csv'} under run_id '{run_id}'.")


if __name__ == "__main__":
    main()