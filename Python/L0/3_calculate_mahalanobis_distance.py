r"""
3_calculate_mahalanobis_distance.py -- climate analogs (sigma dissimilarity, Mahony et
al. 2017) for one or more focal locations, using the outputs of 1_code_to_avg_files.py.

For each focal location and each future scenario it:
  1. takes the focal cell's FUTURE normals, b          period_means/<scenario>_future.nc
  2. compares b with the PRESENT normals of every LAND cell, A
                                                     period_means/baseline_present.nc
  3. scales the distance by the focal cell's interannual variability (ICV), C, with the
     PCA truncation from Mahony et al.                reference_members/ or annual_ensmean/
  4. writes: a CSV of every candidate cell's dissimilarity, a global map, and one row in
     analog_summary.csv

Low sigma = a cell whose PRESENT climate resembles the focal cell's FUTURE climate.

LAND MASK (automatic -- see the LAND MASK section below)
--------------------------------------------------------
The analysis is terrestrial, but several variables (TAS_mean, PR_mean, anything from the
CESM2 atmosphere) are defined over ocean as well as land, so without a mask every ocean
cell is a candidate analog. That is not only wrong on the map: it changes the best
analog, the sigma-class percentages, and the surface CSV.

The mask is applied to the candidate pool BEFORE any distance is computed. It is derived
automatically, in this order:
  1. a land-masked variable already inside baseline_present.nc (the model's own land
     definition, exactly on the analysis grid, no extra packages) -- preferred
  2. Natural Earth land polygons via cartopy + shapely -- geometric fallback
If neither is available the run stops rather than quietly analysing the ocean.

Usage:
    python 3_calculate_mahalanobis_distance.py \
        /mnt/research/nasabio/data/climate/L1/analog_analysis/analog_data \
        /mnt/research/nasabio/data/climate/L1/analog_analysis/analog_results \
        --location "Toolik Lake LTER (AK, USA)" 68.63 -149.61 \
        --location "Kellogg Biological Station (MI, USA)" 42.40 -85.40 \
        --location "La Selva Field Station (Costa Rica)" 10.43 -84.00 \
        --variables PR_mean TAS_mean \
        --scenarios ARISE-SAI-1.0 ARISE-SAI-1.5 baseline

    python 3_calculate_mahalanobis_distance.py \
        /mnt/research/nasabio/data/climate/L1/analog_analysis/analog_data \
        /mnt/research/nasabio/data/climate/L1/analog_analysis/analog_results \
        --location "Toolik Lake LTER (AK, USA)" 68.63 -149.61 \
        --location "Kellogg Biological Station (MI, USA)" 42.40 -85.40 \
        --location "La Selva Field Station (Costa Rica)" 10.43 -84.00 \
        --variables PR_mean TAS_mean UV_mean_dose_plant_caldwell fixed_GDD \
        --scenarios ARISE-SAI-1.0 ARISE-SAI-1.5 baseline

    python 3_calculate_mahalanobis_distance.py \
        /mnt/research/nasabio/data/climate/L1/analog_analysis/analog_data \
        /mnt/research/nasabio/data/climate/L1/analog_analysis/analog_results \
        --location "Toolik Lake LTER (AK, USA)" 68.63 -149.61 \
        --location "Kellogg Biological Station (MI, USA)" 42.40 -85.40 \
        --location "La Selva Field Station (Costa Rica)" 10.43 -84.00 \
        --variables land_heatwave_max_intensity pctile_N95 \
        --scenarios ARISE-SAI-1.0 ARISE-SAI-1.5 baseline


  <analog_dir> is the output folder of 1_code_to_avg_files.py (contains period_means/).
  Longitudes can be given as -180..180 or 0..360.
  Locations can also come from a CSV with columns name,lat,lon (--locations-csv).
  Variables can come from variables.csv instead of --variables: mark the ones you want
  in its "keep" column (put a 1) and use --keep-from variables.csv.

Scenario names are the archive's own experiment strings, because that is what
1_code_to_avg_files.py builds its file names from: ARISE-SAI-1.0, ARISE-SAI-1.5, and
"baseline" for the group-matched no-SAI set (baseline_present.nc / baseline_future.nc).
Do NOT use SSP2-4.5 as the no-SAI future: with RESTRICT_BASELINE_GROUPS it holds bioclim
variables only, and SSP2-4.5-A holds etccdi/event only.

Inputs this script expects (made by 1_code_to_avg_files.py):
    period_means/baseline_present.nc, period_means/<scenario>_future.nc   (lat, lon)
    reference_members/baseline_present_members.nc  (member, year, lat, lon) [--icv-mode members]
    annual_ensmean/<ENSMEAN_SCENARIO>_annual_ensmean.nc  (year, lat, lon)   [--icv-mode ensmean]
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
PRESENT_SCENARIO = "baseline"   # period_means/baseline_present.nc and
                                # reference_members/baseline_present_members.nc
ENSMEAN_SCENARIO = "SSP2-4.5"   # --icv-mode ensmean ONLY. Annual files are written per
                                # experiment, so there is no baseline_annual_ensmean.nc.
                                # "SSP2-4.5" is right for bioclim variables; use
                                # "SSP2-4.5-A" for etccdi/event variables.
REF_YEARS = (2015, 2034)        # reference period; matches PERIODS["present"] in
                                # 1_code_to_avg_files.py. Change it in BOTH places.
SIGMA_BINS = [0, 1, 2, 3, 4, np.inf]
SIGMA_LABELS = ["0-1", "1-2", "2-3", "3-4", "4+"]

# ---------------------------------------------------------------------------
# LAND MASK
#
# Source 1: a variable in baseline_present.nc that is itself land-masked. Its non-NaN
# cells become the candidate pool. This is preferred because it is the MODEL's own land
# definition on the analysis grid -- no regridding, no coastline from a different
# dataset, no download.
#
# The names below are tried in order; the first one present in the file AND with a
# plausible land coverage fraction wins. The coverage check matters: an event variable
# such as *_frequency can be NaN over land where no event occurred, which would punch
# holes in the mask, and a globally-defined variable would not mask anything at all.
# Land is ~29% of the globe; the range below allows for the archive excluding Antarctica
# or including inland water.
#
# If none of these is in your file, run this to see what is:
#   python -c "import xarray as xr; ds=xr.open_dataset('<analog_data>/period_means/baseline_present.nc'); [print(f'{float(ds[v].notnull().mean()):.3f}  {v}') for v in sorted(ds.data_vars)]" | sort -n
# then add a variable near 0.25-0.30 to the top of this list.
# ---------------------------------------------------------------------------
LAND_MASK_VARIABLES = [
    "TSMX_high_annual_mean",
    "TSMN_low_annual_mean",
    "land_heatwave_annual_mean",
    "fixed_TXx",
    "fixed_TNn",
    "TSMX_high_frequency",
]
LAND_COVERAGE_RANGE = (0.15, 0.45)   # plausible non-NaN fraction for a land mask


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


def nearest_cell(index, lat, lon):
    """
    Nearest cell to (lat, lon) among the (lat, lon) pairs ACTUALLY in `index`.

    This searches real pairs rather than picking the nearest latitude and the nearest
    longitude independently. With a full grid the two give the same answer; with a
    land-masked pool they do not, because the nearest lat and the nearest lon can
    combine into a cell that is ocean and therefore not in the pool at all.

    Longitudes may be -180..180 or 0..360 on the way in. Returns the cell in the index's
    own convention, plus the approximate snap distance in km, so a focal site that lands
    somewhere unexpected is visible rather than silent.
    """
    lats = index.get_level_values("lat").values.astype(float)
    lons = index.get_level_values("lon").values.astype(float)
    dlat = lats - lat
    # wrap-safe longitude difference: 359.9 and 0.1 are 0.2 degrees apart, not 359.8
    dlon = (lons - (lon % 360) + 180) % 360 - 180
    # a degree of longitude is shorter than a degree of latitude away from the equator,
    # so weight it by cos(lat); otherwise high-latitude sites snap too far east/west
    d_deg = np.hypot(dlat, dlon * np.cos(np.radians(lat)))
    i = int(np.argmin(d_deg))
    return float(lats[i]), float(lons[i]), float(d_deg[i] * 111.0)


# ---------------------------------------------------------------------------
# Reading the averaging-script outputs
# ---------------------------------------------------------------------------
def load_period_means(analog_dir, scenario, period, var_ids, transforms):
    """(n_cells x K) DataFrame of period means. Index = (lat, lon), columns = var_ids."""
    import xarray as xr                       # imported here so the maths can be tested without it

    path = Path(analog_dir) / "period_means" / f"{scenario}_{period}.nc"
    if not path.exists():
        raise SystemExit(f"{path} not found. Scenario names come from the archive's own "
                         f"experiment strings (ARISE-SAI-1.0, ARISE-SAI-1.5, baseline); "
                         f"check what is in {path.parent}.")
    with xr.open_dataset(path) as ds:
        check_vars(ds, var_ids, path)
        df = ds[var_ids].to_dataframe()       # one row per cell, one column per variable
    df = df[var_ids].astype(float)            # fixes the column order and drops any extra columns
    for v in var_ids:
        if v in transforms:
            df[v] = transforms[v](df[v])
    return df


# ---------------------------------------------------------------------------
# Land mask
# ---------------------------------------------------------------------------
def coverage_table(analog_dir):
    """Non-NaN fraction of every variable in the present file. Used for diagnostics."""
    import xarray as xr

    path = Path(analog_dir) / "period_means" / f"{PRESENT_SCENARIO}_present.nc"
    with xr.open_dataset(path) as ds:
        return pd.Series({v: float(ds[v].notnull().mean()) for v in ds.data_vars}
                         ).sort_values()


def land_mask_from_variable(analog_dir, index):
    """
    Land mask from a land-masked variable inside the present file.

    Returns (boolean Series aligned to `index`, description) or (None, None) if no
    variable in LAND_MASK_VARIABLES is present with a plausible coverage fraction.
    """
    import xarray as xr

    path = Path(analog_dir) / "period_means" / f"{PRESENT_SCENARIO}_present.nc"
    lo, hi = LAND_COVERAGE_RANGE
    with xr.open_dataset(path) as ds:
        for name in LAND_MASK_VARIABLES:
            if name not in ds.data_vars:
                continue
            frac = float(ds[name].notnull().mean())
            if not (lo <= frac <= hi):
                print(f"  {name}: {frac:.1%} coverage, outside the {lo:.0%}-{hi:.0%} "
                      f"land range; not used as a mask")
                continue
            mask = ds[name].notnull().to_dataframe(name="land")["land"]
            mask = mask.reindex(index, fill_value=False).astype(bool)
            return mask, f"variable:{name}"
    return None, None


def land_mask_from_natural_earth(index):
    """
    Geometric fallback: Natural Earth land polygons, tested against the cell centres.

    cartopy supplies the shapefile (the same one mapping.py draws outlines from, so the
    mask and the coastline on the figure agree) and shapely does the point-in-polygon
    test. Returns (boolean Series aligned to `index`, description) or (None, None).
    """
    try:
        from cartopy.io import shapereader
        from shapely.ops import unary_union
        import shapely
    except Exception as err:
        print(f"  Natural Earth mask unavailable ({type(err).__name__}: {err})")
        return None, None

    try:
        shp = shapereader.natural_earth(resolution="110m", category="physical", name="land")
        land_geom = unary_union(list(shapereader.Reader(shp).geometries()))
    except Exception as err:                 # no cached copy and no internet on the node
        print(f"  Natural Earth shapefile unavailable ({type(err).__name__}: {err})")
        return None, None

    lats = index.get_level_values("lat").values.astype(float)
    lons = to_lon180(index.get_level_values("lon").values.astype(float))
    try:
        inside = shapely.contains_xy(land_geom, lons, lats)       # shapely 2.x, vectorised
    except AttributeError:                                        # shapely 1.8
        from shapely.geometry import Point
        from shapely.prepared import prep
        prepared = prep(land_geom)
        inside = np.array([prepared.contains(Point(x, y)) for x, y in zip(lons, lats)])
    return pd.Series(inside, index=index), "natural_earth_110m"


def apply_land_mask(analog_dir, A):
    """
    Restrict the candidate pool to land. Returns (masked DataFrame, source description).

    Applied BEFORE any distance is computed, because the pool feeds the best-analog
    argmin, the sigma-class percentages in analog_summary.csv, and the surface CSV --
    masking at plot time would hide the ocean while leaving all three computed over it.
    """
    print("\nLand mask:")
    mask, source = land_mask_from_variable(analog_dir, A.index)
    if mask is None:
        print("  no land-masked variable found in the present file; "
              "trying Natural Earth polygons")
        mask, source = land_mask_from_natural_earth(A.index)
    if mask is None:
        cov = coverage_table(analog_dir)
        raise SystemExit(
            "Could not build a land mask, and this analysis is terrestrial.\n"
            "Neither a land-masked variable (see LAND_MASK_VARIABLES at the top of this "
            "script) nor cartopy/Natural Earth was available.\n"
            "Variable coverage in the present file, lowest first -- add one near 0.25-0.30 "
            "to LAND_MASK_VARIABLES:\n"
            + cov.to_string())

    kept = A[mask.values]
    if kept.empty:
        raise SystemExit(f"land mask ({source}) removed every candidate cell; "
                         f"the mask and the selected variables do not overlap")
    print(f"  source: {source}")
    print(f"  {len(kept)} of {len(A)} cells kept ({100 * len(kept) / len(A):.1f}%)")
    return kept, source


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
            raise FileNotFoundError(f"{path} not found. Rerun 1_code_to_avg_files.py with "
                                    f"--save-reference-members, or use --icv-mode ensmean.")
        with xr.open_dataset(path) as ds:
            check_vars(ds, var_ids, path)
            # selecting one cell first means only that cell's values are read from disk
            pt = ds[var_ids].sel(lat=plat, lon=plon, year=slice(start, end)).load()
        arr = np.stack([pt[v].transpose("member", "year").values for v in var_ids], axis=2)
        arr = apply_transforms(arr.astype(float), var_ids, transforms)      # (member, year, K)
        return pool_members(arr)

    path = Path(analog_dir) / "annual_ensmean" / f"{ENSMEAN_SCENARIO}_annual_ensmean.nc"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Annual files are written per experiment, "
                                f"so there is no baseline_annual_ensmean.nc; set "
                                f"ENSMEAN_SCENARIO to the experiment that matches your "
                                f"variables' group, or use --icv-mode members.")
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
    """% of candidate (land) cells in each sigma class."""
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

    "land=auto" is a constant, not a setting: it is here so that runs made by this
    version of the script get different ids from the unmasked runs made by the previous
    one, which used the same variables but a global candidate pool.

    Scenarios and locations are deliberately absent: adding another location to an
    existing run just adds files to that folder, it does not change the cells already
    computed there.
    """
    return "|".join([";".join(sorted(var_ids)),
                     "log1p=" + ";".join(sorted(args.log1p)),
                     f"icv={args.icv_mode}",
                     f"trunc={args.trunc_sd}",
                     "land=auto"])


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


def register_run(out_root, run_id, args, var_ids, locations, land_source):
    """
    Append one row to <out_dir>/runs.csv - the index of every run you have done, so you
    can answer "which variables made that figure?" without opening any of the outputs.

    Written before the per-location analysis starts, so a run that dies part way through
    still leaves a record of what was attempted. Re-running the same run_id replaces its
    row instead of piling up duplicates.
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
           "land_mask": land_source,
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
    raise SystemExit("Give --variables VAR ... or --keep-from variables.csv")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Climate analogs for focal locations")
    ap.add_argument("analog_dir", help="output folder of 1_code_to_avg_files.py")
    ap.add_argument("out_dir", help="where to write maps, CSVs and the summary")
    ap.add_argument("--location", nargs=3, action="append", metavar=("NAME", "LAT", "LON"))
    ap.add_argument("--locations-csv", help="CSV with columns name,lat,lon")
    ap.add_argument("--variables", nargs="+", help="variable names, e.g. TAS_mean")
    ap.add_argument("--keep-from", help="variables.csv; uses rows with 1 in its keep column")
    ap.add_argument("--scenarios", nargs="+",
                    default=["ARISE-SAI-1.0", "ARISE-SAI-1.5", "baseline"],
                    help="future scenarios to compare with the baseline present")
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
    K = len(var_ids)
    print(f"run_id: {run_id}  ->  {out_dir}")
    print(f"{K} variables: {var_ids}")

    # --- Analog pool A: present normals, complete cases, land only ---------------
    A_full = load_period_means(args.analog_dir, PRESENT_SCENARIO, "present", var_ids, transforms)
    has_data = A_full.notna().sum()
    print(f"\nPresent normals: {len(A_full)} cells. Cells with data, per variable:")
    print(has_data.to_string())
    A = A_full.dropna()                    # a candidate analog needs a value for EVERY variable
    if A.empty:
        raise SystemExit("No cell has data for all selected variables. Land-only variables "
                         "(TSMX, TSMN) and ocean-only variables (SST) never overlap; see the "
                         "counts above and choose variables from one group.")
    print(f"{len(A)} cells have data for all {K} variables "
          f"({100 * len(A) / len(A_full):.1f}% of the grid)")

    A, land_source = apply_land_mask(args.analog_dir, A)
    register_run(out_root, run_id, args, var_ids, locations, land_source)

    # --- Future normals, one table per scenario ---------------------------------
    futures = {s: load_period_means(args.analog_dir, s, "future", var_ids, transforms)
               for s in args.scenarios}

    summary = []
    for name, lat, lon in locations:
        # snapped against the MASKED pool, so a coastal site lands on a land cell that is
        # actually a candidate rather than on a patch of sea just offshore
        plat, plon, snap_km = nearest_cell(A.index, lat, lon)
        print(f"\n=== {name}: requested ({lat}, {lon}) -> land cell "
              f"({plat}, {to_lon180(plon):.2f}), {snap_km:.0f} km away ===")
        if snap_km > 150:
            print(f"  WARNING snapped {snap_km:.0f} km from the requested point; check the "
                  f"coordinates, or whether this site is inside the land mask at all")
        base = {"location": name, "requested_lat": lat, "requested_lon": lon,
                "cell_lat": plat, "cell_lon": round(float(to_lon180(plon)), 4),
                "snap_km": round(snap_km, 1), "land_mask": land_source,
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
            # light gray so the close analogs stand out. Ocean cells are absent from
            # A.index, so they are drawn as blank rather than coloured.
            levels = None if args.continuous else list(np.arange(0, args.vmax + 0.01, 1.0))
            fig, ax = plt.subplots(figsize=(13, 6))
            plot_sigma_map(sigma, A.index,
                           title=(f"{name}: {scenario} future vs {PRESENT_SCENARIO} present\n"
                                  f"{K} variables, {surf['n_pcs']} PCs, ICV mode: {args.icv_mode}, "
                                  f"land mask: {land_source}"),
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