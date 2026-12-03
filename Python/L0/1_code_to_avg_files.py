"""
1_code_to_avg_files.py -- annual ensemble-mean series + period means, one name per variable

Reads the file catalog from build_variable_catalog.py (which files exist on disk,
which members are in each folder, which variables are inside) and writes, under
<out_dir>:

  annual_ensmean/<experiment>_annual_ensmean.nc
      every variable, every year, averaged across ensemble members  (year, lat, lon)
  period_means/<experiment>_<period>.nc
      every variable averaged over the period's years               (lat, lon)
  period_means/baseline_<period>.nc
      THE no-SAI comparison set: each group taken from the SSP run that matches
      the ARISE experiments -- see BASELINE below
  reference_members/baseline_present_members.nc        [--save-reference-members]
      per-member annual values for the present period   (member, year, lat, lon)

One file per experiment, as before: every group is on the same lat/lon grid and
the extra axes are expanded (below), so there is nothing to keep apart. If a
future group turns up on a different horizontal grid it gets its own file with a
__<dims> suffix rather than being silently outer-joined into this one.
  variables.csv  one row per variable: what it is, how NaN-y it is in each
                 experiment, and a "keep" column you fill in to pick the
                 Mahalanobis subset. Your keep flags are carried forward across
                 runs, so editing it is not wasted work.
  folders.csv    one row per (experiment, group, subgroup): members found on
                 disk vs members actually averaged, year spans, grid, whether
                 it is this group's baseline, and which period-means files its
                 variables ended up in.
  file_qc.csv    one row per input file: years, variables, dims, attributes.
                 The only one you can ignore unless a run reports QC problems.

Every variable is stored under a unique name (TAS_mean, marine_heatwave_frequency,
fixed_TXx), so choosing a subset for the Mahalanobis step is just:  ds[list_of_names]

WHAT CHANGED FROM THE PREVIOUS VERSION
--------------------------------------
1. metric/extreme -> group/subgroup, matching the archive's own folders
   (bioclim/TAS, etccdi/Fixed-threshold, event/marine-heatwave).
2. Year spans differ between members of the same ensemble (ARISE-SAI-1.5 r8 and
   r9 run to 2070, the rest stop at 2069), so the catalog parses file names
   instead of predicting them, and load_members() trims to the years every
   member shares and prints what it dropped. Members do not always agree on
   variables either (SSP2-4.5 Fixed-threshold r10 lacks CDD, CWD, R10MM, R20MM),
   so those are intersected the same way.
2b. The groups disagree on the name of the time axis -- bioclim and event use
   "year", ETCCDI uses "time" -- so normalize_year() converts whatever is there
   to an integer "year" on the way in.
2c. UV stores its 5 variables on a 4-level "dose" axis. expand_dataset() splits
   those into UV_mean_dose_1 ... UV_mean_dose_4 so every output variable is
   (year, lat, lon) and the Mahalanobis input stays a flat list of names.
3. Two SSP baselines instead of one, matched per group -- see BASELINE.
4. The marine events are out of the default config (terrestrial analogs, and a
   different grid). Outputs are still written per (group, subgroup) with period
   means grouped by spatial grid, as a guardrail: xr.merge() across two
   different grids does NOT fail, it silently outer-joins the coordinates and
   returns a mostly-NaN array several times larger than either input. So the
   grid carrying the most variables gets the plain file name, any other grid
   gets a __<dims> suffix, and the period_mean_files column of folders.csv
   records where everything went. If O3 or UV turns out to carry a level or waveband axis, that is where
   you will see it. Nothing is regridded here.
5. NaN in the event metrics means "no event", not "missing" -- see FILL_ZERO.

Usage (run from a folder that is NOT inside the data folders):
    ARCHIVE=/mnt/research/ibeem/climate_mhw/SAI_extremes_archive

    # look before you leap: catalog + QC scan, no averaging
    python 1_code_to_avg_files.py $ARCHIVE /path/to/output --scan-only

    # the real run (both SSP baselines are in the default experiment list)
    python 1_code_to_avg_files.py $ARCHIVE /path/to/output --save-reference-members
    python 1_code_to_avg_files.py $ARCHIVE /mnt/research/nasabio/data/climate/L1/analog_analysis/analog_data --save-reference-members

    # one group at a time (bioclim/UV is ~310 MB per member; see MEMORY below)
    python 1_code_to_avg_files.py $ARCHIVE /path/to/output --groups bioclim

MEMORY: load_members() reads every member of one folder into memory at once.
bioclim/UV is ~310 MB x 5 members ~ 1.5 GB, and the marine event files are
~120-175 MB each. Fine on a compute node, not on a login node. Use
--groups / --subgroups to split the job if you hit a limit.

Quick xarray vocabulary used below:
  Dataset   = a bundle of named variables sharing dimensions/coordinates
              (one netCDF file opens as one Dataset).
  DataArray = a single variable, e.g. ds["mean"], with its dims (year, lat, lon),
              coordinate values, and an .attrs dictionary of metadata.
  dim       = a named axis. ds.mean(dim="member") collapses that axis by averaging.
"""
import argparse
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from build_variable_catalog import (EXPERIMENTS, GROUPS, MODEL, STRUCTURAL_DIMS,
                                    build_file_catalog, coverage_report,
                                    discover_variables, expanded_names,
                                    explode_to_variables, make_var_id, sanitize)

# ---------------------------------------------------------------------------
# Settings. A dict maps a key to a value: PERIODS["present"]["years"] -> (2015, 2034).
# "present" exists only for the SSP runs -- the ARISE runs start in 2035, so
# their baseline has to come from an SSP run. To add a period, add an entry here;
# nothing else in the script needs to change.
# ---------------------------------------------------------------------------
PERIODS = {
    "present": {"years": (2015, 2034),
                "experiments": ["SSP2-4.5", "SSP2-4.5-A"]},
    "future":  {"years": (2050, 2069),
                "experiments": ["SSP2-4.5", "SSP2-4.5-A",
                                "ARISE-SAI-1.0", "ARISE-SAI-1.5"]},
}

# ---------------------------------------------------------------------------
# WHICH SSP RUN IS THE BASELINE, PER GROUP (for an ARISE-SAI comparison)
#
# The event and ETCCDI indices are computed against a threshold derived from the
# POOLED ensemble members, so the size of the reference pool changes the numbers.
# ARISE has 5 members and SSP2-4.5-A has 5 (A = ARISE); SSP2-4.5 supplies only 3
# for the event group, because the archive built it as the reference for the
# 3-member G6 experiments. Averaging 5-member ARISE events against a 3-member
# reference would put a pooling artefact into the climate signal.
#
# bioclim needs no threshold, so the pool size is irrelevant, and CESM2 uses one
# underlying scenario for both -- there is only one bioclim reference, which is
# why SSP2-4.5-A has no bioclim folder at all.
#
# The same matching applies to the FUTURE window, not just the reference period:
# the no-SAI 2050-2069 counterfactual for events and ETCCDI is SSP2-4.5-A too.
# That is what baseline_<period>.nc assembles. Each variable keeps an
# "experiment" attribute, so the provenance travels with the data.
#
# Source: Lala, 2 Dec -- "you will use SSP2-4.5 for bioclim reference and
# SSP2-4.5-A for etccdi and event reference for the CESM2-WACCM6 (A refers to
# ARISE)". CESM2-specific: for UKESM the ARISE and G6 bioclim references are
# different runs, so this dict would need revisiting before another model.
# ---------------------------------------------------------------------------
BASELINE = {
    "bioclim": "SSP2-4.5",     # only bioclim available; threshold-free
    "etccdi":  "SSP2-4.5-A",   # threshold pooled over 5 members, matching ARISE
    "event":   "SSP2-4.5-A",   # same
}

# ---------------------------------------------------------------------------
# WHAT A NaN MEANS IN THE EVENT METRICS -- read this before trusting an average
#
# Lala: in the extreme metrics a NaN means "this grid cell had no extreme event",
# not "this value is missing" (which is why the annual means have 0% NaN while
# the extreme metrics run 20-30% NaN). That distinction changes the arithmetic,
# because xarray's .mean() skips NaN by default:
#
#   frequency at one cell, members r6..r10 = [NaN, 3, NaN, NaN, NaN]
#     skipna=True  (the default) -> 3.0   "of the members that had events, 3"
#     filled with 0 first        -> 0.6   "across all 5 members, 0.6 events"
#
# For COUNT-like variables (frequency, duration, annual_mean of a count) the
# second is almost certainly what you want -- the first inflates the mean exactly
# where events are rare, which is the tail the analogs care about. For
# INTENSITY-like variables (mean_intensity, max_intensity) 0 is wrong: with no
# event the intensity is undefined, so skipna is right and the result is
# conditional on an event having happened, with an effective n that varies by
# cell. Something to carry into the Mahalanobis step.
#
# This is left EMPTY on purpose, so nothing is filled behind your back. Set it
# once you have looked at the frac_nan_* columns of variables.csv, using fnmatch patterns
# against the var_id, e.g.:
#     FILL_ZERO = ["*_frequency", "*_duration"]
# Cells that are NaN in every member and year (a land/ocean mask, say) are
# reported separately and are NOT a reason to fill.
# ---------------------------------------------------------------------------
FILL_ZERO = []

# An SSP run is only ever used for the groups BASELINE assigns to it, so by
# default it is averaged for those groups only. Without this, SSP2-4.5 would also
# get an etccdi and event average that nothing consumes -- and worse, those would
# land in SSP2-4.5_present.nc next to the bioclim variables, giving one file a
# 5-member bioclim mean, a 3-member event mean (that folder only has r6,r7,r8)
# and a 14-of-18 ETCCDI set (r10 is missing four precipitation indices). Reaching
# for that file instead of baseline_present.nc would quietly mix member counts.
# The ARISE runs are unaffected: they are not baselines, so they keep every group.
# Pass --all-groups to average every group for every experiment anyway.
RESTRICT_BASELINE_GROUPS = True

COMPRESS = True   # zlib compression in the output files (needs the netCDF4 backend).
                  # Set to False if writing fails with an "unexpected encoding" error.


# ---------------------------------------------------------------------------
# Putting every file on the same axes
#
# The groups do not agree on how they name time: bioclim and event use a "year"
# dimension, the ETCCDI files use "time". Normalising once, on the way in, is
# the alternative to writing "year or time" at every point downstream.
# ---------------------------------------------------------------------------
TIME_DIM_CANDIDATES = ("year", "time", "years", "date")


def normalize_year(ds, year0=None, year1=None, path=""):
    """Return ds with an integer 'year' dimension, whatever it was called."""
    found = next((d for d in TIME_DIM_CANDIDATES if d in ds.dims), None)
    if found is None:
        raise KeyError(f"no recognised time dimension in {path} "
                       f"(dims: {list(ds.dims)})")

    if found in ds.coords:
        coord = ds[found]
        try:
            # works for datetime64 and for cftime objects, which CESM output
            # often uses (noleap calendars cannot be datetime64)
            years = coord.dt.year.values
        except (TypeError, AttributeError):
            years = np.asarray(coord.values)       # already numeric
        years = [int(y) for y in years]
    elif year0 is not None and (year1 - year0 + 1) == ds.sizes[found]:
        # A dimension with no coordinate values. The file name is then the only
        # statement of the period, and it is only trusted when the count matches
        # exactly -- otherwise we would be inventing years.
        years = list(range(year0, year1 + 1))
        print(f"  NOTE: {Path(path).name} has no {found} values; "
              f"labelled {year0}-{year1} from the file name")
    else:
        raise KeyError(f"'{found}' in {path} has no coordinate values and the "
                       f"file name does not account for its length "
                       f"({ds.sizes[found]})")

    if min(years) < 1850 or max(years) > 2200:
        print(f"  WARNING implausible years {min(years)}-{max(years)} in {path}")

    if found != "year":
        ds = ds.rename({found: "year"})
    return ds.assign_coords(year=years)


def expand_dataset(ds):
    """Split any variable carrying an extra axis into one variable per level.

    UV_mean on a 4-level dose axis becomes UV_mean_dose_1 ... UV_mean_dose_4, so
    everything downstream is (year, lat, lon) and the merged outputs do not grow
    a dose dimension. Called AFTER the ensemble mean, where the arrays are small
    -- expanding the stacked members would briefly double several GB.
    """
    plan = expanded_names(ds)
    if not any(sel for _, _, sel in plan):
        return ds                                   # nothing to do
    out = {}
    for final, source, sel in plan:
        da = ds[source].sel(sel) if sel else ds[source]
        # .sel leaves the selected level behind as a scalar coordinate
        da = da.drop_vars(list(sel), errors="ignore")
        da.attrs = {**ds[source].attrs,
                    **{f"selected_{k}": str(v) for k, v in sel.items()}}
        if sel:
            da.attrs["source_variable"] = source
        out[final] = da
    return xr.Dataset(out, attrs=ds.attrs)


# ---------------------------------------------------------------------------
# Grid bookkeeping. A "signature" is the HORIZONTAL dimensions and their sizes,
# e.g. (("lat", 192), ("lon", 288)). Only those decide whether two datasets can
# be merged: an extra axis on one variable is fine (and is expanded away above),
# but two different lat/lon grids must never meet in one xr.merge.
# ---------------------------------------------------------------------------
HORIZONTAL_DIMS = ("lat", "lon", "latitude", "longitude", "nlat", "nlon")


def grid_signature(ds):
    dims = [d for d in ds.dims if d in HORIZONTAL_DIMS]
    return tuple(sorted((d, int(ds.sizes[d])) for d in dims))


def grid_label(sig):
    return "_".join(f"{d}{n}" for d, n in sig) or "nospatial"


# ---------------------------------------------------------------------------
# Step 0: quality-control scan. Opens each file lazily (metadata only) and
# records what is actually inside: years, variables, dimensions, and whatever
# the global attributes claim about experiment/member/variable.
#
# Why: the catalog is built from folder and file NAMES. This confirms the
# CONTENTS agree -- that the years in the name match the year coordinate, that
# every file in a folder holds the same variables, and that a file sitting in
# the SSP2-4.5 folder really says SSP2-4.5 (where it says anything at all; the
# attribute conventions here are not guaranteed, so a missing attribute is
# reported as empty, not as a failure).
#
# Worth checking in the output: bioclim CLT and O3 started in 2016 rather than
# 2015 in the old L1 copy. Lala says the harmonized archive fixes that, and
# first_year is where you confirm it.
# ---------------------------------------------------------------------------
def scan_files(files):
    rows = []
    # itertuples() yields one row at a time; columns become attributes (r.path, r.member...)
    for r in files.itertuples():
        # "with" closes the file automatically when the block ends
        with xr.open_dataset(r.path) as ds:
            # normalise here too, so years_match_name compares like with like:
            # the ETCCDI files store "time", not "year"
            try:
                norm = normalize_year(ds, r.year0, r.year1, r.path)
                years, time_error = norm["year"].values, ""
            except KeyError as e:
                years, time_error = [], str(e)
            sig = grid_signature(ds)
            attrs = ds.attrs
            rows.append({
                "experiment": r.experiment, "group": r.group, "subgroup": r.subgroup,
                "member": r.member, "path": r.path,
                "first_year": int(min(years)) if len(years) else None,
                "last_year": int(max(years)) if len(years) else None,
                "n_years": len(years),
                # the name says 2035-2069; does the year coordinate agree?
                "years_match_name": (len(years) > 0
                                     and int(min(years)) == r.year0
                                     and int(max(years)) == r.year1),
                # expected variables (from the folder's reference file) that are absent
                "missing_vars": [v for v in r.variables if v not in ds.data_vars],
                # variables present here but not in the folder's reference file
                "extra_vars": [v for v in ds.data_vars if v not in r.variables],
                "dims": grid_label(sig),
                # an extra axis beyond time and space (UV's dose) is expected
                # and handled by expand_dataset; recorded, not treated as a fault
                "extra_dims": [d for d in ds.dims if d not in STRUCTURAL_DIMS],
                "time_error": time_error,
                # .attrs is a dict of file metadata; .get returns None if the key is absent
                "attr_experiment": attrs.get("experiment", attrs.get("scenario")),
                "attr_member": attrs.get("member", attrs.get("realization")),
                "attr_variable": attrs.get("variable"),
                "attr_clim_reference": attrs.get("clim_reference"),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 1: load every member of one (group, subgroup) folder and stack them along
# a new "member" dimension. Members are sorted by number first, so the member
# coordinate reads r6,r7,r8,r9,r10 rather than the r10,r6,r7,r8,r9 that
# alphabetical file order would give.
# ---------------------------------------------------------------------------
def load_members(group):
    group = group.sort_values("member")
    members = list(group["member"])
    # open_dataset is lazy: it reads only metadata until the values are needed
    datasets = [xr.open_dataset(p) for p in group["path"]]
    try:
        # every file gets an integer "year" dimension first, whatever it was called
        datasets = [normalize_year(ds, y0, y1, p) for ds, y0, y1, p
                    in zip(datasets, group["year0"], group["year1"], group["path"])]

        # Members do not always hold the same VARIABLES either: SSP2-4.5
        # Fixed-threshold r10 is missing CDD, CWD, R10MM and R20MM. Averaging a
        # variable over whichever members happen to have it would mean different
        # variables resting on different members, so keep the ones they all share
        # and say what went.
        var_sets = [set(ds.data_vars) for ds in datasets]
        common_vars = sorted(set.intersection(*var_sets))
        dropped_vars = sorted(set.union(*var_sets) - set(common_vars))
        if dropped_vars:
            short = [f"r{m}" for m, vs in zip(members, var_sets)
                     if set(common_vars) != vs]
            print(f"  NOTE: dropped {dropped_vars} -- absent from {','.join(short)}. "
                  f"To keep them instead, flag that member in FLAGGED in "
                  f"build_variable_catalog.py and rerun.")
            datasets = [ds[common_vars] for ds in datasets]

        # Members cover different year ranges in this archive (ARISE-SAI-1.5 r8/r9
        # run to 2070, the rest to 2069). Keep only the years EVERY member has, so
        # each year of the ensemble mean averages the same set of members. Sets make
        # this easy: set.intersection(...) returns the items present in all of them.
        year_sets = [{int(y) for y in ds["year"].values} for ds in datasets]
        common_years = sorted(set.intersection(*year_sets))
        all_years = set.union(*year_sets)
        if len(common_years) < len(all_years):
            print(f"  NOTE: trimmed to years all members share; "
                  f"dropped {sorted(all_years - set(common_years))}")
        trimmed = [ds.sel(year=common_years) for ds in datasets]

        # concat creates the new "member" axis. join="exact" makes xarray raise
        # instead of silently padding with NaN if the members are not on identical
        # lat/lon -- that error is wanted: it means two members of the same ensemble
        # are not on the same footing. .load() then reads the values into memory,
        # which must happen BEFORE the files are closed below.
        # float32 here rather than after the mean: UV is stored as float64 on a
        # 4-level dose axis, so 5 members is ~10 GB read as-is and ~5 GB like
        # this. The outputs are float32 either way, and day counts up to 2^24
        # are still exact.
        stacked = xr.concat(trimmed, dim="member", join="exact").load().astype("float32")
    finally:
        # "finally" runs even if concat raised, so file handles never leak
        for ds in datasets:
            ds.close()
    # label the new axis with member IDs so you can select by name later
    return stacked.assign_coords(member=[f"r{m}" for m in members])


def period_mean(annual, start, end, label):
    """Average the annual maps over start..end. Warns (does not fail) if years are missing."""
    # .sel with a slice selects by coordinate VALUE (years), not position, and
    # includes both endpoints, so slice(2015, 2034) is 20 years.
    sub = annual.sel(year=slice(start, end))
    n_expected = end - start + 1
    n_found = sub.sizes.get("year", 0)
    if n_found == 0:
        print(f"  WARNING {label}: no years in {start}-{end}; skipped")
        return None
    if n_found != n_expected:
        print(f"  WARNING {label}: only {n_found} of {n_expected} years in {start}-{end}")
    # keep_attrs=True stops xarray from discarding the variable metadata
    out = sub.mean(dim="year", keep_attrs=True)
    # record how many years were actually averaged, so it is never a mystery later
    for name in out.data_vars:
        out[name].attrs["years_used"] = f"{int(sub['year'].min())}-{int(sub['year'].max())}"
        out[name].attrs["n_years_used"] = n_found
    return out


def save_nc(ds, path):
    path.parent.mkdir(parents=True, exist_ok=True)     # create folders if they don't exist
    # encoding is a dict of per-variable storage settings: variable name -> settings dict
    encoding = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars} if COMPRESS else None
    ds.to_netcdf(path, encoding=encoding)
    print(f"  wrote {path}")


def merge_by_grid(parts, path_stem, attrs, layout_rows, tag):
    """Merge period-mean pieces into one file PER SPATIAL GRID.

    parts is a list of dicts with keys sig / name / ds / experiment / group.
    The grid holding the most variables gets the plain file name so the main
    Mahalanobis input stays predictable; any other grid gets a __<dims> suffix.
    """
    by_grid = {}
    for part in parts:
        # dict.setdefault(key, []) returns the list already stored under key,
        # or inserts [] and returns that
        by_grid.setdefault(part["sig"], []).append(part)
    ranked = sorted(by_grid.items(),
                    key=lambda kv: -sum(len(p["ds"].data_vars) for p in kv[1]))
    for i, (sig, group_parts) in enumerate(ranked):
        suffix = "" if i == 0 else f"__{grid_label(sig)}"
        merged = xr.merge([p["ds"] for p in group_parts], join="exact")
        merged.attrs = {**attrs, "grid": grid_label(sig)}
        path = Path(f"{path_stem}{suffix}.nc")
        save_nc(merged, path)
        for p in group_parts:
            layout_rows.append({"file": path.name, "experiment": p["experiment"],
                                "group": p["group"], "subgroup": p["subgroup"]})
    if len(ranked) > 1:
        print(f"  NOTE: {tag} spans {len(ranked)} grids "
              f"({', '.join(grid_label(s) for s, _ in ranked)}); written to "
              f"separate files, see period_mean_files in folders.csv")


# ---------------------------------------------------------------------------
# The two bookkeeping tables. Both are written at one row per thing, so there is
# one place to look per question: "what is this variable?" -> variables.csv,
# "what went into this average, and where did it go?" -> folders.csv.
# ---------------------------------------------------------------------------
def write_variables(out_dir, index, nan_rows):
    path = out_dir / "variables.csv"
    out = index.copy()

    if nan_rows:
        nan = pd.DataFrame(nan_rows)
        # One frac_nan column PER EXPERIMENT rather than an average across them:
        # a variable can be 25% NaN in the baseline and 30% in ARISE, and that
        # difference is a result, not noise to be summarised away. pivot_table
        # turns the "experiment" values into column names.
        wide = nan.pivot_table(index="var_id", columns="experiment",
                               values="frac_nan", aggfunc="max")
        wide.columns = [f"frac_nan_{c}" for c in wide.columns]
        # the always-NaN share is a land/ocean mask: effectively identical across
        # experiments, so one column is enough
        extra = (nan.groupby("var_id")
                    .agg(frac_always_nan=("frac_always_nan", "max"),
                         filled_zero=("filled_zero", "any")))
        out = (out.merge(wide.reset_index(), on="var_id", how="left")
                  .merge(extra.reset_index(), on="var_id", how="left"))

    # Keep the hand-filled "keep" flags: this file is rewritten every run, and
    # re-entering 60-odd rows because you reran the averaging would be a waste.
    out["keep"] = ""
    if path.exists():
        try:
            prev = pd.read_csv(path)
            if {"var_id", "keep"} <= set(prev.columns):
                prior = {v: k for v, k in zip(prev["var_id"], prev["keep"])
                         if pd.notna(k) and str(k).strip() != ""}
                out["keep"] = [prior.get(v, "") for v in out["var_id"]]
                if prior:
                    print(f"  carried forward {len(prior)} 'keep' flags "
                          f"from the previous variables.csv")
        except Exception as e:          # a corrupt or hand-mangled file
            print(f"  could not reuse the previous variables.csv ({e}); "
                  f"'keep' starts empty")
    out.to_csv(path, index=False)
    print(f"{len(out)} variables -> variables.csv")
    return out


def write_folders(out_dir, coverage, usage_rows, layout_rows):
    # coverage comes from the catalog (everything on disk); usage from the
    # averaging loop (what this run actually used). Same grain, so one table:
    # a left join keeps folders that the --subgroups/--members filters skipped,
    # with averaged=False, instead of making them vanish.
    out = coverage.rename(columns={"n_members": "n_members_on_disk",
                                   "members": "members_on_disk"})
    if usage_rows:
        usage = pd.DataFrame(usage_rows).rename(
            columns={"n_members": "n_members_used", "members": "members_used"})
        out = out.merge(usage, on=["experiment", "group", "subgroup"], how="left")
        out["averaged"] = out["n_members_used"].notna()
    if layout_rows:
        # which output files this folder's variables ended up in; replaces the
        # separate layout table, which only had something to say when a run
        # spanned more than one grid
        files = (pd.DataFrame(layout_rows)
                 .groupby(["experiment", "group", "subgroup"])["file"]
                 .agg(lambda s: ";".join(sorted(set(s)))).reset_index()
                 .rename(columns={"file": "output_files"}))
        out = out.merge(files, on=["experiment", "group", "subgroup"], how="left")
    out.to_csv(out_dir / "folders.csv", index=False)
    print(f"{len(out)} folders -> folders.csv")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(root, out_dir, experiments, groups, subgroups, members,
        save_ref_members, scan_only, all_groups=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Catalog: what is on disk, and what is inside it ----------------------
    catalog = build_file_catalog(root, model=MODEL, experiments=experiments,
                                 groups=groups)
    if not len(catalog):
        print("No files found. Check the root path and experiment names.")
        return
    coverage = coverage_report(catalog)
    catalog = discover_variables(catalog)

    # Keep only usable files, then apply the command-line filters.
    # Each line narrows the table with a True/False mask; ~ means "not".
    files = catalog[catalog["usable"]]
    if subgroups:
        files = files[files["subgroup"].isin(subgroups)]
    if members:
        files = files[files["member"].isin([int(m) for m in members])]
    print(f"\nUsing {len(files)} files "
          f"({sum(Path(p).stat().st_size for p in files['path']) / 1e9:.1f} GB on disk)")

    # --- Variable index: written once, same for every experiment -------------
    # Built from the full catalog (not the filtered files) so the index always
    # lists every variable, even in a small test run.
    index = (explode_to_variables(catalog)
             .drop_duplicates("var_id")[["var_id", "group", "subgroup", "variable"]]
             .reset_index(drop=True))

    # --- QC scan: read the problems before trusting the averages -------------
    qc = scan_files(files)
    qc.to_csv(out_dir / "file_qc.csv", index=False)
    print("\nYear coverage and dimensions (rows = files that agree):")
    # groupby + size() counts files per combination. A folder whose files start a
    # year later than the rest, or sit on a different grid, shows up as its own row.
    print(qc.groupby(["experiment", "group", "subgroup", "first_year", "last_year", "dims"])
            .size().to_string())
    # | means "or" between True/False columns; ~ flips years_match_name so True = problem
    extra = qc[qc["extra_dims"].str.len() > 0]
    if len(extra):
        # not a problem: reported so it is visible that these became several
        # output variables each
        axes = sorted({d for lst in extra["extra_dims"] for d in lst})
        print(f"\n{len(extra)} files carry an extra axis ({', '.join(axes)}); "
              f"those variables are split into one per level "
              f"(e.g. UV_mean -> UV_mean_dose_1 ...).")
    bad = qc[(qc["missing_vars"].str.len() > 0) | (qc["extra_vars"].str.len() > 0)
             | (qc["time_error"].str.len() > 0) | ~qc["years_match_name"]]
    if len(bad):
        print(f"\nQC PROBLEMS in {len(bad)} files (see file_qc.csv):")
        print(bad[["path", "missing_vars", "extra_vars", "first_year", "last_year",
                   "years_match_name"]].to_string(index=False))
    if scan_only:
        # the NaN columns need the data in memory, so they are absent here; the
        # rest of both tables is already known
        write_variables(out_dir, index, nan_rows=None)
        write_folders(out_dir, coverage, usage_rows=None, layout_rows=None)
        print("\n--scan-only: stopping before any averaging.")
        return

    # --- Main loop: experiment -> (group, subgroup) folder -> members ---------
    # Period means are small 2-D maps, so they are all collected here and written
    # after the loop: that is what lets baseline_<period>.nc pull bioclim from one
    # experiment and events/ETCCDI from another.
    usage_rows, layout_rows, nan_rows, collected, ref_collected = [], [], [], [], []
    for experiment in experiments:
        print(f"\n=== {experiment} ===")
        # one Dataset per folder is collected here and merged into a single file
        # per experiment at the end of the loop. Variable names are unique, every
        # folder is on the same lat/lon grid, and the extra axes have been
        # expanded away, so the merge is a straight join on (year, lat, lon).
        annual_parts = []
        exp_files = files[files["experiment"] == experiment]
        if RESTRICT_BASELINE_GROUPS and not all_groups:
            if experiment in set(BASELINE.values()):     # this is a baseline run
                mine = {g for g, e in BASELINE.items() if e == experiment}
                skipped = sorted(set(exp_files["group"]) - mine)
                if skipped:
                    print(f"skipping {', '.join(skipped)} here -- "
                          f"{experiment} is the baseline for {', '.join(sorted(mine))} "
                          f"only (--all-groups to override)")
                exp_files = exp_files[exp_files["group"].isin(mine)]
        # groupby with two columns yields ((group, subgroup), rows) pairs; the
        # "for (a, b), c" form unpacks the key tuple. Each group is one folder.
        for (group, subgroup), rows in exp_files.groupby(["group", "subgroup"]):
            member_ids = [f"r{m}" for m in sorted(rows["member"])]
            label = f"{experiment} {group}/{subgroup}"
            print(f"{label}: {len(member_ids)} members ({','.join(member_ids)})")

            stacked = load_members(rows)                 # dims: (member, year, lat, lon)

            # Rename e.g. 'frequency' -> 'marine_heatwave_frequency' so names are
            # unique across folders (every bioclim file calls its variable "mean").
            # Keep the mapping so each variable can record its original name.
            new_names = {v: make_var_id(group, subgroup, v) for v in stacked.data_vars}
            stacked = stacked.rename(new_names)

            # Provenance, attached before the averaging so keep_attrs carries it
            # through the mean and the expansion. These travel inside the netCDF
            # file, which is how you tell, inside baseline_present.nc, that
            # TAS_mean came from SSP2-4.5 and fixed_TXX from SSP2-4.5-A.
            source_of = {new: old for old, new in new_names.items()}
            for name in stacked.data_vars:
                stacked[name].attrs.update({
                    "group": group, "subgroup": subgroup,
                    "variable": source_of[name],
                    "model": MODEL, "experiment": experiment,
                    "members": ",".join(member_ids), "n_members": len(member_ids),
                    "clim_reference": stacked.attrs.get("clim_reference", "NA"),
                })

            # How much of each variable is NaN, BEFORE anything is filled. Two
            # numbers, because they mean different things: frac_always_nan is the
            # share of grid cells that are NaN in every member and every year (a
            # mask -- an ocean cell in a land variable), while frac_nan counts
            # every NaN value. The gap between them is the "no event here this
            # year" NaNs that FILL_ZERO is about.
            collapse = [d for d in ("member", "year") if d in stacked.dims]
            for final, source, sel in expanded_names(stacked):
                isnan = (stacked[source].sel(sel) if sel else stacked[source]).isnull()
                nan_rows.append({
                    "experiment": experiment, "group": group, "subgroup": subgroup,
                    "var_id": final,
                    "frac_nan": round(float(isnan.mean()), 4),
                    "frac_always_nan": round(float(isnan.all(dim=collapse).mean()), 4)
                                       if collapse else None,
                    "filled_zero": any(fnmatch(source, pat) for pat in FILL_ZERO),
                })

            # Optional, opt-in: treat "no event" NaNs as zeros for the variables
            # you nominate in FILL_ZERO. fnmatch does shell-style matching, so
            # "*_frequency" catches land_heatwave_frequency and high_light_frequency.
            filled = [n for n in stacked.data_vars
                      if any(fnmatch(n, pat) for pat in FILL_ZERO)]
            if filled:
                print(f"  filling NaN with 0 in: {', '.join(filled)}")
                for name in filled:
                    attrs = stacked[name].attrs
                    stacked[name] = stacked[name].fillna(0)
                    stacked[name].attrs = attrs
            for name in stacked.data_vars:
                stacked[name].attrs["nan_filled_zero"] = \
                    "yes" if name in filled else "no"

            # Ensemble mean for every year: the "member" axis disappears, leaving
            # (year, lat, lon). float32 halves the file size; the precision is far
            # beyond what the climate indices need. NOTE: .mean() skips NaN unless
            # the variable was filled above -- see the FILL_ZERO comment at the top.
            annual = expand_dataset(stacked.mean(dim="member", keep_attrs=True))
            stem = f"{group}_{sanitize(subgroup)}"
            sig = grid_signature(annual)
            annual_parts.append({"experiment": experiment, "group": group,
                                 "subgroup": subgroup, "name": stem,
                                 "sig": sig, "ds": annual})

            # Period means come from the annual means just computed, not from
            # re-reading the files.
            for period, spec in PERIODS.items():
                if experiment in spec["experiments"]:
                    start, end = spec["years"]
                    pm = period_mean(annual, start, end, label)
                    if pm is not None:
                        collected.append({"experiment": experiment, "period": period,
                                          "group": group, "subgroup": subgroup,
                                          "name": stem, "sig": sig, "ds": pm})

            # Optional: keep the individual members for the present period -- what
            # you need for interannual variability (ICV) in the Mahalanobis
            # distance, since averaging members first smooths out exactly the
            # year-to-year variability ICV is meant to measure. Saved only for the
            # SSP run that BASELINE designates for this group, so the ICV estimate
            # and the baseline mean rest on the same members.
            if (save_ref_members and experiment == BASELINE.get(group)
                    and experiment in PERIODS["present"]["experiments"]):
                start, end = PERIODS["present"]["years"]
                ref = expand_dataset(stacked.sel(year=slice(start, end)))
                if ref.sizes.get("year", 0):
                    ref_collected.append({"experiment": experiment, "group": group,
                                          "subgroup": subgroup, "name": stem,
                                          "sig": grid_signature(ref), "ds": ref})

            usage_rows.append({
                "experiment": experiment, "group": group, "subgroup": subgroup,
                "n_members": len(member_ids), "members": ",".join(member_ids),
                "first_year": int(annual["year"].min()),
                "last_year": int(annual["year"].max()),
                "dims": grid_label(sig),
                "is_baseline_for_group": experiment == BASELINE.get(group),
            })

        # --- one annual file for this experiment -----------------------------
        if annual_parts:
            merge_by_grid(annual_parts,
                          out_dir / "annual_ensmean" / f"{experiment}_annual_ensmean",
                          {"model": MODEL, "experiment": experiment,
                           "description": "Mean across ensemble members; "
                                          "annual values retained"},
                          layout_rows, f"{experiment}_annual")

    # --- Write the period means ----------------------------------------------
    pm_dir = out_dir / "period_means"
    # one file per experiment per period, as a straight record of each run
    for experiment in experiments:
        for period in PERIODS:
            parts = [c for c in collected
                     if c["experiment"] == experiment and c["period"] == period]
            if parts:
                start, end = PERIODS[period]["years"]
                merge_by_grid(parts, pm_dir / f"{experiment}_{period}",
                              {"model": MODEL, "experiment": experiment,
                               "period": f"{start}-{end}",
                               "description": "Mean across years, then across members"},
                              layout_rows, f"{experiment}_{period}")

    # the assembled no-SAI baseline: each group from the SSP run BASELINE names
    print("\n=== baseline (" +
          ", ".join(f"{g}<-{e}" for g, e in BASELINE.items()) + ") ===")
    for period in PERIODS:
        parts = [c for c in collected if c["period"] == period
                 and c["experiment"] == BASELINE.get(c["group"])]
        if not parts:
            print(f"  {period}: nothing to assemble "
                  f"(are both SSP runs in --experiments?)")
            continue
        got = sorted({c["group"] for c in parts})
        want = sorted(g for g in BASELINE if g in groups)
        if got != want:
            print(f"  WARNING {period}: baseline has {got}, expected {want}")
        start, end = PERIODS[period]["years"]
        merge_by_grid(parts, pm_dir / f"baseline_{period}",
                      {"model": MODEL, "period": f"{start}-{end}",
                       "experiment": ",".join(f"{g}={e}" for g, e in BASELINE.items()),
                       "description": "No-SAI baseline; group-matched SSP run "
                                      "(see each variable's experiment attribute)"},
                      layout_rows, f"baseline_{period}")

    # --- reference members for ICV, assembled the same way as the baseline ----
    # Merged into ONE file across the two SSP runs: for CESM2 these are the same
    # underlying simulation, so r6 in SSP2-4.5 and r6 in SSP2-4.5-A are the same
    # member and the member axis lines up. That is a CESM2 fact, not a general one.
    if ref_collected:
        print("\n=== reference members (present, per member) ===")
        merge_by_grid(ref_collected,
                      out_dir / "reference_members" / "baseline_present_members",
                      {"model": MODEL, "period": "present",
                       "experiment": ",".join(f"{g}={e}" for g, e
                                              in BASELINE.items()),
                       "description": "Per-member annual values "
                                      "(for interannual variability)"},
                      layout_rows, "baseline_present_members")

    # Record which members went into each average, and where each variable
    # ended up, for reproducibility
    print()
    write_variables(out_dir, index, nan_rows)
    write_folders(out_dir, coverage, usage_rows, layout_rows)

    # the variables where NaN is doing real work: some values missing, but not a
    # fixed mask. These are the FILL_ZERO candidates.
    nan = pd.DataFrame(nan_rows)
    if len(nan):
        candidates = nan[(nan["frac_nan"] - nan["frac_always_nan"].fillna(0) > 0.01)
                         & ~nan["filled_zero"]]
        if len(candidates):
            print(f"\n{len(candidates)} variables carry NaNs beyond a fixed mask and "
                  f"were averaged with skipna=True (see the frac_nan_* columns in "
                  f"variables.csv and the FILL_ZERO note at the top of this script):")
            print(candidates.groupby("var_id")[["frac_nan", "frac_always_nan"]]
                  .max().sort_values("frac_nan", ascending=False).head(20).to_string())
    print("\nDone.")


# This block runs only when the file is executed as a script, not when its
# functions are imported into a notebook. argparse turns the command-line words
# into the arguments that run() needs.
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="archive root: the folder containing the MODEL folders")
    ap.add_argument("out_dir", help="where to write the outputs")
    ap.add_argument("--experiments", nargs="+", default=EXPERIMENTS)
    ap.add_argument("--groups", nargs="+", default=GROUPS,
                    help="bioclim etccdi event (default: all)")
    ap.add_argument("--subgroups", nargs="+", default=None,
                    help="e.g. TAS PR marine-heatwave (default: all)")
    ap.add_argument("--members", nargs="+", default=None,
                    help="e.g. 6 7 8 (default: all usable)")
    ap.add_argument("--save-reference-members", action="store_true",
                    help="also save per-member annual values for the present period")
    ap.add_argument("--scan-only", action="store_true", help="run the QC scan and stop")
    ap.add_argument("--all-groups", action="store_true",
                    help="average every group for every experiment, including the "
                         "groups an SSP run is not the baseline for")
    a = ap.parse_args()
    run(a.root, a.out_dir, a.experiments, a.groups, a.subgroups,
        a.members, a.save_reference_members, a.scan_only, a.all_groups)