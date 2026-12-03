"""
build_variable_catalog.py -- what files exist, and what variables live inside them.

Archive layout (root = the folder that holds the MODEL folders):

    root/<model>/<experiment>/bioclim/<VAR>/bioclim_<tag>_<experiment>_r<m>_<y0>-<y1>.nc
    root/<model>/<experiment>/etccdi/<Fixed-threshold|Percentile-based>/ETCCDI_<fixed|bootstrap>_<tag>_<experiment>_r<m>_<y0>-<y1>.nc
    root/<model>/<experiment>/event/<event>/<Event>_<tag>_<experiment>_r<m>_<y0>-<y1>.nc

for example

    CESM2-WACCM6/ARISE-SAI-1.0/bioclim/TAS/bioclim_CESM2-WACCM_ARISE-SAI-1.0_r6_2035-2069.nc
    CESM2-WACCM6/SSP2-4.5/etccdi/Fixed-threshold/ETCCDI_fixed_CESM2-WACCM_SSP2-4.5_r6_2015-2069.nc
    CESM2-WACCM6/ARISE-SAI-1.5/event/marine-heatwave/Marine-heatwave_CESM2-WACCM_ARISE-SAI-1.5_r9_2035-2070.nc

WHAT CHANGED, AND WHY THE CODE HAD TO CHANGE WITH IT
----------------------------------------------------
The previous version wrote down every file it EXPECTED (scenario x metric x
member), built the path from a format string, and asked the disk "are you
there?". That worked because names were fully predictable: bioclim_indicators_006.nc.

It cannot work now: the year span is part of the file name and it varies between
members of the same ensemble (r6 ends 2069, r9 ends 2070; marine files sometimes
run a year longer than the land ones). You cannot write the expected name down
without already knowing the answer.

So this version works the other way around: glob the disk, parse each name with
one regular expression, and report COVERAGE (which members actually turned up in
each folder) instead of a missing-file list. A gap now shows up as "this folder
has 3 members while the rest of the experiment has 5", which is the thing you
actually need to know before averaging.

Second change: "metric" and "extreme" are gone. The archive's own vocabulary is
  group    -- bioclim | etccdi | event
  subgroup -- the folder inside it: TAS, Fixed-threshold, marine-heatwave, ...
and the catalog uses those two words everywhere. Old CONCLD -> CLT, PRECT -> PR;
the old precip_indices (CDD, CWD, PRCPTOT, R95pTOT) now live in etccdi; the old
FSDS/SOLLD/SOLSD light metrics collapse to the high-light / low-light events.

Third change: variable names inside the files are not hard-coded either. The old
FAMILIES dict listed them; now discover_variables() opens ONE file per
(group, subgroup) and reads ds.data_vars. Nothing here needs editing when the
index list inside an ETCCDI file changes.

Usage:
    python build_variable_catalog.py /mnt/research/ibeem/climate_mhw/SAI_extremes_archive
or in a notebook:
    from build_variable_catalog import build_file_catalog, discover_variables
"""
import re
import sys
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# 1. Configuration. A dict maps a key to a value, so SUBGROUPS["bioclim"]
#    returns that group's list of folder names. Keeping the rules here (rather
#    than buried in loops) means one edit propagates everywhere.
# ---------------------------------------------------------------------------

# The archive also holds UKESM1.1 and MIROC-ES2H; this analysis is CESM2 only.
MODEL = "CESM2-WACCM6"

# The two ARISE experiments and both SSP runs. The SSP runs are not duplicates:
#   SSP2-4.5-A  the 5-member reference matched to ARISE (A = ARISE)
#   SSP2-4.5    carries the only bioclim group, and is the reference the archive
#               built for the G6 experiments, which this analysis does not use
# See BASELINE in 1_code_to_avg_files.py for which groups come from which.
EXPERIMENTS = ["SSP2-4.5", "SSP2-4.5-A", "ARISE-SAI-1.0", "ARISE-SAI-1.5"]

# Which subgroups to accept inside each group. Set a value to None to mean
# "take whatever folders are on disk" -- useful when the archive gains a
# subgroup and you want to see it before deciding.
SUBGROUPS = {
    "bioclim": ["CLT", "O3", "PR", "TAS", "UV"],
    "etccdi":  ["Fixed-threshold", "Percentile-based"],
    # marine-heatwave / marine-coldwave are deliberately left out: the analogs
    # are terrestrial, and those files are on a different (ocean) grid, so
    # including them would mean a regridding step. Add them back here if you
    # ever want marine analogs -- the grid check in 1_code_to_avg_files.py will
    # route them to their own output file rather than corrupting the main one.
    "event":   ["high-light", "low-light",
                "land-heatwave", "land-coldwave"],
}
GROUPS = list(SUBGROUPS)          # list() on a dict gives its keys

# Short, file-name-safe stand-ins used when building variable names.
# "Fixed-threshold" -> "fixed" keeps var_ids readable: fixed_TXx, pctile_TX90p.
SUBGROUP_LABELS = {"Fixed-threshold": "fixed", "Percentile-based": "pctile"}

# Ensemble members to flag as unreliable. Key is a tuple; "*" is a wildcard for
# that position, so you can flag one member everywhere in an experiment:
#   ("ARISE-SAI-1.5", "*", "*", 7): "drift in control period"
# or exclude one file so the variables it lacks survive for the other members:
#   ("SSP2-4.5", "etccdi", "Fixed-threshold", 10): "missing 4 precip indices"
# Flagged files stay in the catalog (nothing silently vanishes) with usable=False.
FLAGGED = {}

# One regex for every file name in the archive. Reading it right to left:
#   _r(\d+)       member number, r6 ... r10
#   _(\d{4})-(\d{4})  the year span, which is why we parse instead of predict
#   the two [^_]+ groups are the model tag and experiment: both contain hyphens
#   and dots but never an underscore, which is what makes this unambiguous
#   prefix is greedy (.+) so it can swallow the underscore in "ETCCDI_fixed"
FILENAME = re.compile(
    r"^(?P<prefix>.+)"
    r"_(?P<model_tag>[^_]+)"
    r"_(?P<experiment>[^_]+)"
    r"_r(?P<member>\d+)"
    r"_(?P<year0>\d{4})-(?P<year1>\d{4})\.nc$"
)


def flag_reason(experiment, group, subgroup, member):
    """Most specific flag wins; '*' matches anything in that position."""
    for key in [(experiment, group, subgroup, member),
                (experiment, group, "*", member),
                (experiment, "*", "*", member)]:
        if key in FLAGGED:
            return FLAGGED[key]
    return None


def sanitize(name):
    """TAS -> TAS, marine-heatwave -> marine_heatwave, SSP2-4.5 -> SSP2_4_5.

    Hyphens and dots are fine in folder names but awkward in variable names,
    so anything that is not a letter, digit or underscore becomes an underscore.
    """
    return re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_")


def make_var_id(group, subgroup, variable):
    """One unique, readable name per variable.

    bioclim/TAS/mean              -> TAS_mean
    event/marine-heatwave/frequency -> marine_heatwave_frequency
    etccdi/Fixed-threshold/TXx    -> fixed_TXx

    The subgroup is the discriminator: every bioclim file is literally named
    bioclim_*.nc and every one of them contains a variable called "mean", so
    without the subgroup in the name the TAS and PR means would collide.
    """
    label = SUBGROUP_LABELS.get(subgroup, sanitize(subgroup))
    return f"{label}_{variable}"


# Axes that are "structural" everywhere: time, space, ensemble. Anything else on
# a variable (UV's dose=4) is treated as a set of separate variables -- see
# expanded_names below.
STRUCTURAL_DIMS = ("year", "time", "lat", "lon", "latitude", "longitude",
                   "nlat", "nlon", "member")


def expanded_names(ds):
    """Plan how each variable in ds becomes one or more output variables.

    Returns [(final_name, source_name, selector), ...] where selector is a dict
    like {"dose": 2} to be passed to .sel(). Variables on the plain
    (year, lat, lon) axes get an empty selector and are left alone.

    Why: UV stores 5 variables on a 4-level "dose" axis. Left as-is, a "period
    mean" would still carry that axis, every merged output file would gain a
    dose dimension, and the Mahalanobis step could not treat its inputs as a
    flat list of names. Splitting dose into UV_mean_dose_1 ... UV_mean_dose_4 is
    also the honest reading: four dose definitions are four variables, not four
    samples of one.
    """
    plan = []
    for name, da in ds.data_vars.items():
        extra = [d for d in da.dims if d not in STRUCTURAL_DIMS]
        if not extra:
            plan.append((name, name, {}))
            continue
        # labels for each extra axis: its coordinate values if it has any,
        # otherwise plain positions
        axis_levels = []
        for d in extra:
            labels = list(ds[d].values) if d in ds.coords else list(range(ds.sizes[d]))
            axis_levels.append([(d, v) for v in labels])
        # itertools.product gives every combination, which handles the (unlikely)
        # case of two extra axes on one variable
        from itertools import product
        for combo in product(*axis_levels):
            suffix = "_".join(f"{d}_{sanitize(str(v))}" for d, v in combo)
            plan.append((f"{name}_{suffix}", name, dict(combo)))
    return plan


# ---------------------------------------------------------------------------
# 2. File-level catalog: one row per .nc file found on disk.
# ---------------------------------------------------------------------------

def parse_path(path, root):
    """Pull model/experiment/group/subgroup/member/years out of one path.

    Returns a dict, or None if the name does not match FILENAME (those are
    reported separately rather than silently skipped).
    """
    m = FILENAME.match(path.name)
    if m is None:
        return None
    d = m.groupdict()
    # path.parts of .../CESM2-WACCM6/ARISE-SAI-1.0/bioclim/TAS/file.nc, counted
    # from the end: [-1] file, [-2] subgroup, [-3] group, [-4] experiment, [-5] model
    parts = path.relative_to(root).parts
    return {
        "model": parts[0],
        "experiment": parts[1],
        "group": parts[2],
        "subgroup": parts[3],
        "member": int(d["member"]),
        "year0": int(d["year0"]),
        "year1": int(d["year1"]),
        "n_years_from_name": int(d["year1"]) - int(d["year0"]) + 1,
        "prefix": d["prefix"],
        "model_tag": d["model_tag"],
        "experiment_in_name": d["experiment"],
        "path": str(path),
    }


def build_file_catalog(root, model=MODEL, experiments=EXPERIMENTS,
                       groups=None, subgroups=SUBGROUPS, verbose=True):
    """Glob root/<model>/<experiment>/<group>/<subgroup>/*.nc into a DataFrame."""
    root = Path(root)
    groups = groups or GROUPS
    rows, unparsed = [], []

    for experiment in experiments:
        base = root / model / experiment
        if not base.is_dir():
            if verbose:
                print(f"NOTE: no folder for {model}/{experiment}")
            continue
        # */*/*.nc = group/subgroup/file, i.e. exactly the depth we expect.
        # sorted() makes runs reproducible; glob order is not guaranteed.
        for nc in sorted(base.glob("*/*/*.nc")):
            info = parse_path(nc, root)
            if info is None:
                unparsed.append(str(nc))
                continue
            if info["group"] not in groups:
                continue
            allowed = subgroups.get(info["group"]) if subgroups else None
            if allowed is not None and info["subgroup"] not in allowed:
                continue
            reason = flag_reason(info["experiment"], info["group"],
                                 info["subgroup"], info["member"])
            info["usable"] = reason is None
            info["flag_reason"] = reason
            # does the experiment in the file name agree with the folder it sits in?
            info["name_matches_folder"] = info["experiment_in_name"] == info["experiment"]
            rows.append(info)

    catalog = pd.DataFrame(rows)
    if verbose:
        print(f"{len(catalog)} files catalogued "
              f"({(~catalog['usable']).sum() if len(catalog) else 0} flagged unusable)")
        if unparsed:
            print(f"{len(unparsed)} file names did not match the expected pattern:")
            for p in unparsed[:10]:
                print("  ", p)
        if len(catalog) and not catalog["name_matches_folder"].all():
            bad = catalog.loc[~catalog["name_matches_folder"], "path"]
            print(f"WARNING: {len(bad)} files whose name disagrees with their folder:")
            for p in bad.head(10):
                print("  ", p)
    return catalog


# ---------------------------------------------------------------------------
# 3. Which variables are inside the files. One file is opened per
#    (group, subgroup) -- the members of a folder are assumed to share a
#    layout, and 1_code_to_avg_files.py's QC scan re-checks every file.
# ---------------------------------------------------------------------------

def discover_variables(catalog, verbose=True):
    """Add a 'variables' column: the data_vars found in that folder's files.

    xarray is imported here rather than at the top of the module so the path
    logic above can be built and inspected without opening any netCDFs.
    """
    import xarray as xr

    raw, final, extras = {}, {}, {}
    # groupby on two columns yields ((group, subgroup), rows) pairs; the
    # "for (a, b), rows" form unpacks the key tuple into two variables.
    for (group, subgroup), rows in catalog.groupby(["group", "subgroup"]):
        sample = rows.sort_values("member").iloc[0]
        key = (group, subgroup)
        with xr.open_dataset(sample["path"]) as ds:       # lazy: metadata only
            raw[key] = list(ds.data_vars)
            final[key] = [f for f, _, _ in expanded_names(ds)]
            extras[key] = sorted({d for d in ds.dims if d not in STRUCTURAL_DIMS})
        if verbose:
            note = (f"  [on a {'/'.join(extras[key])} axis -> "
                    f"{len(final[key])} output variables]" if extras[key] else "")
            print(f"{group}/{subgroup}: {len(raw[key])} variables "
                  f"-> {', '.join(raw[key])}{note}")

    out = catalog.copy()
    # one list per row, looked up by that row's (group, subgroup) key.
    # "variables" stays the RAW names, because that is what the QC scan compares
    # against each file; "var_names" is what actually comes out the other end.
    out["variables"] = [raw.get((g, s), [])
                        for g, s in zip(out["group"], out["subgroup"])]
    out["var_names"] = [final.get((g, s), [])
                        for g, s in zip(out["group"], out["subgroup"])]
    out["extra_dims"] = [",".join(extras.get((g, s), []))
                         for g, s in zip(out["group"], out["subgroup"])]
    return out


# ---------------------------------------------------------------------------
# 4. Variable-level catalog: one row per variable per file.
#    DataFrame.explode() turns a list column into one row per list item.
# ---------------------------------------------------------------------------

def explode_to_variables(file_catalog):
    if "var_names" not in file_catalog:
        raise ValueError("run discover_variables() first")
    out = (file_catalog
           .drop(columns=["variables"])
           .explode("var_names")
           .rename(columns={"var_names": "variable"})
           .dropna(subset=["variable"])
           .reset_index(drop=True))
    out["var_id"] = [make_var_id(g, s, v) for g, s, v
                     in zip(out["group"], out["subgroup"], out["variable"])]
    return out


# ---------------------------------------------------------------------------
# 5. Sanity checks
# ---------------------------------------------------------------------------

def coverage_report(catalog, verbose=True):
    """One row per (experiment, group, subgroup): members present, year spans.

    This replaces the old missing-file list. 'odd' marks folders whose member
    set differs from the most common member set in that experiment -- e.g.
    SSP2-4.5/event has r6,r7,r8 while SSP2-4.5/bioclim has r6..r10.
    """
    rows = []
    for (experiment, group, subgroup), g in catalog.groupby(["experiment", "group", "subgroup"]):
        rows.append({
            "experiment": experiment, "group": group, "subgroup": subgroup,
            "n_members": g["member"].nunique(),
            "members": ",".join(str(m) for m in sorted(g["member"].unique())),
            "year_spans": ",".join(sorted({f"{a}-{b}" for a, b
                                           in zip(g["year0"], g["year1"])})),
        })
    cov = pd.DataFrame(rows)
    if len(cov):
        # mode() gives the most common value; [0] takes the first if tied
        modal = cov.groupby("experiment")["members"].agg(lambda s: s.mode()[0])
        cov["odd"] = [m != modal[e] for e, m in zip(cov["experiment"], cov["members"])]
    if verbose and len(cov):
        print("\nCoverage (odd=True means this folder's member set differs "
              "from the rest of its experiment):")
        print(cov.to_string(index=False))
    return cov


if __name__ == "__main__":
    root = sys.argv[1]
    files = build_file_catalog(root)
    coverage_report(files)
    files = discover_variables(files)
    variables = explode_to_variables(files)
    print(f"\n{len(files)} file rows -> {len(variables)} variable rows")
    files.to_pickle("file_catalog.pkl")        # pickle keeps the list column intact
    variables.to_csv("variable_catalog.csv", index=False)