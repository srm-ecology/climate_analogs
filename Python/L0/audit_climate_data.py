r"""
audit_climate_data.py -- data-quality report for every variable in the analog inputs.

Answers, for all variables at once, the question we had to answer by hand for
CONCLD_mean: how much is missing, where, and is the variable usable at all?

    python audit_climate_data.py \
        /mnt/research/nasabio/data/climate/L1/analog_data \
        /mnt/research/nasabio/data/climate/L1/analog_audit

Writes, in out_dir:
    variable_audit.csv       one row per variable: status, notes, coverage, gaps, ranges
    variable_year_nan.csv    variable x year  % NaN in the ensemble-member file
    variable_member_nan.csv  variable x member % NaN
    data_audit.png           the same three things as heatmaps, sorted worst-first
                             (variables absent from the member file have no row here;
                             they are still in variable_audit.csv, marked FAIL)

Status column:
    FAIL  unusable for ICV (no cell has enough years, or it never varies, or no data)
    WARN  usable, but something is off (a dead year, a dead member, scattered gaps,
          cells with no variability, or cells present now with no future value)
    OK    nothing unusual

Percentages are of each variable's OWN domain (cells where it has any data), so
land-only variables are not scored down for missing the ocean. pct_grid reports how
much of the globe that domain covers.
"""
import argparse
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_metrics import audit_series, audit_field, classify

PRESENT_SCENARIO = "SSP245"
REF_YEARS = (2015, 2034)


def find_scenarios(analog_dir):
    """Future scenarios are whatever period_means/<name>_future.nc files exist."""
    pm = Path(analog_dir) / "period_means"
    return sorted(re.sub(r"_future\.nc$", "", p.name) for p in pm.glob("*_future.nc"))


def flat(da, *dims):
    """DataArray -> numpy with the named dims first and lat/lon flattened to cells."""
    da = da.transpose(*dims)
    n_lead = len(dims) - 2
    return da.values.reshape(*da.shape[:n_lead], -1)


def main():
    ap = argparse.ArgumentParser(description="Data-quality audit of the analog inputs")
    ap.add_argument("analog_dir", help="output folder of make_averages.py")
    ap.add_argument("out_dir", help="where to write the report")
    ap.add_argument("--variables", nargs="+", help="default: every variable present")
    ap.add_argument("--min-years", type=int, default=3,
                    help="years a cell needs for pool_members() to use it (default 3)")
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--no-ensmean", action="store_true",
                    help="skip the annual_ensmean files (faster)")
    args = ap.parse_args()

    import xarray as xr

    d = Path(args.analog_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scenarios = find_scenarios(d)
    icv_path = d / "reference_members" / f"{PRESENT_SCENARIO}_present_members.nc"
    pres_path = d / "period_means" / f"{PRESENT_SCENARIO}_present.nc"
    for p in (icv_path, pres_path):
        if not p.exists():
            raise SystemExit(f"missing required file: {p}")
    print(f"scenarios found: {scenarios}")

    ic = xr.open_dataset(icv_path)
    pm = xr.open_dataset(pres_path)
    futures = {s: xr.open_dataset(d / "period_means" / f"{s}_future.nc") for s in scenarios}
    ensmeans = {}
    if not args.no_ensmean:
        for s in scenarios:
            p = d / "annual_ensmean" / f"{s}_annual_ensmean.nc"
            if p.exists():
                ensmeans[s] = xr.open_dataset(p)

    variables = args.variables or sorted(pm.data_vars)
    # slice the reference years ONCE, not once per variable
    sub = ic.sel(year=slice(*REF_YEARS))
    ens_sub = {s: ds.sel(year=slice(*REF_YEARS)) for s, ds in ensmeans.items()}
    years = sub["year"].values
    members = ic["member"].values if "member" in ic.dims else [0]
    print(f"{len(variables)} variables, {len(members)} members, {len(years)} years "
          f"({years.min()}-{years.max()})\n")

    rows, year_nan, member_nan = [], {}, {}
    for k, v in enumerate(variables, 1):
        print(f"  [{k:>3}/{len(variables)}] {v}", flush=True)
        if v not in ic.data_vars:
            rows.append({"variable": v, "status": "FAIL",
                         "notes": "not present in the ensemble-member file",
                         "domain_cells": 0, "pct_grid": 0.0})
            continue

        r = audit_series(flat(sub[v], "member", "year", "lat", "lon"),
                         min_years=args.min_years)
        # labels, not positions: the note and the CSV column must say the same thing
        r["dead_year_labels"] = [int(years[i]) for i in r["dead_years"]]
        r["dead_member_labels"] = [str(members[i]) for i in r["dead_members"]]
        year_nan[v] = r["year_nan_pct"]
        member_nan[v] = r["member_nan_pct"]

        row = {"variable": v, "domain_cells": r["domain_cells"],
               "pct_grid": round(r["pct_grid"], 1),
               "pct_complete": round(r["pct_complete"], 1),
               "pct_min_years": round(r["pct_min_years"], 1),
               "pct_no_variability": round(r["pct_no_variability"], 1),
               "median_usable_years": r["median_usable_years"],
               # a missing member makes every year look dead; report the member only
               "dead_years": ("" if r["dead_members"]
                              else ";".join(str(y) for y in r["dead_year_labels"])),
               "dead_members": ";".join(str(members[i]) for i in r["dead_members"]),
               "dead_years_list": r["dead_years"], "dead_members_list": r["dead_members"]}

        # period means: coverage now, and whether those cells still exist in the future
        pres = flat(pm[v], "lat", "lon") if v in pm.data_vars else None
        if pres is not None:
            fstat = audit_field(pres)
            row.update(present_cells=fstat["cells"], present_min=fstat["min"],
                       present_median=fstat["median"], present_max=fstat["max"])
            pres_ok = np.isfinite(pres)
            worst = 0.0
            for s in scenarios:
                fds = futures[s]
                if v not in fds.data_vars:
                    row[f"{s}_gap_pct"] = np.nan
                    continue
                fut_ok = np.isfinite(flat(fds[v], "lat", "lon"))
                gap = (100 * (pres_ok & ~fut_ok).sum() / pres_ok.sum()
                       if pres_ok.any() else 0.0)
                row[f"{s}_gap_pct"] = round(float(gap), 1)
                worst = max(worst, float(gap))
            row["pct_future_coverage_gap"] = round(worst, 1)

        for s, eds in ens_sub.items():
            if v not in eds.data_vars:
                continue
            e = audit_series(flat(eds[v], "year", "lat", "lon"),
                             min_years=args.min_years)
            row[f"{s}_ensmean_dead_years"] = ";".join(
                str(int(years[i])) for i in e["dead_years"] if i < len(years))

        row["status"], row["notes"] = classify(dict(r, **{
            "pct_future_coverage_gap": row.get("pct_future_coverage_gap")}),
            min_years=args.min_years)
        rows.append(row)

    for ds in [ic, pm, *futures.values(), *ensmeans.values()]:
        ds.close()

    df = pd.DataFrame(rows)
    order = {"FAIL": 0, "WARN": 1, "OK": 2}
    df = df.sort_values(["status", "variable"], key=lambda c: c.map(order).fillna(3)
                        if c.name == "status" else c).reset_index(drop=True)
    df.drop(columns=[c for c in ("dead_years_list", "dead_members_list") if c in df]
            ).to_csv(out / "variable_audit.csv", index=False)

    yn = pd.DataFrame(year_nan, index=years).T.round(2)
    yn.index.name = "variable"
    yn.to_csv(out / "variable_year_nan.csv")
    mn = pd.DataFrame(member_nan, index=[str(m) for m in members]).T.round(2)
    mn.index.name = "variable"
    mn.to_csv(out / "variable_member_nan.csv")

    print("\n" + "=" * 74)
    counts = df["status"].value_counts()
    print("  " + "   ".join(f"{s}: {int(counts.get(s, 0))}" for s in ("FAIL", "WARN", "OK")))
    print("=" * 74)
    flagged = df[df["status"] != "OK"]
    if flagged.empty:
        print("  nothing unusual")
    for _, r in flagged.iterrows():
        print(f"  {r['status']:<5} {r['variable']:<34} {r['notes']}")
    print(f"\nWrote {out / 'variable_audit.csv'} and two matrices.")

    if not args.no_figure and len(yn):
        plot_order = df["variable"].tolist()
        yn_p = yn.reindex([v for v in plot_order if v in yn.index])
        mn_p = mn.reindex(yn_p.index)
        bars = df.set_index("variable").reindex(yn_p.index)["pct_min_years"]
        h = max(4.0, 0.19 * len(yn_p) + 1.6)
        fig, axes = plt.subplots(1, 3, figsize=(14, h),
                                 gridspec_kw={"width_ratios": [len(years), len(members) + 2, 9]},
                                 constrained_layout=True)
        for ax, data, title in ((axes[0], yn_p, "% NaN by year"),
                                (axes[1], mn_p, "% NaN by member")):
            im = ax.imshow(data.values, aspect="auto", cmap="magma_r", vmin=0, vmax=100)
            ax.set_xticks(range(data.shape[1]))
            ax.set_xticklabels(data.columns, rotation=90, fontsize=6)
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.set_yticks(range(len(data)))
            ax.set_yticklabels(data.index if ax is axes[0] else [], fontsize=6)
        fig.colorbar(im, ax=axes[1], shrink=0.5, label="% NaN")
        colors = {"FAIL": "#b2182b", "WARN": "#ef8a62", "OK": "#4d9221"}
        axes[2].barh(range(len(bars)), bars.values,
                     color=[colors.get(s, "0.6") for s in
                            df.set_index("variable").reindex(yn_p.index)["status"]])
        axes[2].set_yticks(range(len(bars))); axes[2].set_yticklabels([])
        axes[2].invert_yaxis(); axes[2].set_xlim(0, 100)
        axes[2].set_title(f"% cells with >={args.min_years} usable years",
                          fontsize=10, fontweight="bold")
        axes[2].tick_params(labelsize=7)
        for ax in axes[:2]:
            ax.invert_yaxis() if False else None
        fig.savefig(out / "data_audit.png", dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"Wrote {out / 'data_audit.png'}")


if __name__ == "__main__":
    main()