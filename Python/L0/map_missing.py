r"""
map_missing.py -- where are the NaNs? Maps the missing-data pattern for one variable.

    # one year
    python map_missing.py <analog_dir> SOLSD_high_duration --year 2016

    # every year that has any gap, plus a usable-years summary panel
    python map_missing.py <analog_dir> SOLSD_high_duration

    # a period-mean field instead of the annual members file
    python map_missing.py <analog_dir> CONCLD_mean --source period_means --scenario SSD245

Colour = how many ensemble members are missing at that cell in that year. 0 (pale) means
the year is usable there; anything else makes the year unusable at that cell, because
pool_members() needs every member present.

The final panel counts usable YEARS per cell across the whole reference period, which is
the number that decides whether a cell survives at all.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from mapping import add_outline

PRESENT_SCENARIO = "SSP245"
REF_YEARS = (2015, 2034)


def to_lon180(lon, grid):
    """Shift 0..360 longitudes to -180..180 and reorder the columns to match."""
    lon = ((np.asarray(lon) + 180) % 360) - 180
    order = np.argsort(lon)
    return lon[order], grid[..., order]


def draw(ax, lon, lat, grid, cmap, norm, domain, outline, extent):
    mesh = ax.pcolormesh(lon, lat, grid, cmap=cmap, norm=norm, shading="nearest")
    # the land-mask fallback needs a grid that is NaN off-domain, so pass the domain
    add_outline(ax, outline, lon=lon, lat=lat,
                grid=np.where(domain, 1.0, np.nan), states=False, lw=0.4,
                halo=False, min_area=3.0)
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    return mesh


def main():
    ap = argparse.ArgumentParser(description="Map where a variable's NaNs are")
    ap.add_argument("analog_dir")
    ap.add_argument("variable")
    ap.add_argument("--year", type=int, nargs="+", help="specific years; default: all with gaps")
    ap.add_argument("--source", choices=["members", "ensmean", "period_means"],
                    default="members")
    ap.add_argument("--scenario", default=PRESENT_SCENARIO,
                    help="which scenario file for --source ensmean/period_means")
    ap.add_argument("--period", default="present", choices=["present", "future"])
    ap.add_argument("--out", help="output png (default <variable>_missing.png here)")
    ap.add_argument("--ncols", type=int, default=4)
    ap.add_argument("--max-panels", type=int, default=12)
    ap.add_argument("--extent", nargs=4, type=float, default=[-180, 180, -90, 90],
                    metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"))
    ap.add_argument("--outline", default="auto")
    ap.add_argument("--dpi", type=int, default=160)
    args = ap.parse_args()

    import xarray as xr

    d = Path(args.analog_dir)
    v = args.variable
    outline = None if args.outline.lower() == "none" else args.outline

    if args.source == "period_means":
        path = d / "period_means" / f"{args.scenario}_{args.period}.nc"
        with xr.open_dataset(path) as ds:
            if v not in ds.data_vars:
                raise SystemExit(f"{v} not in {path.name}")
            da = ds[v].transpose("lat", "lon")
            field, lat, lon = da.values, ds["lat"].values, ds["lon"].values
        miss = (~np.isfinite(field)).astype(float)[None]     # (1, lat, lon)
        titles = [f"{args.scenario} {args.period}: missing"]
        n_mem, usable = 1, None
    else:
        if args.source == "members":
            path = d / "reference_members" / f"{PRESENT_SCENARIO}_present_members.nc"
            dims = ("member", "year", "lat", "lon")
        else:
            path = d / "annual_ensmean" / f"{args.scenario}_annual_ensmean.nc"
            dims = ("year", "lat", "lon")
        with xr.open_dataset(path) as ds:
            if v not in ds.data_vars:
                raise SystemExit(f"{v} not in {path.name}")
            sub = ds.sel(year=slice(*REF_YEARS))
            arr = sub[v].transpose(*dims).values
            years = sub["year"].values
            lat, lon = ds["lat"].values, ds["lon"].values
        if arr.ndim == 3:
            arr = arr[None]                                   # add a member axis
        n_mem = arr.shape[0]
        nan = ~np.isfinite(arr)                               # (M, T, lat, lon)
        miss = nan.sum(axis=0).astype(float)                  # members missing, per year
        usable = (~nan).all(axis=0).sum(axis=0).astype(float)  # usable years per cell

        if args.year:
            keep = [int(np.flatnonzero(years == y)[0]) for y in args.year
                    if (years == y).any()]
            if not keep:
                raise SystemExit(f"none of {args.year} are in {years.min()}..{years.max()}")
        else:
            gaps = [(i, miss[i].sum()) for i in range(len(years)) if miss[i].any()]
            if not gaps:
                print(f"{v}: no missing values in any year; showing the first year only")
                gaps = [(0, 0)]
            gaps.sort(key=lambda t: -t[1])
            keep = sorted(i for i, _ in gaps[:args.max_panels])
            if len(gaps) > args.max_panels:
                print(f"{len(gaps)} years have gaps; showing the {args.max_panels} worst")
        miss = miss[keep]
        titles = [f"{years[i]}  ({100 * miss[k].mean() / n_mem:.1f}% member-cells NaN)"
                  for k, i in enumerate(keep)]

    domain = np.isfinite(np.asarray(
        field if args.source == "period_means" else arr).reshape(-1, *miss.shape[-2:])
        ).any(axis=0)

    # discrete colours: 0 members missing .. n_mem missing
    base = plt.get_cmap("YlOrRd")
    cmap = ListedColormap(["#f0f0f0"] + [base(x) for x in np.linspace(0.25, 0.95, n_mem)])
    norm = BoundaryNorm(np.arange(-0.5, n_mem + 1), n_mem + 1)

    n_panels = len(miss) + (1 if usable is not None else 0)
    ncols = min(args.ncols, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    aspect = (args.extent[3] - args.extent[2]) / (args.extent[1] - args.extent[0])
    fig_w = 13.0
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, constrained_layout=True,
                             figsize=(fig_w, 0.7 + nrows * (fig_w / ncols) * aspect))
    flat_axes = axes.ravel()
    lon180, miss180 = to_lon180(lon, miss)
    _, domain180 = to_lon180(lon, domain)

    for k, title in enumerate(titles):
        mesh = draw(flat_axes[k], lon180, lat, miss180[k], cmap, norm, domain180,
                    outline, args.extent)
        flat_axes[k].set_title(title, fontsize=9)
    fig.colorbar(mesh, ax=flat_axes[:len(titles)].tolist(), shrink=0.7,
                 ticks=range(n_mem + 1),
                 label="ensemble members missing" if n_mem > 1 else "missing (1 = NaN)")

    if usable is not None:
        ax = flat_axes[len(titles)]
        _, usable180 = to_lon180(lon, usable)
        m2 = ax.pcolormesh(lon180, lat, usable180, cmap="viridis", shading="nearest",
                           vmin=0, vmax=usable.max() if usable.max() else 1)
        add_outline(ax, outline, lon=lon180, lat=lat,
                    grid=np.where(domain180, 1.0, np.nan), states=False, lw=0.4,
                    halo=False, min_area=3.0)
        ax.set_xlim(args.extent[0], args.extent[1]); ax.set_ylim(args.extent[2], args.extent[3])
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("usable years per cell", fontsize=9, fontweight="bold")
        # horizontal: a vertical bar here would widen this column and knock the whole
        # grid out of alignment, because constrained_layout matches column widths
        fig.colorbar(m2, ax=ax, shrink=0.8, label="years", orientation="horizontal",
                     location="bottom", pad=0.02)

    for ax in flat_axes[n_panels:]:
        ax.axis("off")

    fig.suptitle(f"{v} -- missing data ({args.source})", fontsize=12, fontweight="bold")
    out = Path(args.out) if args.out else Path(f"{v}_missing.png")
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()