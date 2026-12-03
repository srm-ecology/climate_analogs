r"""
make_panel_figure.py -- a 3x3 grid of global analog maps for slides.

Rows    = focal locations, one label per row (left edge)
Columns = climate scenarios, one label per column (top edge)
Right   = ONE shared sigma-dissimilarity colorbar

It does NOT redo any of the Mahalanobis maths. It reads what
3alt_calculate_mahalanobis_distance.py already wrote:

    <results_dir>/<SafeName>_<SCENARIO>_surface.csv   lat, lon, lon180, mahalanobis, sigma
    <results_dir>/analog_summary.csv                  focal cell + best analog per panel

so this is fast (no netCDF, no xarray, no ICV/PCA) and the figure can be restyled as
many times as you like without touching the analysis.

Usage (defaults are exactly the 3 sites x 3 scenarios asked for):

    python 4_panel_figure.py \
        /mnt/research/nasabio/data/climate/L1/analog_results \
        /mnt/research/nasabio/data/climate/L1/analog_results/panel_3x3.png

    python 4_panel_figure.py \
        /mnt/research/nasabio/data/climate/L1/analog_analysis/analog_results/v2_b229f0 \
        /mnt/research/nasabio/data/climate/L1/analog_analysis/analog_results/v2_b229f0/panel_3x3.png \
        --col baseline "SSP2-4.5 (no SAI)" \
        --col ARISE-SAI-1.5 "ARISE-SAI 1.5" \
        --col ARISE-SAI-1.0 "ARISE-SAI 1.0"

To change which panels appear, repeat --row / --col (order on screen = order given):

    python 4_panel_figure.py <results_dir> <out.png> \
        --row "Toolik Lake LTER (AK, USA)"        "Toolik Field Station" \
        --row "Kellogg Biological Station (MI, USA)" "Kellogg Biological Station" \
        --col SSP245        "SSP2-4.5" \
        --col ARISE_SAI_1p5 "ARISE-SAI-1.5"
"""
import argparse
import re
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # write straight to a file; no display on the HPCC
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mapping import sigma_scale, plot_sigma_panel, label_points

# ---------------------------------------------------------------------------
# Defaults: the figure asked for. (location name as given to --location, row label)
# The location name must match what you passed to the analysis, because that is what
# the output file names and analog_summary.csv were built from.
# ---------------------------------------------------------------------------
DEFAULT_ROWS = [
    ("Toolik Lake LTER (AK, USA)",           "Toolik Field Station (Alaska, USA)"),
    ("Kellogg Biological Station (MI, USA)", "Kellogg Biological Station (Michigan, USA)"),
    ("La Selva Field Station (Costa Rica)",  "La Selva Field Station (Costa Rica)"),
]
DEFAULT_COLS = [
    ("SSP245",        "SSP2-4.5"),
    ("ARISE_SAI_1p5", "ARISE-SAI-1.5"),
    ("ARISE_SAI_1p0", "ARISE-SAI-1.0"),
]

FOCAL_LABEL = "focal site"                  # in-panel label text; row label already names the site
ANALOG_LABEL = "best analog (σ = {sigma:.2f})"
CBAR_LABEL = "Sigma dissimilarity to focal site's future climate (σ)"


def wrap_label(text, width):
    """Wrap a row label so it fits down the short side of a panel. Honours any \n given."""
    if not width:
        return text
    return "\n".join("\n".join(textwrap.wrap(line, width)) or line
                     for line in text.split("\n"))


def figure_size(extent, nrows, ncols, fig_width, cbar_loc):
    """
    Work the figure size out from the MAP, instead of guessing it.

    Why this matters: every panel has set_aspect("equal"), so a world map is locked to a
    width:height of (lon range):(lat range). If the axes slot matplotlib hands it is wider
    than that, the map shrinks inside its slot and you get the empty columns you saw.
    Sizing the figure so the slots already match the map aspect makes those gaps vanish.

    Strips reserved outside the maps (inches): row labels on the left, column titles on
    top, and the horizontal colorbar underneath when it is at the bottom.
    """
    left, top = 0.85, 0.40
    bottom = 0.90 if cbar_loc == "bottom" else 0.18
    right = 1.45 if cbar_loc == "right" else 0.12
    aspect = (extent[3] - extent[2]) / (extent[1] - extent[0])      # panel height / width
    maps_w = fig_width - left - right
    maps_h = maps_w * aspect * nrows / ncols
    return (fig_width, top + maps_h + bottom)


def safe_name(name):
    """Same rule as the analysis script, so the file names match."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def surface_path(results_dir, location, scenario):
    """The per-cell CSV for one panel, with a glob fallback if the name was sanitised oddly."""
    direct = Path(results_dir) / f"{safe_name(location)}_{scenario}_surface.csv"
    if direct.exists():
        return direct
    hits = sorted(Path(results_dir).glob(f"*{scenario}_surface.csv"))
    token = safe_name(location).split("_")[0]
    hits = [h for h in hits if h.name.startswith(token)]
    return hits[0] if len(hits) == 1 else direct      # returning `direct` gives a clear error


def load_panel(results_dir, location, scenario, summary):
    """
    Everything one panel needs:
      sigma   (n,)            per-cell dissimilarity
      index   (lat, lon)      MultiIndex matching sigma, longitudes in the file's own
                              0..360 convention (plot_sigma_panel converts for display)
      focal   (lat, lon180)   the grid cell used as the focal location
      best    (lat, lon180, sigma)  the single closest analog
    Returns None if this location/scenario was skipped or never run.
    """
    path = surface_path(results_dir, location, scenario)
    if not path.exists():
        print(f"  missing: {path.name}")
        return None
    df = pd.read_csv(path)
    index = pd.MultiIndex.from_arrays([df["lat"].values, df["lon"].values],
                                      names=["lat", "lon"])

    # focal cell: from the summary if available, which is authoritative
    row = summary[(summary["location"] == location)
                  & (summary["future_scenario"] == scenario)]
    focal = None
    if len(row):
        r = row.iloc[0]
        if pd.notna(r.get("cell_lat")):
            focal = (float(r["cell_lat"]), float(r["cell_lon"]))

    # best analog: recomputed from this CSV so the marker always matches the map shown
    best_i = int(np.nanargmin(df["mahalanobis"].values))
    best = (float(df["lat"].iloc[best_i]), float(df["lon180"].iloc[best_i]),
            float(df["sigma"].iloc[best_i]))
    return dict(sigma=df["sigma"].values, index=index, focal=focal, best=best)


def main():
    ap = argparse.ArgumentParser(description="3x3 panel figure of climate-analog maps")
    ap.add_argument("results_dir", help="folder written by the Mahalanobis script")
    ap.add_argument("out_path", help="figure to write, e.g. panel_3x3.png (or .pdf/.svg)")
    ap.add_argument("--row", nargs=2, action="append", metavar=("LOCATION", "LABEL"),
                    help="one row: location name as passed to --location, then its label")
    ap.add_argument("--col", nargs=2, action="append", metavar=("SCENARIO", "LABEL"),
                    help="one column: scenario folder/file tag, then its label")
    ap.add_argument("--levels", nargs="+", type=float, default=[0, 1, 2, 3, 4],
                    help="shared sigma class boundaries (default 0 1 2 3 4)")
    ap.add_argument("--cmap", default="viridis_r")
    ap.add_argument("--continuous", action="store_true",
                    help="smooth colour scale instead of flat 1-sigma classes; --levels "
                         "still sets the ends of the scale and the colorbar ticks")
    ap.add_argument("--over-color", default="lightgray",
                    help="colour for cells above the top class (default lightgray)")
    ap.add_argument("--extent", nargs=4, type=float, default=[-180, 180, -58, 84],
                    metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"))
    ap.add_argument("--fig-width", type=float, default=12.0,
                    help="figure width in inches; the HEIGHT is derived from the map "
                         "extent so panels tile with no gaps (default 12)")
    ap.add_argument("--figsize", nargs=2, type=float, default=None,
                    help="override both dimensions; usually leave this alone and use "
                         "--fig-width, or gaps between panels come back")
    ap.add_argument("--cbar-loc", choices=["bottom", "right"], default="bottom")
    ap.add_argument("--row-label-size", type=float, default=9.0)
    ap.add_argument("--col-label-size", type=float, default=12.0)
    ap.add_argument("--row-label-wrap", type=int, default=20,
                    help="wrap row labels at this many characters (0 = no wrapping). "
                         "Long unwrapped labels overflow a short panel and collide.")
    ap.add_argument("--cbar-label", default=CBAR_LABEL)
    ap.add_argument("--no-stamp", action="store_true",
                    help="omit the small provenance footnote (run id + variable list)")
    ap.add_argument("--stamp-size", type=float, default=5.5)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--label-size", type=float, default=6.5, help="in-panel label text size")
    ap.add_argument("--label-pad", type=float, default=13.0,
                    help="how far labels sit from their marker, in points")
    ap.add_argument("--no-labels", action="store_true", help="markers only, no text labels")
    ap.add_argument("--show-ticks", action="store_true", help="keep lat/lon tick labels")
    ap.add_argument("--outline", default="auto", help="auto | cartopy | mask | path | none")
    args = ap.parse_args()

    rows = [(a, b) for a, b in (args.row or [])] or DEFAULT_ROWS
    cols = [(a, b) for a, b in (args.col or [])] or DEFAULT_COLS
    outline = None if args.outline.lower() == "none" else args.outline

    results_dir = Path(args.results_dir)
    summary_path = results_dir / "analog_summary.csv"
    summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame(
        columns=["location", "future_scenario", "cell_lat", "cell_lon"])
    if not summary_path.exists():
        print(f"note: {summary_path.name} not found; focal stars will be omitted")

    # provenance footnote: which variable combination produced this figure. Read from
    # analog_summary.csv, which the analysis writes with a "variables" column, so the
    # figure can never disagree with the run that made it.
    stamp = None
    if not args.no_stamp and len(summary):
        r = summary.iloc[0]
        bits = [f"run: {results_dir.name}"]
        vs = str(r.get("variables", "")).strip()
        if vs and vs.lower() != "nan":
            bits.append(f"{r.get('n_variables', len(vs.split(';')))} variables: "
                        + vs.replace(";", ", "))
        if "icv_mode" in summary.columns and pd.notna(r.get("icv_mode")):
            bits.append(f"ICV: {r['icv_mode']}")
        stamp = "\n".join(textwrap.wrap("   |   ".join(bits), 85))

    # ONE cmap + norm for every panel and the colorbar -> genuinely comparable panels
    cmap, norm = sigma_scale(args.levels, cmap=args.cmap,
                             over_color=args.over_color,
                             continuous=args.continuous)

    figsize = tuple(args.figsize) if args.figsize else figure_size(
        args.extent, len(rows), len(cols), args.fig_width, args.cbar_loc)
    print(f"figure size: {figsize[0]:.2f} x {figsize[1]:.2f} in")

    # squeeze=False keeps axes a 2-D array even for a 1x1 grid, so the loops below never
    # need special cases
    fig, axes = plt.subplots(len(rows), len(cols), figsize=figsize,
                             squeeze=False, constrained_layout=True)
    # wspace=0 closes the columns up; a little hspace keeps the rows from touching
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.015, wspace=0.0, hspace=0.02)

    mesh = None
    for i, (location, row_label) in enumerate(rows):
        for j, (scenario, col_label) in enumerate(cols):
            ax = axes[i][j]
            panel = load_panel(results_dir, location, scenario, summary)
            if panel is None:
                ax.text(0.5, 0.5, "no result", ha="center", va="center",
                        fontsize=8, color="0.4", transform=ax.transAxes)
                ax.set_xticks([]); ax.set_yticks([])
            else:
                mesh = plot_sigma_panel(panel["sigma"], panel["index"], ax,
                                        cmap=cmap, norm=norm, extent=tuple(args.extent),
                                        outline=outline, show_ticks=args.show_ticks)
                blat, blon, bsig = panel["best"]
                ax.plot(blon, blat, marker="o", ms=8, mfc="none", mec="red", mew=1.6,
                        ls="none", zorder=6)
                if panel["focal"]:
                    flat, flon = panel["focal"]
                    ax.plot(flon, flat, marker="*", ms=11, mfc="red", mec="white", mew=0.9,
                            ls="none", zorder=7)
                # labels last: positions are scored against the FINAL axis limits, and
                # label_points keeps each label clear of the other marker and label
                if not args.no_labels:
                    items = [(blon, blat, ANALOG_LABEL.format(sigma=bsig))]
                    if panel["focal"]:
                        items.append((panel["focal"][1], panel["focal"][0], FOCAL_LABEL))
                    label_points(ax, items, pad=args.label_pad, fontsize=args.label_size)

            # one label per column (top row only) and one per row (left column only)
            if i == 0:
                ax.set_title(col_label, fontsize=args.col_label_size,
                             fontweight="bold", pad=5)
            if j == 0:
                ax.set_ylabel(wrap_label(row_label, args.row_label_wrap),
                              fontsize=args.row_label_size, fontweight="bold", labelpad=6)

    if mesh is not None:
        horizontal = args.cbar_loc == "bottom"
        cbar = fig.colorbar(
            mesh, ax=axes.ravel().tolist(), extend="max", ticks=args.levels,
            orientation="horizontal" if horizontal else "vertical",
            location=args.cbar_loc,
            shrink=0.45 if horizontal else 0.72,
            aspect=38 if horizontal else 28,
            pad=0.015)
        cbar.set_label(args.cbar_label, fontsize=9)
        cbar.ax.tick_params(labelsize=8)

    if stamp:
        fig.text(0.006, 0.004, stamp, fontsize=args.stamp_size, color="0.35",
                 ha="left", va="bottom")

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()