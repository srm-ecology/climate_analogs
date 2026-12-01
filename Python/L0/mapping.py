"""Plot helpers for sigma dissimilarity maps (matplotlib only; no cartopy needed)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import (LinearSegmentedColormap, ListedColormap,
                               BoundaryNorm, Normalize)


def to_grid(values, index):
    """
    Turn a flat array (one value per cell) plus its (lat, lon) MultiIndex into a 2-D
    array. Returns (lat, lon, grid) with grid[i, j] = value at lat[i], lon[j].
    Cells absent from the index (ocean) become NaN.
    """
    s = pd.Series(np.asarray(values, float), index=index)
    grid = s.unstack("lon").sort_index().sort_index(axis=1)   # rows = lat, cols = lon
    return grid.index.values, grid.columns.values, grid.values


# --------------------------------------------------------------------------
# Background outlines
# --------------------------------------------------------------------------
def _draw_geom(ax, geom, min_area=0, **kw):
    """
    Draw any shapely geometry (polygon, line, or multi-part) as plain lines on ax.
    min_area : polygons smaller than this (in square degrees) are skipped, which removes
               the clutter of tiny islands on a world map.
    """
    if hasattr(geom, "geoms"):                       # Multi* / GeometryCollection
        for g in geom.geoms:
            _draw_geom(ax, g, min_area=min_area, **kw)
    elif hasattr(geom, "exterior"):                  # Polygon: outer ring + holes
        if geom.area < min_area:
            return
        ax.plot(*geom.exterior.xy, **kw)
        for ring in geom.interiors:
            ax.plot(*ring.xy, **kw)
    else:                                            # LineString
        ax.plot(*geom.xy, **kw)


def add_outline(ax, outline="auto", lon=None, lat=None, grid=None, resolution="50m",
                states=True, color="black", lw=0.8, halo=True, min_area=0):
    """
    Draw a background outline on a plain lon/lat matplotlib axis (-180..180 longitudes).

    outline : "auto"     -> try Natural Earth via cartopy, fall back to "mask"
              "cartopy"  -> Natural Earth country outlines (+ state/province lines)
              "mask"     -> outline of the land cells themselves (no extra libraries)
              path       -> any vector file geopandas can read (.shp, .geojson, ...)
              None       -> nothing
    """
    if outline is None:
        return
    # white stroke behind the line keeps it visible over dark AND light cells
    fx = [pe.withStroke(linewidth=lw + 1.6, foreground="white", alpha=0.8)] if halo else []
    if outline in ("auto", "cartopy"):
        try:
            from cartopy.io import shapereader
            layers = [("admin_0_countries", 1.0)]
            if states:
                layers.append(("admin_1_states_provinces_lines", 0.6))
            for name, scale in layers:
                path = shapereader.natural_earth(resolution=resolution, category="cultural", name=name)
                for geom in shapereader.Reader(path).geometries():
                    _draw_geom(ax, geom, min_area=min_area, color=color, lw=lw * scale,
                               zorder=3, path_effects=fx)
            return
        except Exception as err:                     # ImportError, or no internet to download
            if outline == "cartopy":
                raise
            print(f"cartopy outline unavailable ({type(err).__name__}); using land-mask outline")
            outline = "mask"
    if outline == "mask":
        cs = ax.contour(lon, lat, np.isfinite(grid).astype(float), levels=[0.5],
                        colors=color, linewidths=lw, zorder=3)
        cs.set_path_effects(fx)
        return
    import geopandas as gpd                          # outline is a file path
    gpd.read_file(outline).boundary.plot(ax=ax, color=color, linewidth=lw, zorder=3,
                                         path_effects=fx)


def plot_sigma_map(values, index, title="", vmax=4.0, focal=None, extent=None,
                   lon180=True, outline="auto", alpha=0.8, cmap="mahony", label="Dissimilarity of best analog (σ)",
                   ax=None, levels=None, over_color=None):
    """
    values : (n,) array, one value per cell
    index  : (lat, lon) MultiIndex in the same order as values (e.g. A.index)
    vmax   : colour scale tops out here; larger values get the 'over' colour
    focal  : optional (lat, lon) to mark with a star (lon in the dataset's convention)
    extent : optional (lon_min, lon_max, lat_min, lat_max) to zoom, in plotted coordinates
    lon180 : convert 0-360 longitudes to -180..180 for plotting
    alpha  : transparency of the coloured cells (1 = opaque); lower lets the outline show through
    outline: background outline; see add_outline ("auto", "cartopy", "mask", a file path, None)
    cmap   : "mahony" = light gray -> black as in the paper, or any matplotlib name
             (e.g. "viridis_r")
    levels : optional class boundaries, e.g. [0, 1, 2, 3, 4], to draw flat colour classes
             instead of a continuous scale (easier to read off a map). Overrides vmax.
    over_color : colour for values above the top of the scale (default: the top colour).
             A neutral "lightgray" makes the few close analogs stand out.
    Outline detail adapts to the view: a world-scale map gets thin country lines only (no
    halo, no tiny islands); zooming in (extent narrower than 100 degrees of longitude)
    adds state/province lines and small islands.
    """
    # +inf sigma means "too far for the chi conversion" (distance > ~38), i.e. off the
    # scale. pcolormesh treats inf as missing and leaves it blank, so swap it for a large
    # finite number, which gets the 'over' colour. NaN stays NaN (truly missing).
    values = np.where(np.isposinf(values), 1e6, values)
    lat, lon, grid = to_grid(values, index)
    if lon180:
        lon = ((lon + 180) % 360) - 180
        order = np.argsort(lon)
        lon, grid = lon[order], grid[:, order]
        if focal is not None:
            focal = (focal[0], ((focal[1] + 180) % 360) - 180)

    if cmap == "mahony":
        cmap = LinearSegmentedColormap.from_list("mahony", ["lightgray", "black"])
    else:
        cmap = plt.get_cmap(cmap).copy()

    if levels is not None:
        # flat colour classes: sample the colormap once per class interval
        n_classes = len(levels) - 1
        cmap = ListedColormap(cmap(np.linspace(0, 1, n_classes)))
        scale = dict(norm=BoundaryNorm(levels, n_classes))        # replaces vmin/vmax
        cbar_kw = dict(ticks=levels)
    else:
        scale = dict(vmin=0, vmax=vmax)
        cbar_kw = {}
    cmap.set_over(over_color if over_color else cmap(1.0))        # values above the scale

    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5))
    mesh = ax.pcolormesh(lon, lat, grid, cmap=cmap, shading="nearest", alpha=alpha, **scale)
    plt.colorbar(mesh, ax=ax, extend="max", label=label, shrink=0.8, **cbar_kw)

    zoomed = extent is not None and (extent[1] - extent[0]) < 100
    add_outline(ax, outline, lon=lon, lat=lat, grid=grid, states=zoomed,
                lw=0.8 if zoomed else 0.4, halo=zoomed, min_area=0 if zoomed else 3.0)
    if focal is not None:
        ax.plot(focal[1], focal[0], marker="*", ms=14, mfc="red", mec="white", ls="none")
    if extent is not None:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title)
    return ax

# --------------------------------------------------------------------------
# Multi-panel figures (3x3 grids of maps sharing one colour scale)
# --------------------------------------------------------------------------
def sigma_scale(levels=(0, 1, 2, 3, 4), cmap="viridis_r", over_color="lightgray",
                continuous=False):
    """
    Build the ONE colormap + norm that every panel of a multi-panel figure shares.

    Why this is a separate function: a shared colour scale is only meaningful if every
    panel and the colorbar are built from the *same* cmap/norm objects. Making them once
    here and passing them in removes any chance of panels disagreeing.

    levels : class boundaries, e.g. (0, 1, 2, 3, 4) -> four flat classes 0-1, 1-2, 2-3,
             3-4. With continuous=True only the first and last are used, as the ends of
             a smooth scale, and the rest still serve as the colorbar ticks -- so a
             continuous figure and a classed one stay directly comparable.

    Flat classes make it easy to read a value off the map ("this is between 2 and 3").
    A continuous scale shows gradients and regional structure that classes hide, at the
    cost of not being able to name a value precisely. Neither is better; it depends on
    whether the figure is for reading numbers or for seeing pattern.

    Returns (cmap, norm).
    """
    levels = list(levels)
    base = plt.get_cmap(cmap)
    if continuous:
        out = base.copy()
        out.set_over(over_color)
        return out, Normalize(vmin=levels[0], vmax=levels[-1])
    n_classes = len(levels) - 1
    out = ListedColormap(base(np.linspace(0, 1, n_classes)))
    out.set_over(over_color)                      # cells beyond the top class
    return out, BoundaryNorm(levels, n_classes)


def plot_sigma_panel(values, index, ax, cmap, norm, extent=(-180, 180, -58, 84),
                     lon180=True, outline="auto", alpha=0.95, show_ticks=False):
    """
    Draw ONE panel of a multi-panel sigma figure: just the map, no colorbar, no title,
    no axis labels. The caller adds those once for the whole figure.

    Returns the QuadMesh, which the caller hands to fig.colorbar() for the shared bar.
    """
    values = np.where(np.isposinf(values), 1e6, values)   # off-scale -> gets the 'over' colour
    lat, lon, grid = to_grid(values, index)
    if lon180:
        lon = ((lon + 180) % 360) - 180
        order = np.argsort(lon)
        lon, grid = lon[order], grid[:, order]

    mesh = ax.pcolormesh(lon, lat, grid, cmap=cmap, norm=norm,
                         shading="nearest", alpha=alpha)

    zoomed = extent is not None and (extent[1] - extent[0]) < 100
    add_outline(ax, outline, lon=lon, lat=lat, grid=grid, states=zoomed,
                lw=0.7 if zoomed else 0.35, halo=zoomed, min_area=0 if zoomed else 3.0)
    if extent is not None:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    if not show_ticks:
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.tick_params(labelsize=6)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
    return mesh


# 8 compass directions to try when placing a label, as (dx, dy) unit-ish vectors
_LABEL_DIRECTIONS = [(1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1)]


def label_point(ax, x, y, text, avoid=(), pad=13, fontsize=6.5, color="black",
                boxcolor="white", boxalpha=0.75, lw=0.5):
    """
    Put a small label near (x, y) but *offset* from it, so the marker underneath stays
    visible, with a thin leader line back to the marker.

    How the "repulsion" works (no extra packages needed):
      1. try the 8 offset directions above, each `pad` points from the marker;
      2. score each one: it must keep the whole text box inside the axes, and it should
         sit as far as possible from the other markers/labels listed in `avoid`;
      3. keep the best-scoring direction.
    Everything is scored in display (pixel) space, which is the only space where
    "does this text overlap that marker" is a meaningful question.

    avoid : iterable of (x, y) in DATA coordinates - other things not to cover
            (e.g. the focal star when labelling the best analog, and vice versa).
    Returns (annotation, centre_xy) where centre_xy is the centre of the placed text box
    in data coordinates - feed it into a later call's `avoid` to stop labels stacking up.
    """
    px, py = ax.transData.transform((x, y))
    axbox = ax.get_window_extent()
    avoid_px = [ax.transData.transform(p) for p in avoid]
    scale = ax.figure.dpi / 72.0                       # points -> pixels
    # rough text box in pixels; exact extents need a renderer and are not worth the trouble
    w = 0.58 * fontsize * len(text) * scale
    h = 1.35 * fontsize * scale

    best, best_score = _LABEL_DIRECTIONS[0], -np.inf
    for dx, dy in _LABEL_DIRECTIONS:
        n = np.hypot(dx, dy)
        ox, oy = pad * dx / n * scale, pad * dy / n * scale
        # box corner nearest the marker is at the offset point; grow away from the marker
        x0 = px + ox - (w if dx < 0 else 0) - (w / 2 if dx == 0 else 0)
        y0 = py + oy - (h if dy < 0 else 0) - (h / 2 if dy == 0 else 0)
        inside = (x0 >= axbox.x0 and x0 + w <= axbox.x1
                  and y0 >= axbox.y0 and y0 + h <= axbox.y1)
        cx, cy = x0 + w / 2, y0 + h / 2
        clearance = min([np.hypot(cx - ax_, cy - ay_) for ax_, ay_ in avoid_px], default=1e4)
        score = clearance + (1e4 if inside else 0)     # staying inside the axes dominates
        if score > best_score:
            best, best_score = (dx, dy), score

    dx, dy = best
    n = np.hypot(dx, dy)
    ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
    va = "bottom" if dy > 0 else ("top" if dy < 0 else "center")
    # centre of the text box, back in data coordinates, so the next label can avoid the
    # whole box rather than just the end the leader line attaches to
    ox, oy = pad * dx / n * scale, pad * dy / n * scale
    x0 = px + ox - (w if dx < 0 else 0) - (w / 2 if dx == 0 else 0)
    y0 = py + oy - (h if dy < 0 else 0) - (h / 2 if dy == 0 else 0)
    anchor = tuple(ax.transData.inverted().transform((x0 + w / 2, y0 + h / 2)))
    ann = ax.annotate(
        text, xy=(x, y), xycoords="data",
        xytext=(pad * dx / n, pad * dy / n), textcoords="offset points",
        ha=ha, va=va, fontsize=fontsize, color=color, zorder=8,
        bbox=dict(boxstyle="round,pad=0.18", fc=boxcolor, ec="none", alpha=boxalpha),
        arrowprops=dict(arrowstyle="-", lw=lw, color=color, shrinkA=0, shrinkB=1.5),
    )
    return ann, anchor


def label_points(ax, points, **kw):
    """
    Place several labels on one panel without them colliding with each other.

    points : list of (x, y, text) in data coordinates.

    Each label is pushed away from (a) every marker on the panel and (b) every label
    already placed. Labels are placed in the order given, so put the most important one
    first - it gets first pick of the 8 offset directions.
    """
    markers = [(x, y) for x, y, _ in points]
    placed, out = [], []
    for x, y, text in points:
        others = [p for p in markers if p != (x, y)]
        ann, anchor = label_point(ax, x, y, text, avoid=others + placed, **kw)
        placed.append(anchor)
        out.append(ann)
    return out