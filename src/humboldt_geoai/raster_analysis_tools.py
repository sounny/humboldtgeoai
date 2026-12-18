"""Raster Map Algebra, Focal Statistics, Cost Path & Landscape Metrics Toolbox.

Grid-based Spatial Analyst equivalents that operate on georeferenced 2D matrices (lists of lists; null/NaN or a
`nodata` value mark missing cells) with NumPy only:
- raster_focal_statistics: Focal Statistics over circle/rectangle neighborhoods.
- raster_reclassify: Reclassify by explicit breaks, equal interval, quantiles, ranges, or lookup tables.
- calculate_least_cost_path: Cost Path via Dijkstra on a friction surface or Tobler hiking-time DEM surface.
- raster_map_algebra: Raster Calculator using the safe expression engine (no eval/exec).

Results derive only from the supplied grids. Nothing is fabricated.
"""

from __future__ import annotations

import heapq
import json
import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import LineString, mapping

from humboldt_geoai.safe_expression import evaluate_expression
from humboldt_geoai.tool_common import error_json as _err, round_or_none as _clean, validate_grid

__all__ = [
    "raster_focal_statistics",
    "raster_reclassify",
    "calculate_least_cost_path",
    "raster_map_algebra",
    "register_tools",
]

_EPS = 1e-12
_METERS_PER_KM = 1000.0
_MAX_FOCAL_RADIUS = 12
_MAX_FOCAL_WORK = 60_000_000
_CHUNK_ELEMS = 4_000_000
_MAX_MAJORITY_CLASSES = 64
_MAX_CLASSES = 256
_TOBLER_MAX_KMH = 6.0
_TOBLER_DECAY = 3.5
_TOBLER_OPTIMUM_SLOPE = 0.05
_KMH_TO_MPS = 1000.0 / 3600.0
_GEOREF_LEN = 3
_NEIGHBORS_4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
_NEIGHBORS_8 = _NEIGHBORS_4 + ((-1, -1), (-1, 1), (1, -1), (1, 1))
_FOCAL_STATS = ("mean", "median", "min", "max", "sum", "std", "range", "variety", "majority", "count")


def _load_grid(grid: Any, nodata: Optional[float]) -> np.ndarray:
    arr = validate_grid(grid)
    if nodata is not None:
        arr = np.where(np.isclose(arr, float(nodata)), np.nan, arr)
    return arr


def _grid_out(arr: np.ndarray, digits: int = 6) -> List[List[Optional[float]]]:
    rounded = np.round(arr, digits)
    return [[None if not math.isfinite(v) else float(v) for v in row] for row in rounded]


def _stats(arr: np.ndarray) -> Dict[str, Optional[float]]:
    finite = arr[np.isfinite(arr)]
    if not finite.size:
        return {"min": None, "max": None, "mean": None, "valid_cells": 0}
    return {
        "min": _clean(np.min(finite)),
        "max": _clean(np.max(finite)),
        "mean": _clean(np.mean(finite)),
        "valid_cells": int(finite.size),
    }


# ---------------------------------------------------------------------------
# raster_focal_statistics
# ---------------------------------------------------------------------------


def _footprint(radius: int, kind: str) -> List[Tuple[int, int]]:
    offsets = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if kind == "rectangle" or dy * dy + dx * dx <= radius * radius:
                offsets.append((dy, dx))
    return offsets


def _shifted(padded: np.ndarray, dy: int, dx: int, radius: int, rows: int, cols: int) -> np.ndarray:
    return padded[radius + dy : radius + dy + rows, radius + dx : radius + dx + cols]


def _focal_accumulate(arr: np.ndarray, offsets: Sequence[Tuple[int, int]], radius: int, stat: str) -> np.ndarray:
    rows, cols = arr.shape
    padded = np.pad(arr, radius, constant_values=np.nan)
    count = np.zeros(arr.shape)
    total = np.zeros(arr.shape)
    total_sq = np.zeros(arr.shape)
    lo = np.full(arr.shape, np.inf)
    hi = np.full(arr.shape, -np.inf)
    for dy, dx in offsets:
        layer = _shifted(padded, dy, dx, radius, rows, cols)
        valid = np.isfinite(layer)
        safe = np.where(valid, layer, 0.0)
        count += valid
        total += safe
        total_sq += safe * safe
        lo = np.where(valid, np.minimum(lo, layer), lo)
        hi = np.where(valid, np.maximum(hi, layer), hi)
    with np.errstate(all="ignore"):
        mean = total / count
        variance = np.maximum(total_sq / count - mean * mean, 0.0)
    results = {
        "mean": mean,
        "sum": total,
        "count": count,
        "std": np.sqrt(variance),
        "min": lo,
        "max": hi,
        "range": hi - lo,
    }
    out = results[stat].astype(float)
    return np.where(count > 0, out, np.nan)


def _focal_stack_stat(stack: np.ndarray, stat: str, classes: np.ndarray) -> np.ndarray:
    valid = np.isfinite(stack)
    any_valid = valid.any(axis=0)
    if stat == "median":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(stack, axis=0)
    if stat == "variety":
        ordered = np.sort(stack, axis=0)
        changes = (np.diff(ordered, axis=0) != 0) & np.isfinite(ordered[1:]) & np.isfinite(ordered[:-1])
        return np.where(any_valid, 1.0 + changes.sum(axis=0), np.nan)
    best_count = np.zeros(stack.shape[1:])
    best_val = np.full(stack.shape[1:], np.nan)
    for value in classes:
        hits = (stack == value).sum(axis=0)
        better = hits > best_count
        best_count = np.where(better, hits, best_count)
        best_val = np.where(better, value, best_val)
    return best_val


def _focal_chunked(arr: np.ndarray, offsets: Sequence[Tuple[int, int]], radius: int, stat: str) -> np.ndarray:
    rows, cols = arr.shape
    padded = np.pad(arr, radius, constant_values=np.nan)
    classes = np.unique(arr[np.isfinite(arr)]) if stat == "majority" else np.array([])
    band = max(1, _CHUNK_ELEMS // (len(offsets) * cols))
    out = np.full(arr.shape, np.nan)
    for start in range(0, rows, band):
        stop = min(rows, start + band)
        stack = np.stack(
            [padded[radius + dy + start : radius + dy + stop, radius + dx : radius + dx + cols] for dy, dx in offsets]
        )
        out[start:stop] = _focal_stack_stat(stack, stat, classes)
    return out


def raster_focal_statistics(
    grid: Any,
    statistic: str = "mean",
    radius_cells: int = 1,
    neighborhood: str = "circle",
    nodata: Optional[float] = None,
) -> str:
    """ArcGIS Equivalent: Spatial Analyst -> Neighborhood -> Focal Statistics.

    Computes a statistic over a moving circle or rectangle (radius in cells, center cell included).
    Statistics: mean, median, min, max, sum, std (population), range, variety (distinct values), majority
    (modal class, ties go to the smallest value), count (valid cells). Missing cells are ignored; windows with
    no valid cells return null. Edge windows are truncated at the grid boundary.
    """
    stat = (statistic or "mean").strip().lower()
    kind = (neighborhood or "circle").strip().lower()
    if stat not in _FOCAL_STATS:
        return _err(f"statistic must be one of {list(_FOCAL_STATS)}.")
    if kind not in ("circle", "rectangle"):
        return _err("neighborhood must be 'circle' or 'rectangle'.")
    radius = int(radius_cells)
    if radius < 1 or radius > _MAX_FOCAL_RADIUS:
        return _err(f"radius_cells must be between 1 and {_MAX_FOCAL_RADIUS}.")
    try:
        arr = _load_grid(grid, nodata)
    except ValueError as exc:
        return _err(str(exc))
    offsets = _footprint(radius, kind)
    if arr.size * len(offsets) > _MAX_FOCAL_WORK:
        return _err("grid size x neighborhood size is too large; reduce radius_cells or the grid.")
    if stat == "majority" and np.unique(arr[np.isfinite(arr)]).size > _MAX_MAJORITY_CLASSES:
        return _err(f"majority supports at most {_MAX_MAJORITY_CLASSES} distinct values (use on class rasters).")
    if stat in ("median", "variety", "majority"):
        result = _focal_chunked(arr, offsets, radius, stat)
    else:
        result = _focal_accumulate(arr, offsets, radius, stat)
    return json.dumps(
        {
            "operation": "raster_focal_statistics",
            "statistic": stat,
            "radius_cells": radius,
            "neighborhood": kind,
            "footprint_cells": len(offsets),
            "shape": list(arr.shape),
            "input_stats": _stats(arr),
            "result_stats": _stats(result),
            "result_grid": _grid_out(result),
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# raster_reclassify
# ---------------------------------------------------------------------------


def _breaks_for_method(arr: np.ndarray, method: str, breaks: Any, n_classes: int) -> List[float]:
    finite = arr[np.isfinite(arr)]
    if not finite.size:
        raise ValueError("Grid has no valid cells to classify.")
    if method == "breaks":
        values = sorted(float(b) for b in (breaks or []))
        if not values:
            raise ValueError("method 'breaks' requires a non-empty `breaks` list.")
        return values
    if n_classes < 2 or n_classes > _MAX_CLASSES:
        raise ValueError(f"n_classes must be between 2 and {_MAX_CLASSES}.")
    if method == "equal_interval":
        return [float(b) for b in np.linspace(finite.min(), finite.max(), n_classes + 1)[1:-1]]
    return [float(b) for b in np.quantile(finite, np.linspace(0.0, 1.0, n_classes + 1)[1:-1])]


def _reclass_ranges(arr: np.ndarray, ranges: Any) -> np.ndarray:
    if not isinstance(ranges, (list, tuple)) or not ranges:
        raise ValueError("method 'ranges' requires `ranges`: [[low, high, new_value], ...] (high may be null).")
    out = np.full(arr.shape, np.nan)
    for rule in ranges:
        if not isinstance(rule, (list, tuple)) or len(rule) != _GEOREF_LEN:
            raise ValueError("each range must be [low, high, new_value].")
        low = -np.inf if rule[0] is None else float(rule[0])
        high = np.inf if rule[1] is None else float(rule[1])
        out = np.where(np.isfinite(arr) & (arr >= low) & (arr < high) & np.isnan(out), float(rule[2]), out)
    return out


def _reclass_lookup(arr: np.ndarray, lookup: Any) -> np.ndarray:
    if not isinstance(lookup, dict) or not lookup:
        raise ValueError("method 'lookup' requires `lookup`: {\"old_value\": new_value, ...}.")
    out = np.full(arr.shape, np.nan)
    for old, new in lookup.items():
        out = np.where(np.isfinite(arr) & np.isclose(arr, float(old)), float(new), out)
    return out


def _class_table(result: np.ndarray, cell_size_m: Optional[float]) -> List[Dict[str, Any]]:
    finite = result[np.isfinite(result)]
    values, counts = np.unique(finite, return_counts=True)
    table = []
    for value, count in zip(values, counts):
        row: Dict[str, Any] = {
            "class": float(value),
            "cell_count": int(count),
            "percent": _clean(100.0 * count / finite.size, 4),
        }
        if cell_size_m:
            row["area_km2"] = _clean(count * (cell_size_m / _METERS_PER_KM) ** 2, 9)
        table.append(row)
    return table


def raster_reclassify(
    grid: Any,
    method: str = "equal_interval",
    breaks: Any = None,
    n_classes: int = 5,
    ranges: Any = None,
    lookup: Any = None,
    nodata: Optional[float] = None,
    cell_size_meters: Optional[float] = None,
) -> str:
    """ArcGIS Equivalent: Spatial Analyst -> Reclass -> Reclassify / Slice.

    Methods: 'breaks' (class k = values <= break k, last class above the final break; classes numbered 1..n),
    'equal_interval' and 'quantile' (n_classes, numbered 1..n), 'ranges' ([[low, high, new_value], ...] with
    low inclusive, high exclusive, null = unbounded), 'lookup' ({"old": new}). Returns the new grid and a
    class table with cell counts, percent, and optional area.
    """
    kind = (method or "equal_interval").strip().lower()
    if kind not in ("breaks", "equal_interval", "quantile", "ranges", "lookup"):
        return _err("method must be one of breaks, equal_interval, quantile, ranges, lookup.")
    try:
        arr = _load_grid(grid, nodata)
        used_breaks: Optional[List[float]] = None
        if kind == "ranges":
            result = _reclass_ranges(arr, ranges)
        elif kind == "lookup":
            result = _reclass_lookup(arr, lookup)
        else:
            used_breaks = _breaks_for_method(arr, kind, breaks, int(n_classes))
            result = np.where(np.isfinite(arr), np.searchsorted(used_breaks, arr, side="left") + 1.0, np.nan)
    except ValueError as exc:
        return _err(str(exc))
    return json.dumps(
        {
            "operation": "raster_reclassify",
            "method": kind,
            "breaks": [_clean(b, 6) for b in used_breaks] if used_breaks is not None else None,
            "shape": list(arr.shape),
            "unclassified_cells": int(np.sum(np.isfinite(arr) & ~np.isfinite(result))),
            "classes": _class_table(result, float(cell_size_meters) if cell_size_meters else None),
            "result_grid": _grid_out(result),
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# raster_map_algebra
# ---------------------------------------------------------------------------


def raster_map_algebra(expression: str, grids: Any, nodata: Optional[float] = None) -> str:
    """ArcGIS Equivalent: Spatial Analyst -> Map Algebra -> Raster Calculator.

    Evaluates a safe arithmetic expression cell-by-cell across named grids of identical shape, e.g.
    `(nir - red) / (nir + red)` or `where(elev > 800, 1, 0)`. Functions: abs, sqrt, exp, log, log10, log2, sin,
    cos, tan, arcsin, arccos, arctan, arctan2, radians, degrees, floor, ceil, round, minimum, maximum, clip, where,
    isnan, sign. Missing cells and non-finite results (e.g. divide by zero) become null.
    """
    if not isinstance(grids, dict) or not grids:
        return _err("`grids` must be an object mapping variable names to 2D grids.")
    try:
        arrays = {str(name): _load_grid(g, nodata) for name, g in grids.items()}
        shapes = {a.shape for a in arrays.values()}
        if len(shapes) != 1:
            raise ValueError(f"All grids must have the same shape; got {sorted(shapes)}.")
        result = evaluate_expression(expression, arrays)
    except ValueError as exc:
        return _err(str(exc))
    return json.dumps(
        {
            "operation": "raster_map_algebra",
            "expression": expression.strip(),
            "variables": sorted(arrays),
            "shape": list(result.shape),
            "result_stats": _stats(result),
            "result_grid": _grid_out(result),
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# calculate_least_cost_path
# ---------------------------------------------------------------------------


def _tobler_speed_kmh(slope: float) -> float:
    """Tobler's hiking function: walking speed (km/h) for a signed rise/run slope."""
    return _TOBLER_MAX_KMH * math.exp(-_TOBLER_DECAY * abs(slope + _TOBLER_OPTIMUM_SLOPE))


def _edge_cost(arr: np.ndarray, a: Tuple[int, int], b: Tuple[int, int], cell_m: float, mode: str) -> float:
    horiz = cell_m * math.hypot(a[0] - b[0], a[1] - b[1])
    if mode == "friction":
        return 0.5 * (float(arr[a]) + float(arr[b])) * horiz
    rise = float(arr[b]) - float(arr[a])
    surface = math.hypot(horiz, rise)
    return surface / (_tobler_speed_kmh(rise / horiz) * _KMH_TO_MPS)


def _dijkstra(
    arr: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int], cell_m: float, mode: str, diagonal: bool
) -> Tuple[float, List[Tuple[int, int]]]:
    rows, cols = arr.shape
    moves = _NEIGHBORS_8 if diagonal else _NEIGHBORS_4
    best = {start: 0.0}
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
    heap: List[Tuple[float, int, int]] = [(0.0, start[0], start[1])]
    while heap:
        cost, r, c = heapq.heappop(heap)
        if (r, c) == goal:
            break
        if cost > best.get((r, c), math.inf):
            continue
        for dr, dc in moves:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and math.isfinite(float(arr[nr, nc])):
                new_cost = cost + _edge_cost(arr, (r, c), (nr, nc), cell_m, mode)
                if new_cost < best.get((nr, nc), math.inf):
                    best[(nr, nc)] = new_cost
                    parent[(nr, nc)] = (r, c)
                    heapq.heappush(heap, (new_cost, nr, nc))
    if goal not in best:
        raise ValueError("No path exists between start and end (blocked by missing cells).")
    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
    return best[goal], path[::-1]


def _cell_xy(cell: Tuple[int, int], georef: Sequence[float]) -> List[float]:
    lon0, lat0, step = georef
    return [round(lon0 + (cell[1] + 0.5) * step, 7), round(lat0 - (cell[0] + 0.5) * step, 7)]


def _check_cell(cell: Any, shape: Tuple[int, int], label: str) -> Tuple[int, int]:
    if not isinstance(cell, (list, tuple)) or len(cell) != 2:
        raise ValueError(f"{label} must be [row, col].")
    row, col = int(cell[0]), int(cell[1])
    if not (0 <= row < shape[0] and 0 <= col < shape[1]):
        raise ValueError(f"{label} {[row, col]} is outside the grid {list(shape)}.")
    return row, col


def _path_summary(arr: np.ndarray, path: Sequence[Tuple[int, int]], cell_m: float, mode: str) -> Dict[str, Any]:
    horizontal = sum(cell_m * math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(path[:-1], path[1:]))
    summary: Dict[str, Any] = {"cell_count": len(path), "horizontal_length_m": _clean(horizontal, 3)}
    if mode == "tobler":
        rises = [float(arr[b]) - float(arr[a]) for a, b in zip(path[:-1], path[1:])]
        summary["surface_length_m"] = _clean(
            sum(
                math.hypot(cell_m * math.hypot(a[0] - b[0], a[1] - b[1]), z)
                for (a, b), z in zip(zip(path[:-1], path[1:]), rises)
            ),
            3,
        )
        summary["total_ascent_m"] = _clean(sum(z for z in rises if z > 0), 3)
        summary["total_descent_m"] = _clean(-sum(z for z in rises if z < 0), 3)
    return summary


def calculate_least_cost_path(
    cost_grid: Any,
    start: Any,
    end: Any,
    mode: str = "friction",
    cell_size_meters: float = 1.0,
    allow_diagonal: bool = True,
    nodata: Optional[float] = None,
    georeference: Optional[Sequence[float]] = None,
) -> str:
    """ArcGIS Equivalent: Spatial Analyst -> Distance -> Cost Distance / Cost Path.

    Dijkstra least-cost route between two [row, col] cells on an 8-neighbor (or 4-neighbor) lattice.
    mode 'friction': `cost_grid` holds positive per-cell friction; edge cost = mean friction x distance (m).
    mode 'tobler': `cost_grid` is an elevation grid (m); edge cost is travel time in seconds using Tobler's
    hiking function W = 6*exp(-3.5*|S + 0.05|) km/h over slope-corrected surface distance. Missing cells are
    impassable. `georeference` = [origin_lon, origin_lat, cell_size_deg] (top-left corner) adds a LineString.
    """
    kind = (mode or "friction").strip().lower()
    if kind not in ("friction", "tobler"):
        return _err("mode must be 'friction' or 'tobler'.")
    if float(cell_size_meters) <= _EPS:
        return _err("cell_size_meters must be positive.")
    if georeference is not None and (not isinstance(georeference, (list, tuple)) or len(georeference) != _GEOREF_LEN):
        return _err("georeference must be [origin_lon, origin_lat, cell_size_deg].")
    try:
        arr = _load_grid(cost_grid, nodata)
        if kind == "friction" and np.any(arr[np.isfinite(arr)] <= 0):
            raise ValueError("friction values must be positive (use null/nodata for impassable cells).")
        start_cell = _check_cell(start, arr.shape, "start")
        goal_cell = _check_cell(end, arr.shape, "end")
        if not (math.isfinite(float(arr[start_cell])) and math.isfinite(float(arr[goal_cell]))):
            raise ValueError("start and end cells must have valid values.")
        total, path = _dijkstra(arr, start_cell, goal_cell, float(cell_size_meters), kind, bool(allow_diagonal))
    except ValueError as exc:
        return _err(str(exc))

    summary: Dict[str, Any] = {
        "operation": "calculate_least_cost_path",
        "mode": kind,
        "cost_unit": "friction x meters" if kind == "friction" else "seconds",
        "total_cost": _clean(total, 4),
        "path_cells": [list(p) for p in path],
    }
    summary.update(_path_summary(arr, path, float(cell_size_meters), kind))
    if kind == "tobler":
        summary["duration_minutes"] = _clean(total / 60.0, 3)
    if georeference is None:
        return json.dumps(summary, indent=2)
    line = LineString([_cell_xy(p, georeference) for p in path]) if len(path) > 1 else None
    features = [{"type": "Feature", "geometry": mapping(line) if line else None, "properties": {"role": "path"}}]
    return json.dumps({"type": "FeatureCollection", "features": features, "properties": summary}, indent=2)


_GRID_SCHEMA = {"type": "array", "items": {"type": "array", "items": {"type": ["number", "null"]}}}


def register_tools(registry: Any) -> None:
    """Register this toolbox's tools on a ToolRegistry."""
    registry.register_tool(
        name="raster_focal_statistics",
        description="Moving-window (circle/rectangle) focal statistics: mean, median, min, max, sum, std, range, "
        "variety, majority, count",
        parameters={
            "type": "object",
            "properties": {
                "grid": _GRID_SCHEMA,
                "statistic": {"type": "string", "enum": list(_FOCAL_STATS), "default": "mean"},
                "radius_cells": {"type": "integer", "default": 1, "description": "Neighborhood radius in cells (1-12)"},
                "neighborhood": {"type": "string", "enum": ["circle", "rectangle"], "default": "circle"},
                "nodata": {"type": "number", "description": "Value to treat as missing"},
            },
            "required": ["grid"],
        },
        handler=lambda args: raster_focal_statistics(
            args.get("grid"),
            str(args.get("statistic", "mean")),
            int(args.get("radius_cells", 1)),
            str(args.get("neighborhood", "circle")),
            float(args["nodata"]) if args.get("nodata") is not None else None,
        ),
    )
    registry.register_tool(
        name="raster_reclassify",
        description="Reclassify a raster by explicit breaks, equal interval, quantiles, value ranges, or lookup table "
        "with class counts and areas",
        parameters={
            "type": "object",
            "properties": {
                "grid": _GRID_SCHEMA,
                "method": {
                    "type": "string",
                    "enum": ["breaks", "equal_interval", "quantile", "ranges", "lookup"],
                    "default": "equal_interval",
                },
                "breaks": {"type": "array", "items": {"type": "number"}, "description": "Upper class edges"},
                "n_classes": {"type": "integer", "default": 5},
                "ranges": {
                    "type": "array",
                    "description": "[[low, high, new_value], ...] (low inclusive, high exclusive)",
                },
                "lookup": {"type": "object", "description": "{\"old_value\": new_value}"},
                "nodata": {"type": "number"},
                "cell_size_meters": {"type": "number", "description": "Optional cell size to report class areas"},
            },
            "required": ["grid"],
        },
        handler=lambda args: raster_reclassify(
            args.get("grid"),
            str(args.get("method", "equal_interval")),
            args.get("breaks"),
            int(args.get("n_classes", 5)),
            args.get("ranges"),
            args.get("lookup"),
            float(args["nodata"]) if args.get("nodata") is not None else None,
            float(args["cell_size_meters"]) if args.get("cell_size_meters") is not None else None,
        ),
    )
    registry.register_tool(
        name="calculate_least_cost_path",
        description="Dijkstra least-cost path across a friction surface or Tobler hiking-time DEM between two cells",
        parameters={
            "type": "object",
            "properties": {
                "cost_grid": _GRID_SCHEMA,
                "start": {"type": "array", "items": {"type": "integer"}, "description": "[row, col]"},
                "end": {"type": "array", "items": {"type": "integer"}, "description": "[row, col]"},
                "mode": {"type": "string", "enum": ["friction", "tobler"], "default": "friction"},
                "cell_size_meters": {"type": "number", "default": 1.0},
                "allow_diagonal": {"type": "boolean", "default": True},
                "nodata": {"type": "number"},
                "georeference": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "[origin_lon, origin_lat, cell_size_deg] (top-left) to also return a LineString",
                },
            },
            "required": ["cost_grid", "start", "end"],
        },
        handler=lambda args: calculate_least_cost_path(
            args.get("cost_grid"),
            args.get("start"),
            args.get("end"),
            str(args.get("mode", "friction")),
            float(args.get("cell_size_meters", 1.0)),
            bool(args.get("allow_diagonal", True)),
            float(args["nodata"]) if args.get("nodata") is not None else None,
            args.get("georeference"),
        ),
    )
    registry.register_tool(
        name="raster_map_algebra",
        description="Raster Calculator: evaluate a safe arithmetic expression cell-by-cell across named grids",
        parameters={
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "e.g. '(nir - red) / (nir + red)'"},
                "grids": {"type": "object", "description": "Map of variable name to 2D grid (identical shapes)"},
                "nodata": {"type": "number"},
            },
            "required": ["expression", "grids"],
        },
        handler=lambda args: raster_map_algebra(
            str(args.get("expression", "")),
            args.get("grids"),
            float(args["nodata"]) if args.get("nodata") is not None else None,
        ),
    )
