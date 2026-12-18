"""Landscape Ecology Metrics Toolbox (FRAGSTATS-style patch analysis).

- calculate_landscape_metrics: patch delineation plus landscape/class metrics (NP, PD, LPI, TE, ED, MPS, Shannon and
  Simpson diversity, contagion, mean shape index) for a classified raster grid.

Results derive only from the supplied class grid. Nothing is fabricated.
"""

from __future__ import annotations

import json
import math
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from humboldt_geoai.tool_common import error_json as _err, round_or_none as _clean, validate_grid

__all__ = ["calculate_landscape_metrics", "register_tools"]

_EPS = 1e-12
_SQ_METERS_PER_HECTARE = 10_000.0
_HECTARES_PER_100HA = 100.0
_TOP_PATCHES = 20
_VALID_CONNECTIVITY = (4, 8)
_EIGHT_CONNECTED = 8
_NEIGHBORS_4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
_NEIGHBORS_8 = _NEIGHBORS_4 + ((-1, -1), (-1, 1), (1, -1), (1, 1))


def _load_grid(grid: Any, nodata: Optional[float]) -> np.ndarray:
    arr = validate_grid(grid)
    if nodata is not None:
        arr = np.where(np.isclose(arr, float(nodata)), np.nan, arr)
    return arr


def _label_patches(arr: np.ndarray, moves: Sequence[Tuple[int, int]]) -> Tuple[np.ndarray, int]:
    rows, cols = arr.shape
    labels = np.zeros(arr.shape, dtype=int)
    count = 0
    for r0 in range(rows):
        for c0 in range(cols):
            if labels[r0, c0] or not math.isfinite(float(arr[r0, c0])):
                continue
            count += 1
            labels[r0, c0] = count
            queue = deque([(r0, c0)])
            while queue:
                r, c = queue.popleft()
                for dr, dc in moves:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and not labels[nr, nc] and arr[nr, nc] == arr[r0, c0]:
                        labels[nr, nc] = count
                        queue.append((nr, nc))
    return labels, count


def _side_edges(arr: np.ndarray, count_boundary: bool) -> Tuple[Dict[Tuple[float, float], int], Dict[float, int], int]:
    """Count orthogonal cell-side adjacencies.

    Returns (pair counts, per-class exposed sides, unique exposed sides). Class-class edges add to both classes
    but once to the unique total; landscape-boundary sides (only when requested) add to the owning class once.
    """
    pairs: Dict[Tuple[float, float], int] = {}
    class_edges: Dict[float, int] = {}
    unique_edges = 0
    rows, cols = arr.shape
    for r in range(rows):
        for c in range(cols):
            a = float(arr[r, c])
            if not math.isfinite(a):
                continue
            for dr, dc in ((0, 1), (1, 0)):
                nr, nc = r + dr, c + dc
                inside = nr < rows and nc < cols
                b = float(arr[nr, nc]) if inside else math.nan
                if inside and math.isfinite(b):
                    pairs[(a, b)] = pairs.get((a, b), 0) + 1
                    pairs[(b, a)] = pairs.get((b, a), 0) + 1
                    if a != b:
                        class_edges[a] = class_edges.get(a, 0) + 1
                        class_edges[b] = class_edges.get(b, 0) + 1
                        unique_edges += 1
                elif count_boundary:
                    class_edges[a] = class_edges.get(a, 0) + 1
                    unique_edges += 1
    return pairs, class_edges, unique_edges


def _patch_perimeters(arr: np.ndarray, labels: np.ndarray, count: int) -> np.ndarray:
    """Return per-patch exposed side counts (including landscape boundary and nodata sides)."""
    rows, cols = arr.shape
    padded = np.pad(labels, 1, constant_values=0)
    perimeter = np.zeros(count + 1, dtype=int)
    for dr, dc in _NEIGHBORS_4:
        neighbor = padded[1 + dr : 1 + dr + rows, 1 + dc : 1 + dc + cols]
        exposed = (labels > 0) & (neighbor != labels)
        perimeter += np.bincount(labels[exposed], minlength=count + 1)
    return perimeter


def _diversity(proportions: np.ndarray) -> Dict[str, Optional[float]]:
    shdi = float(-np.sum(proportions * np.log(proportions)))
    classes = proportions.size
    return {
        "shannon_diversity_shdi": _clean(shdi),
        "shannon_evenness_shei": _clean(shdi / math.log(classes)) if classes > 1 else None,
        "simpson_diversity_1_minus_d": _clean(1.0 - float(np.sum(proportions**2))),
    }


def _contagion(pairs: Dict[Tuple[float, float], int], classes: Sequence[float], props: Dict[float, float]) -> Any:
    if len(classes) < 2:
        return None
    total = 0.0
    for i in classes:
        row_sum = sum(pairs.get((i, k), 0) for k in classes)
        for k in classes:
            g = pairs.get((i, k), 0)
            if g and row_sum:
                p_ik = props[i] * g / row_sum
                total += p_ik * math.log(p_ik)
    return _clean((1.0 + total / (2.0 * math.log(len(classes)))) * 100.0, 4)


def _class_rows(
    patch_value: np.ndarray, areas_ha: np.ndarray, perims_m: np.ndarray, ctx: Dict[str, Any]
) -> List[Dict[str, Any]]:
    rows = []
    for value in ctx["classes"]:
        ids = np.nonzero(patch_value == value)[0]
        class_area = float(areas_ha[ids].sum())
        shapes = 0.25 * perims_m[ids] / np.sqrt(areas_ha[ids] * _SQ_METERS_PER_HECTARE)
        rows.append(
            {
                "class": value,
                "class_area_ca_ha": _clean(class_area, 6),
                "percent_of_landscape_pland": _clean(100.0 * class_area / ctx["total_ha"], 4),
                "patch_count_np": int(ids.size),
                "patch_density_pd_per_100ha": _clean(ids.size / ctx["total_ha"] * _HECTARES_PER_100HA, 6),
                "largest_patch_index_lpi": _clean(100.0 * float(areas_ha[ids].max()) / ctx["total_ha"], 4),
                "mean_patch_size_mps_ha": _clean(class_area / ids.size, 6),
                "total_edge_te_m": _clean(ctx["class_edges"].get(value, 0) * ctx["cell_m"], 3),
                "mean_shape_index_msi": _clean(float(np.mean(shapes)), 6),
            }
        )
    return rows


def calculate_landscape_metrics(
    grid: Any,
    cell_size_meters: float,
    nodata: Optional[float] = None,
    connectivity: int = 8,
    count_boundary_edges: bool = False,
    return_patch_labels: bool = False,
) -> str:
    """ArcGIS Equivalent: FRAGSTATS / Landscape Ecology Toolbox (patch analysis of a classified raster).

    Delineates patches (4- or 8-neighbor connectivity) and reports landscape metrics: NP, PD (per 100 ha),
    LPI (%), TE (m), ED (m/ha), MPS (ha), Shannon diversity/evenness, Simpson diversity, and CONTAG (%, orthogonal
    double-count adjacency), plus per-class CA, PLAND, NP, PD, LPI, TE, MPS, and mean shape index (0.25*P/sqrt(A)).
    Edge metrics exclude the landscape boundary unless `count_boundary_edges` is true. Patch perimeters always
    include boundary and nodata sides.
    """
    if float(cell_size_meters) <= _EPS:
        return _err("cell_size_meters must be positive.")
    if int(connectivity) not in (4, 8):
        return _err("connectivity must be 4 or 8.")
    try:
        arr = _load_grid(grid, nodata)
    except ValueError as exc:
        return _err(str(exc))
    valid = np.isfinite(arr)
    if not valid.any():
        return _err("Grid has no valid cells.")
    cell_m = float(cell_size_meters)
    cell_ha = cell_m * cell_m / _SQ_METERS_PER_HECTARE
    moves = _NEIGHBORS_8 if int(connectivity) == _EIGHT_CONNECTED else _NEIGHBORS_4
    labels, count = _label_patches(arr, moves)
    areas_ha = np.bincount(labels.ravel(), minlength=count + 1).astype(float) * cell_ha
    perims_m = _patch_perimeters(arr, labels, count).astype(float) * cell_m
    pairs, class_edges, unique_edges = _side_edges(arr, bool(count_boundary_edges))

    classes = sorted(float(v) for v in np.unique(arr[valid]))
    total_ha = float(valid.sum()) * cell_ha
    props = {v: float(np.sum(arr == v)) * cell_ha / total_ha for v in classes}
    total_edge_m = unique_edges * cell_m
    landscape: Dict[str, Any] = {
        "total_area_ha": _clean(total_ha, 6),
        "patch_count_np": count,
        "patch_density_pd_per_100ha": _clean(count / total_ha * _HECTARES_PER_100HA, 6),
        "largest_patch_index_lpi": _clean(100.0 * float(areas_ha[1:].max()) / total_ha, 4),
        "total_edge_te_m": _clean(total_edge_m, 3),
        "edge_density_ed_m_per_ha": _clean(total_edge_m / total_ha, 6),
        "mean_patch_size_mps_ha": _clean(total_ha / count, 6),
        "class_count": len(classes),
        "contagion_contag_percent": _contagion(pairs, classes, props),
    }
    landscape.update(_diversity(np.array([props[v] for v in classes])))
    patch_value = np.full(count + 1, np.nan)
    patch_value[labels[valid]] = arr[valid]
    ctx = {"classes": classes, "total_ha": total_ha, "class_edges": class_edges, "cell_m": cell_m}
    top = sorted(range(1, count + 1), key=lambda i: -areas_ha[i])[:_TOP_PATCHES]
    result: Dict[str, Any] = {
        "operation": "calculate_landscape_metrics",
        "connectivity": int(connectivity),
        "cell_size_meters": cell_m,
        "shape": list(arr.shape),
        "landscape": landscape,
        "classes": _class_rows(patch_value, areas_ha, perims_m, ctx),
        "largest_patches": [
            {
                "patch_id": int(i),
                "class": float(patch_value[i]),
                "area_ha": _clean(areas_ha[i], 6),
                "perimeter_m": _clean(perims_m[i], 3),
            }
            for i in top
        ],
    }
    if return_patch_labels:
        result["patch_label_grid"] = np.where(valid, labels, 0).tolist()
    return json.dumps(result, indent=2)

_GRID_SCHEMA = {"type": "array", "items": {"type": "array", "items": {"type": ["number", "null"]}}}


def register_tools(registry: Any) -> None:
    """Register this toolbox's tools on a ToolRegistry."""
    registry.register_tool(
        name="calculate_landscape_metrics",
        description="FRAGSTATS-style patch, edge, diversity (Shannon/Simpson), and contagion metrics for a classified "
        "raster",
        parameters={
            "type": "object",
            "properties": {
                "grid": _GRID_SCHEMA,
                "cell_size_meters": {"type": "number"},
                "nodata": {"type": "number"},
                "connectivity": {"type": "integer", "enum": [4, 8], "default": 8},
                "count_boundary_edges": {"type": "boolean", "default": False},
                "return_patch_labels": {"type": "boolean", "default": False},
            },
            "required": ["grid", "cell_size_meters"],
        },
        handler=lambda args: calculate_landscape_metrics(
            args.get("grid"),
            float(args.get("cell_size_meters", 0.0)),
            float(args["nodata"]) if args.get("nodata") is not None else None,
            int(args.get("connectivity", 8)),
            bool(args.get("count_boundary_edges", False)),
            bool(args.get("return_patch_labels", False)),
        ),
    )
