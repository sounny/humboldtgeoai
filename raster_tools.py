"""Raster grid tools: convolution, terrain, zonal statistics, lidar.

Implements grid-based capabilities taught in *Geospatial Supervised
Learning using R* (Maxwell, Farhadpour, and Solouki,
https://www.wvview.org/gslr/index.html): convolution filters and land
surface parameters from a digital terrain model (Chapter 2), lidar
point-cloud grid metrics (Chapter 5), and per-object summary statistics
in the spirit of geographic object-based image analysis (Chapter 7).
Grids are supplied as CSV text, one row of cells per line, and outputs
are markdown tables, matching the other Humboldt tools.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

from validation import format_invalid_notes

_KERNELS = {
    "mean": [
        [1.0 / 9, 1.0 / 9, 1.0 / 9],
        [1.0 / 9, 1.0 / 9, 1.0 / 9],
        [1.0 / 9, 1.0 / 9, 1.0 / 9],
    ],
    "sharpen": [
        [0.0, -1.0, 0.0],
        [-1.0, 5.0, -1.0],
        [0.0, -1.0, 0.0],
    ],
    "laplacian": [
        [0.0, 1.0, 0.0],
        [1.0, -4.0, 1.0],
        [0.0, 1.0, 0.0],
    ],
    "sobel_x": [
        [-1.0, 0.0, 1.0],
        [-2.0, 0.0, 2.0],
        [-1.0, 0.0, 1.0],
    ],
    "sobel_y": [
        [-1.0, -2.0, -1.0],
        [0.0, 0.0, 0.0],
        [1.0, 2.0, 1.0],
    ],
}

_DIRECTIONS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
_MAX_LIDAR_CELLS = 100
_PERCENTILE_95 = 0.95


def _parse_grid(
    text: str,
) -> Tuple[List[List[float]], List[Tuple[str, str]]]:
    grid: List[List[float]] = []
    invalid: List[Tuple[str, str]] = []
    width = 0
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        cells = [cell for cell in stripped.replace(",", " ").split() if cell]
        try:
            row = [float(cell) for cell in cells]
        except ValueError:
            invalid.append((stripped, "Non-numeric grid cell"))
            continue
        if width == 0:
            width = len(row)
        if len(row) != width:
            invalid.append((stripped, "Ragged grid row"))
            continue
        grid.append(row)
    return grid, invalid


def apply_convolution(grid_text: str, kernel: str = "mean") -> str:
    """Apply a 3x3 convolution filter to a numeric grid.

    Input format: CSV or whitespace-delimited grid text, one row of
    cells per line. ``kernel`` is one of ``mean``, ``sharpen``,
    ``laplacian``, ``sobel_x``, or ``sobel_y``. Following the spatial
    enhancement workflow of Chapter 2 of *Geospatial Supervised
    Learning using R*, only cells with a complete 3x3 neighborhood are
    computed, so the output grid is one cell smaller on each side.
    """
    grid, invalid = _parse_grid(grid_text)
    weights = _KERNELS.get(kernel.lower())
    if weights is None:
        return f"Unknown kernel '{kernel}'. Choose from: {', '.join(_KERNELS)}."
    if len(grid) < 2 + 1 or len(grid[0]) < 2 + 1:
        return "Convolution needs a grid of at least 3x3 cells."
    output: List[List[float]] = []
    for r in range(1, len(grid) - 1):
        row_out: List[float] = []
        for c in range(1, len(grid[0]) - 1):
            total = 0.0
            for dr in range(-1, 2):
                for dc in range(-1, 2):
                    total += weights[dr + 1][dc + 1] * grid[r + dr][c + dc]
            row_out.append(total)
        output.append(row_out)
    width = len(output[0])
    lines = ["| " + " | ".join(f"c{i + 1}" for i in range(width)) + " |"]
    lines.append("| --- |" * 1 + " --- |" * (width - 1))
    for row in output:
        lines.append("| " + " | ".join(f"{value:.4f}" for value in row) + " |")
    return "\n".join(lines) + format_invalid_notes(invalid)


def terrain_parameters(grid_text: str, cellsize: float = 30.0) -> str:
    """Derive slope and aspect summaries from an elevation grid.

    Input format: CSV or whitespace-delimited grid text of elevations
    (first row is the northern edge), with ``cellsize`` the ground size
    of one cell. Slope and aspect are computed for every interior cell
    with Horn's method, the standard land surface parameter workflow of
    Chapter 2 of *Geospatial Supervised Learning using R*. Aspect is
    the compass bearing of steepest descent; cells with zero slope are
    counted as flat.
    """
    grid, invalid = _parse_grid(grid_text)
    if len(grid) < 2 + 1 or len(grid[0]) < 2 + 1:
        return "Terrain parameters need a grid of at least 3x3 cells."
    slopes: List[float] = []
    direction_counts: Dict[str, int] = {name: 0 for name in _DIRECTIONS}
    flat = 0
    for r in range(1, len(grid) - 1):
        for c in range(1, len(grid[0]) - 1):
            slope, aspect = _slope_aspect(grid, r, c, cellsize)
            slopes.append(slope)
            if slope == 0:
                flat += 1
            else:
                direction_counts[_octant(aspect)] += 1
    lines = ["| Statistic | Value |", "| --- | --- |"]
    lines.append(f"| Cells evaluated | {len(slopes)} |")
    lines.append(f"| Slope min (degrees) | {min(slopes):.2f} |")
    lines.append(f"| Slope mean (degrees) | {sum(slopes) / len(slopes):.2f} |")
    lines.append(f"| Slope max (degrees) | {max(slopes):.2f} |")
    lines.append(f"| Flat cells | {flat} |")
    lines.append("")
    lines.append("| Aspect | Cells |")
    lines.append("| --- | --- |")
    for name in _DIRECTIONS:
        lines.append(f"| {name} | {direction_counts[name]} |")
    lines.append(f"| Flat | {flat} |")
    return "\n".join(lines) + format_invalid_notes(invalid)


def _slope_aspect(
    grid: List[List[float]], r: int, c: int, cellsize: float
) -> Tuple[float, float]:
    dzdx = (
        (grid[r - 1][c + 1] + 2 * grid[r][c + 1] + grid[r + 1][c + 1])
        - (grid[r - 1][c - 1] + 2 * grid[r][c - 1] + grid[r + 1][c - 1])
    ) / (8 * cellsize)
    dzdy_south = (
        (grid[r + 1][c - 1] + 2 * grid[r + 1][c] + grid[r + 1][c + 1])
        - (grid[r - 1][c - 1] + 2 * grid[r - 1][c] + grid[r - 1][c + 1])
    ) / (8 * cellsize)
    slope = math.degrees(math.atan(math.hypot(dzdx, dzdy_south)))
    downhill_east = -dzdx
    downhill_north = dzdy_south
    aspect = (
        math.degrees(math.atan2(downhill_east, downhill_north)) + 360
    ) % 360
    return slope, aspect


def _octant(aspect: float) -> str:
    index = int((aspect + 22.5) // 45) % len(_DIRECTIONS)
    return _DIRECTIONS[index]


def zonal_statistics(values_text: str, zones_text: str) -> str:
    """Summarize a value grid within each zone of a segment grid.

    Input format: two grids of identical shape as CSV or
    whitespace-delimited text. ``values_text`` holds numeric values;
    ``zones_text`` holds a zone (object) identifier per cell. Reports
    count, mean, standard deviation, minimum, and maximum per zone,
    the per-object feature summary at the heart of the geographic
    object-based image analysis workflow in Chapter 7 of *Geospatial
    Supervised Learning using R*.
    """
    values, invalid = _parse_grid(values_text)
    zone_grid, zone_invalid = _parse_grid(zones_text)
    invalid.extend(zone_invalid)
    if not values or not zone_grid:
        return "Both a value grid and a zone grid are required." + (
            format_invalid_notes(invalid)
        )
    if len(values) != len(zone_grid) or len(values[0]) != len(zone_grid[0]):
        return "Value and zone grids must have identical shapes." + (
            format_invalid_notes(invalid)
        )
    grouped: Dict[float, List[float]] = {}
    for r, row in enumerate(values):
        for c, value in enumerate(row):
            grouped.setdefault(zone_grid[r][c], []).append(value)
    lines = ["| Zone | Count | Mean | Std | Min | Max |", "| --- | --- | --- | --- | --- | --- |"]
    for zone in sorted(grouped):
        members = grouped[zone]
        mean = sum(members) / len(members)
        if len(members) > 1:
            variance = sum((value - mean) ** 2 for value in members) / (
                len(members) - 1
            )
            std = math.sqrt(variance)
        else:
            std = 0.0
        label = str(int(zone)) if zone == int(zone) else f"{zone:g}"
        lines.append(
            f"| {label} | {len(members)} | {mean:.4f} | {std:.4f} "
            f"| {min(members):.4f} | {max(members):.4f} |"
        )
    return "\n".join(lines) + format_invalid_notes(invalid)


def lidar_metrics(points_text: str, cellsize: float = 10.0) -> str:
    """Compute per-cell height metrics from a lidar point cloud.

    Input format: CSV text of points with x, y, and z columns (a header
    row naming them, or three bare columns). Points are binned into
    square cells of ``cellsize`` ground units and, following the lidR
    grid-metrics workflow of Chapter 5 of *Geospatial Supervised
    Learning using R*, each cell reports its point count and the
    maximum, mean, and 95th-percentile heights.
    """
    cells: Dict[Tuple[int, int], List[float]] = {}
    invalid: List[Tuple[str, str]] = []
    parsed = _parse_points(points_text, invalid)
    for x, y, z in parsed:
        key = (math.floor(x / cellsize), math.floor(y / cellsize))
        cells.setdefault(key, []).append(z)
    if not cells:
        return "No valid lidar points provided." + format_invalid_notes(invalid)
    lines = [
        "| Cell X | Cell Y | Points | Z max | Z mean | Z p95 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    keys = sorted(cells)
    for key in keys[:_MAX_LIDAR_CELLS]:
        heights = sorted(cells[key])
        rank = max(1, math.ceil(_PERCENTILE_95 * len(heights)))
        lines.append(
            f"| {key[0]} | {key[1]} | {len(heights)} | {heights[-1]:.3f} "
            f"| {sum(heights) / len(heights):.3f} | {heights[rank - 1]:.3f} |"
        )
    if len(keys) > _MAX_LIDAR_CELLS:
        lines.append(f"\nShowing {_MAX_LIDAR_CELLS} of {len(keys)} cells.")
    return "\n".join(lines) + format_invalid_notes(invalid)


def _parse_points(
    text: str, invalid: List[Tuple[str, str]]
) -> List[Tuple[float, float, float]]:
    points: List[Tuple[float, float, float]] = []
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return points
    first = [cell.strip().lower() for cell in lines[0].replace(",", " ").split()]
    start = 1 if any(name in first for name in ("x", "y", "z")) else 0
    x_index, y_index, z_index = 0, 1, 2
    if start == 1:
        if "x" in first and "y" in first and "z" in first:
            x_index = first.index("x")
            y_index = first.index("y")
            z_index = first.index("z")
    for line in lines[start:]:
        cells = [cell for cell in line.replace(",", " ").split() if cell]
        try:
            points.append(
                (
                    float(cells[x_index]),
                    float(cells[y_index]),
                    float(cells[z_index]),
                )
            )
        except (ValueError, IndexError):
            invalid.append((line, "Expected numeric x, y, z values"))
    return points
