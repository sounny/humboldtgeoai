"""Spectral feature engineering tools for supervised learning.

Implements the band-ratio, tasseled cap, and principal component methods
taught in Chapter 2 of *Geospatial Supervised Learning using R* (Maxwell,
Farhadpour, and Solouki, https://www.wvview.org/gslr/index.html). Inputs are
CSV text tables whose columns are image bands or numeric features, and the
outputs are markdown tables, matching the other Humboldt tools.
"""

from __future__ import annotations

import csv
import io
import math
from typing import Any, Dict, List, Optional, Tuple

from humboldt_geoai.validation import format_invalid_notes

# Landsat 8/9 OLI tasseled cap coefficients from Chapter 2 of the text,
# ordered as (blue, green, red, nir, swir1, swir2) per component.
_TASSELED_CAP = {
    "Brightness": (0.3029, 0.2786, 0.4733, 0.5599, 0.5080, 0.1887),
    "Greenness": (-0.2951, -0.2430, -0.5424, 0.7276, 0.0713, -0.1608),
    "Wetness": (0.1511, 0.1973, 0.3283, 0.3407, -0.7117, -0.4559),
}

_BAND_ORDER = ("blue", "green", "red", "nir", "swir1", "swir2")

_JACOBI_TOLERANCE = 1e-10
_JACOBI_MAX_SWEEPS = 100


def _parse_csv_table(
    text: str,
) -> Tuple[List[str], List[Dict[str, float]], List[Tuple[str, str]]]:
    """Parse CSV text with a header row into per-row dicts of floats."""
    rows: List[Dict[str, float]] = []
    invalid: List[Tuple[str, str]] = []
    reader = csv.reader(io.StringIO(text or ""))
    records = [record for record in reader if any(cell.strip() for cell in record)]
    if not records:
        return [], rows, invalid
    header = [cell.strip().lower() for cell in records[0]]
    for record in records[1:]:
        if len(record) != len(header):
            invalid.append((", ".join(record), "Wrong number of fields"))
            continue
        parsed: Dict[str, float] = {}
        problem = ""
        for name, cell in zip(header, record):
            try:
                parsed[name] = float(cell)
            except ValueError:
                problem = f"Non-numeric value '{cell}'"
                break
        if problem:
            invalid.append((", ".join(record), problem))
            continue
        rows.append(parsed)
    return header, rows, invalid


def _normalized_difference(
    row: Dict[str, float], first: str, second: str
) -> Optional[float]:
    if first not in row or second not in row:
        return None
    denominator = row[first] + row[second]
    if denominator == 0:
        return None
    return (row[first] - row[second]) / denominator


def _format_value(value: Optional[float]) -> str:
    if value is None:
        return ""
    return f"{value:.4f}"


def spectral_indices(data: str) -> str:
    """Compute normalized-difference band ratios and tasseled cap values.

    Input format: CSV text with a header row. Recognized band columns are
    blue, green, red, nir, swir1, and swir2 (case-insensitive). Each index
    is computed for every row whose required bands are present:

    - NDVI = (nir - red) / (nir + red)
    - NDBI = (swir2 - nir) / (swir2 + nir), falling back to swir1
    - NDSI = (green - swir1) / (green + swir1), falling back to swir2
    - NDWI = (green - nir) / (green + nir), after McFeeters
    - NDMI = (nir - swir1) / (nir + swir1)

    Tasseled cap brightness, greenness, and wetness use the Landsat OLI
    coefficients published in Chapter 2 of *Geospatial Supervised Learning
    using R* and require all six bands.
    """
    _, rows, invalid = _parse_csv_table(data)
    if not rows:
        return "No valid band samples provided." + format_invalid_notes(invalid)
    header = (
        "| Sample | NDVI | NDBI | NDSI | NDWI | NDMI "
        "| TC Brightness | TC Greenness | TC Wetness |"
    )
    lines = [header, "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for position, row in enumerate(rows, start=1):
        swir_for_ndbi = "swir2" if "swir2" in row else "swir1"
        swir_for_ndsi = "swir1" if "swir1" in row else "swir2"
        values = [
            _normalized_difference(row, "nir", "red"),
            _normalized_difference(row, swir_for_ndbi, "nir"),
            _normalized_difference(row, "green", swir_for_ndsi),
            _normalized_difference(row, "green", "nir"),
            _normalized_difference(row, "nir", "swir1"),
        ]
        values.extend(_tasseled_cap(row))
        cells = " | ".join(_format_value(value) for value in values)
        lines.append(f"| {position} | {cells} |")
    return "\n".join(lines) + format_invalid_notes(invalid)


def _tasseled_cap(row: Dict[str, float]) -> List[Optional[float]]:
    if any(band not in row for band in _BAND_ORDER):
        return [None, None, None]
    results: List[Optional[float]] = []
    for coefficients in _TASSELED_CAP.values():
        total = sum(
            coefficient * row[band]
            for coefficient, band in zip(coefficients, _BAND_ORDER)
        )
        results.append(total)
    return results


def _jacobi_eigen(
    matrix: List[List[float]],
) -> Tuple[List[float], List[List[float]]]:
    """Eigen-decomposition of a symmetric matrix via Jacobi rotations.

    Returns (eigenvalues, eigenvectors) where eigenvectors[j] is the unit
    vector associated with eigenvalues[j].
    """
    size = len(matrix)
    work = [row[:] for row in matrix]
    vectors = [
        [1.0 if i == j else 0.0 for j in range(size)] for i in range(size)
    ]
    for _ in range(_JACOBI_MAX_SWEEPS):
        off = math.sqrt(
            sum(
                work[p][q] ** 2
                for p in range(size)
                for q in range(size)
                if p != q
            )
        )
        if off < _JACOBI_TOLERANCE:
            break
        for p in range(size - 1):
            for q in range(p + 1, size):
                if work[p][q] == 0:
                    continue
                theta = (work[q][q] - work[p][p]) / (2 * work[p][q])
                sign = 1.0 if theta >= 0 else -1.0
                t = sign / (abs(theta) + math.sqrt(theta * theta + 1))
                cosine = 1.0 / math.sqrt(t * t + 1)
                sine = t * cosine
                _rotate(work, vectors, p, q, cosine, sine)
    eigenvalues = [work[i][i] for i in range(size)]
    eigenvectors = [
        [vectors[row][col] for row in range(size)] for col in range(size)
    ]
    return eigenvalues, eigenvectors


def _rotate(
    work: List[List[float]],
    vectors: List[List[float]],
    p: int,
    q: int,
    cosine: float,
    sine: float,
) -> None:
    size = len(work)
    for k in range(size):
        ikp = work[k][p]
        ikq = work[k][q]
        work[k][p] = cosine * ikp - sine * ikq
        work[k][q] = sine * ikp + cosine * ikq
    for k in range(size):
        ipk = work[p][k]
        iqk = work[q][k]
        work[p][k] = cosine * ipk - sine * iqk
        work[q][k] = sine * ipk + cosine * iqk
    for k in range(size):
        vkp = vectors[k][p]
        vkq = vectors[k][q]
        vectors[k][p] = cosine * vkp - sine * vkq
        vectors[k][q] = sine * vkp + cosine * vkq
    work[p][q] = 0.0
    work[q][p] = 0.0


def principal_components(data: str) -> str:
    """Run principal component analysis on a numeric CSV table.

    Input format: CSV text with a header row of feature names and one row
    per sample; every column must be numeric. The covariance matrix is
    decomposed with Jacobi rotations, following the raster PCA workflow of
    Chapter 2 of *Geospatial Supervised Learning using R*. The output lists
    each component's eigenvalue and share of variance, plus the loadings
    (eigenvectors) used to transform the original features.
    """
    header, rows, invalid = _parse_csv_table(data)
    if len(rows) < 2 or len(header) < 2:
        return (
            "PCA needs at least two samples and two numeric features."
            + format_invalid_notes(invalid)
        )
    columns = [[row[name] for row in rows] for name in header]
    covariance = _covariance_matrix(columns)
    eigenvalues, eigenvectors = _jacobi_eigen(covariance)
    order = sorted(range(len(header)), key=lambda i: eigenvalues[i], reverse=True)
    total = sum(eigenvalues)
    lines = [
        "| Component | Eigenvalue | Variance (%) | Cumulative (%) |",
        "| --- | --- | --- | --- |",
    ]
    cumulative = 0.0
    for rank, index in enumerate(order, start=1):
        share = eigenvalues[index] / total * 100 if total != 0 else 0.0
        cumulative += share
        lines.append(
            f"| PC{rank} | {eigenvalues[index]:.4f} | {share:.2f} | {cumulative:.2f} |"
        )
    lines.append("")
    loadings_header = "| Feature | " + " | ".join(
        f"PC{rank}" for rank in range(1, len(header) + 1)
    ) + " |"
    lines.append(loadings_header)
    lines.append("| --- |" + " --- |" * len(header))
    for feature_index, name in enumerate(header):
        cells = []
        for index in order:
            vector = _fix_sign(eigenvectors[index])
            cells.append(f"{vector[feature_index]:.4f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + format_invalid_notes(invalid)


def _fix_sign(vector: List[float]) -> List[float]:
    pivot = max(range(len(vector)), key=lambda i: abs(vector[i]))
    if vector[pivot] < 0:
        return [-value for value in vector]
    return vector


def _covariance_matrix(columns: List[List[float]]) -> List[List[float]]:
    count = len(columns[0])
    means = [sum(column) / count for column in columns]
    size = len(columns)
    matrix = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i, size):
            total = sum(
                (columns[i][k] - means[i]) * (columns[j][k] - means[j])
                for k in range(count)
            )
            matrix[i][j] = total / (count - 1)
            matrix[j][i] = matrix[i][j]
    return matrix


def register_tools(registry: Any) -> None:
    """Register the spectral feature-engineering tools on a ToolRegistry."""
    registry.register_tool(
        name="spectral_indices",
        description=(
            "Compute NDVI, NDBI, NDSI, NDWI, NDMI and tasseled cap "
            "brightness/greenness/wetness from CSV band samples (columns: "
            "blue, green, red, nir, swir1, swir2)"
        ),
        parameters={
            "type": "object",
            "properties": {
                "data": {
                    "type": "string",
                    "description": "CSV text with a band header row and one row per sample",
                }
            },
            "required": ["data"],
        },
        handler=lambda arguments: spectral_indices(arguments.get("data", "")),
    )
    registry.register_tool(
        name="principal_components",
        description=(
            "Principal component analysis of a numeric CSV table: "
            "eigenvalues, variance explained, and loadings"
        ),
        parameters={
            "type": "object",
            "properties": {
                "data": {
                    "type": "string",
                    "description": "CSV text with a feature header row and one row per sample",
                }
            },
            "required": ["data"],
        },
        handler=lambda arguments: principal_components(arguments.get("data", "")),
    )
