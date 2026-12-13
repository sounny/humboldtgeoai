"""Offline Spatial Analysis Toolbox (zero network, deterministic).

- calculate_solar_position: NOAA solar geometry (elevation, azimuth, sunrise, solar noon, sunset).
- generate_voronoi_polygons: Thiessen/Voronoi proximity polygons for point features.
- nearest_neighbor_index: Clark-Evans Average Nearest Neighbor clustering test.
- simplify_geometry: Douglas-Peucker generalization with metric tolerance.
- interpolate_points_along_line: Regular metric sampling points along a line (e.g. for profiles).
- geohash_convert: Geohash encode (lat/lon -> hash + cell bbox) and decode (hash -> center + bbox).
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union

from pyproj import Transformer
from shapely.geometry import MultiPoint, box, mapping, shape
from shapely.ops import transform as shapely_transform, unary_union

from humboldt_geoai.validation import detect_utm_epsg, is_valid_lat_lon, load_geojson_input

_GEOHASH_BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"


def _features_of(obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    gtype = obj.get("type")
    if gtype == "FeatureCollection":
        return [f for f in obj.get("features", []) if isinstance(f, dict) and f.get("geometry")]
    if gtype == "Feature":
        return [obj] if obj.get("geometry") else []
    if "coordinates" in obj or gtype == "GeometryCollection":
        return [{"type": "Feature", "geometry": obj, "properties": {}}]
    return []


def _utm_transformers(geom: Any):
    c = geom.centroid
    epsg = detect_utm_epsg(c.y, c.x)
    fwd = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    inv = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    return epsg, fwd, inv


# ---------------------------------------------------------------------------
# Solar geometry (NOAA General Solar Position Calculations)
# ---------------------------------------------------------------------------


def _fmt_minutes_utc(day: datetime, minutes: float) -> str:
    total = minutes % 1440.0
    h = int(total // 60)
    m = int(total % 60)
    s = int(round((total - math.floor(total)) * 60))
    if s == 60:
        s = 0
        m += 1
    if m == 60:
        m = 0
        h = (h + 1) % 24
    return f"{day.strftime('%Y-%m-%d')}T{h:02d}:{m:02d}:{s:02d}Z"


def calculate_solar_position(lat: float, lon: float, datetime_utc: Optional[str] = None) -> str:
    """ArcGIS Equivalent: Solar Radiation / Sun Position.

    Computes solar elevation, azimuth (degrees clockwise from North), declination,
    equation of time, and UTC sunrise / solar noon / sunset using the NOAA algorithm.
    """
    if not is_valid_lat_lon(lat, lon):
        return json.dumps({"error": "lat/lon out of WGS84 bounds."})

    if datetime_utc:
        try:
            dt = datetime.fromisoformat(datetime_utc.replace("Z", "+00:00"))
        except ValueError:
            return json.dumps({"error": "datetime_utc must be ISO 8601 (e.g. 2026-06-21T12:00:00Z)."})
        dt = dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    else:
        dt = datetime.now(timezone.utc)

    is_leap = dt.year % 4 == 0 and (dt.year % 100 != 0 or dt.year % 400 == 0)
    days_in_year = 366 if is_leap else 365
    doy = dt.timetuple().tm_yday
    hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0

    gamma = 2.0 * math.pi / days_in_year * (doy - 1 + (hour - 12.0) / 24.0)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma)
        - 0.040849 * math.sin(2 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma)
        + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma)
        + 0.00148 * math.sin(3 * gamma)
    )

    phi = math.radians(lat)
    tst = hour * 60.0 + eqtime + 4.0 * lon
    ha_deg = tst / 4.0 - 180.0
    ha = math.radians(ha_deg)

    cos_zen = math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.cos(ha)
    cos_zen = max(-1.0, min(1.0, cos_zen))
    zenith = math.degrees(math.acos(cos_zen))
    elevation = 90.0 - zenith
    azimuth = (
        math.degrees(math.atan2(math.sin(ha), math.cos(ha) * math.sin(phi) - math.tan(decl) * math.cos(phi)))
        + 180.0
    ) % 360.0

    solar_noon_min = 720.0 - 4.0 * lon - eqtime
    cos_ha0 = math.cos(math.radians(90.833)) / (math.cos(phi) * math.cos(decl)) - math.tan(phi) * math.tan(decl)

    day_midnight = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    if cos_ha0 > 1.0:
        sunrise = sunset = None
        day_length_h = 0.0
        condition = "polar_night"
    elif cos_ha0 < -1.0:
        sunrise = sunset = None
        day_length_h = 24.0
        condition = "midnight_sun"
    else:
        ha0 = math.degrees(math.acos(cos_ha0))
        sunrise = _fmt_minutes_utc(day_midnight, 720.0 - 4.0 * (lon + ha0) - eqtime)
        sunset = _fmt_minutes_utc(day_midnight, 720.0 - 4.0 * (lon - ha0) - eqtime)
        day_length_h = round(8.0 * ha0 / 60.0, 3)
        condition = "normal"

    return json.dumps(
        {
            "operation": "calculate_solar_position",
            "algorithm": "NOAA General Solar Position (Spencer Fourier series)",
            "location": {"latitude": lat, "longitude": lon},
            "datetime_utc": dt.isoformat(timespec="seconds"),
            "solar_elevation_degrees": round(elevation, 3),
            "solar_zenith_degrees": round(zenith, 3),
            "solar_azimuth_degrees": round(azimuth, 3),
            "is_daylight": elevation > -0.833,
            "declination_degrees": round(math.degrees(decl), 4),
            "equation_of_time_minutes": round(eqtime, 3),
            "sunrise_utc": sunrise,
            "solar_noon_utc": _fmt_minutes_utc(day_midnight, solar_noon_min),
            "sunset_utc": sunset,
            "day_length_hours": day_length_h,
            "day_condition": condition,
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# Voronoi / Thiessen polygons
# ---------------------------------------------------------------------------


def generate_voronoi_polygons(
    geojson_data: Union[str, Dict[str, Any]],
    clip_buffer_km: float = 5.0,
) -> str:
    """ArcGIS Equivalent: Analysis Tools -> Proximity -> Create Thiessen Polygons.

    Builds Voronoi proximity cells (in metric UTM space) for point features, clipped to
    the point extent buffered by `clip_buffer_km`. Each cell inherits its point's attributes.
    """
    try:
        obj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    pts = []
    props = []
    for f in _features_of(obj):
        g = shape(f["geometry"])
        if g.geom_type == "Point":
            pts.append(g)
            props.append(dict(f.get("properties") or {}))
    if len(pts) < 2:
        return json.dumps({"error": "Voronoi polygons require at least 2 point features."})
    if clip_buffer_km < 0:
        return json.dumps({"error": "clip_buffer_km must be >= 0."})

    from shapely import voronoi_polygons

    mp = MultiPoint(pts)
    epsg, fwd, inv = _utm_transformers(mp)
    pts_utm = [shapely_transform(fwd.transform, p) for p in pts]
    mp_utm = MultiPoint(pts_utm)
    minx, miny, maxx, maxy = mp_utm.bounds
    pad = max(clip_buffer_km * 1000.0, 1.0)
    clip_box = box(minx - pad, miny - pad, maxx + pad, maxy + pad)

    cells = voronoi_polygons(mp_utm, extend_to=clip_box)
    features = []
    for cell in cells.geoms:
        clipped = cell.intersection(clip_box)
        if clipped.is_empty:
            continue
        idx = next((i for i, p in enumerate(pts_utm) if clipped.covers(p)), None)
        if idx is None:
            continue
        p = dict(props[idx])
        p["voronoi_area_sq_km"] = round(clipped.area / 1_000_000.0, 4)
        p["site_index"] = idx
        features.append(
            {"type": "Feature", "geometry": mapping(shapely_transform(inv.transform, clipped)), "properties": p}
        )

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "operation": "generate_voronoi_polygons",
                "utm_projection_used": f"EPSG:{epsg}",
                "site_count": len(pts),
                "cell_count": len(features),
                "clip_buffer_km": clip_buffer_km,
            },
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# Average Nearest Neighbor (Clark-Evans)
# ---------------------------------------------------------------------------


def nearest_neighbor_index(
    geojson_data: Union[str, Dict[str, Any]],
    study_area_sq_km: Optional[float] = None,
) -> str:
    """ArcGIS Equivalent: Spatial Statistics -> Analyzing Patterns -> Average Nearest Neighbor.

    Clark-Evans (1954) ratio R = observed mean NN distance / expected mean NN distance
    under complete spatial randomness, with z-score and two-tailed p-value. Study area
    defaults to the convex hull of the points (in metric UTM space).
    """
    try:
        obj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    pts = [shape(f["geometry"]) for f in _features_of(obj)]
    pts = [p for p in pts if p.geom_type == "Point"]
    n = len(pts)
    if n < 3:
        return json.dumps({"error": "Average Nearest Neighbor requires at least 3 point features."})

    epsg, fwd, _ = _utm_transformers(MultiPoint(pts))
    xy = [fwd.transform(p.x, p.y) for p in pts]

    nn = []
    for i, (xi, yi) in enumerate(xy):
        best = math.inf
        for j, (xj, yj) in enumerate(xy):
            if i == j:
                continue
            d = math.hypot(xi - xj, yi - yj)
            if d < best:
                best = d
        nn.append(best)

    if study_area_sq_km is not None and study_area_sq_km > 0:
        area_m2 = float(study_area_sq_km) * 1_000_000.0
        area_source = "user_supplied"
    else:
        area_m2 = MultiPoint(xy).convex_hull.area
        area_source = "convex_hull"
    if area_m2 <= 0:
        return json.dumps({"error": "Study area is zero (collinear or duplicate points); supply study_area_sq_km."})

    observed = sum(nn) / n
    expected = 0.5 / math.sqrt(n / area_m2)
    se = 0.26136 / math.sqrt(n * n / area_m2)
    ratio = observed / expected
    z = (observed - expected) / se
    p_value = math.erfc(abs(z) / math.sqrt(2.0))

    if p_value < 0.05:
        verdict = "Clustered" if ratio < 1 else "Dispersed"
    else:
        verdict = "Random (not significantly different from complete spatial randomness)"

    return json.dumps(
        {
            "operation": "nearest_neighbor_index",
            "method": "Clark-Evans (1954)",
            "point_count": n,
            "utm_projection_used": f"EPSG:{epsg}",
            "study_area_sq_km": round(area_m2 / 1_000_000.0, 4),
            "study_area_source": area_source,
            "observed_mean_distance_m": round(observed, 2),
            "expected_mean_distance_m": round(expected, 2),
            "nearest_neighbor_ratio": round(ratio, 4),
            "z_score": round(z, 4),
            "p_value": round(p_value, 6),
            "pattern_verdict": verdict,
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# Geometry generalization & line sampling
# ---------------------------------------------------------------------------


def _count_vertices(geom: Any) -> int:
    from shapely import get_num_coordinates

    return int(get_num_coordinates(geom))


def simplify_geometry(
    geojson_data: Union[str, Dict[str, Any]],
    tolerance_meters: float = 50.0,
    preserve_topology: bool = True,
) -> str:
    """ArcGIS Equivalent: Cartography -> Generalization -> Simplify Line / Simplify Polygon.

    Douglas-Peucker simplification in metric UTM space with a tolerance in meters.
    """
    try:
        obj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    if not math.isfinite(tolerance_meters) or tolerance_meters <= 0:
        return json.dumps({"error": "tolerance_meters must be a positive number."})

    feats = _features_of(obj)
    if not feats:
        return json.dumps({"error": "No valid geometries found to simplify."})

    geoms = [shape(f["geometry"]) for f in feats]
    epsg, fwd, inv = _utm_transformers(unary_union(geoms))

    out = []
    before_total = after_total = 0
    for f, g in zip(feats, geoms):
        g_utm = shapely_transform(fwd.transform, g)
        s_utm = g_utm.simplify(tolerance_meters, preserve_topology=bool(preserve_topology))
        s = shapely_transform(inv.transform, s_utm)
        before = _count_vertices(g)
        after = _count_vertices(s)
        before_total += before
        after_total += after
        p = dict(f.get("properties") or {})
        p["vertices_before"] = before
        p["vertices_after"] = after
        out.append({"type": "Feature", "geometry": mapping(s), "properties": p})

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out,
            "properties": {
                "operation": "simplify_geometry",
                "algorithm": "Douglas-Peucker",
                "tolerance_meters": tolerance_meters,
                "preserve_topology": bool(preserve_topology),
                "utm_projection_used": f"EPSG:{epsg}",
                "vertices_before": before_total,
                "vertices_after": after_total,
                "reduction_percent": round(100.0 * (1 - after_total / before_total), 2) if before_total else 0.0,
            },
        },
        indent=2,
    )


def interpolate_points_along_line(
    geojson_data: Union[str, Dict[str, Any]],
    interval_meters: float = 100.0,
    max_points: int = 2000,
) -> str:
    """ArcGIS Equivalent: Data Management -> Generate Points Along Lines.

    Places points every `interval_meters` along the first LineString (metric UTM space),
    always including both endpoints. Output points can feed elevation_transect_profile.
    """
    try:
        obj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    if not math.isfinite(interval_meters) or interval_meters <= 0:
        return json.dumps({"error": "interval_meters must be a positive number."})

    line = None
    for f in _features_of(obj):
        g = shape(f["geometry"])
        if g.geom_type == "LineString":
            line = g
            break
        if g.geom_type == "MultiLineString":
            from shapely.ops import linemerge

            merged = linemerge(g)
            line = merged if merged.geom_type == "LineString" else max(merged.geoms, key=lambda x: x.length)
            break
    if line is None:
        return json.dumps({"error": "No LineString geometry found."})

    epsg, fwd, inv = _utm_transformers(line)
    line_utm = shapely_transform(fwd.transform, line)
    length = line_utm.length
    count = int(math.floor(length / interval_meters)) + 1
    if count + 1 > max(2, int(max_points)):
        return json.dumps(
            {"error": f"Would generate {count + 1} points (max {max_points}); increase interval_meters."}
        )

    dists = [i * interval_meters for i in range(count)]
    if not dists or dists[-1] < length:
        dists.append(length)

    features = []
    for i, d in enumerate(dists):
        p_utm = line_utm.interpolate(d)
        lon, lat = inv.transform(p_utm.x, p_utm.y)
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
                "properties": {"point_index": i, "distance_m": round(d, 2)},
            }
        )

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "operation": "interpolate_points_along_line",
                "interval_meters": interval_meters,
                "line_length_m": round(length, 2),
                "point_count": len(features),
                "utm_projection_used": f"EPSG:{epsg}",
            },
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# Geohash
# ---------------------------------------------------------------------------


def _geohash_encode(lat: float, lon: float, precision: int) -> str:
    lat_rng = [-90.0, 90.0]
    lon_rng = [-180.0, 180.0]
    bits = [16, 8, 4, 2, 1]
    out = []
    bit = ch = 0
    even = True
    while len(out) < precision:
        rng, val = (lon_rng, lon) if even else (lat_rng, lat)
        mid = (rng[0] + rng[1]) / 2.0
        if val >= mid:
            ch |= bits[bit]
            rng[0] = mid
        else:
            rng[1] = mid
        even = not even
        if bit < 4:
            bit += 1
        else:
            out.append(_GEOHASH_BASE32[ch])
            bit = ch = 0
    return "".join(out)


def _geohash_decode_bbox(gh: str) -> List[float]:
    lat_rng = [-90.0, 90.0]
    lon_rng = [-180.0, 180.0]
    even = True
    for c in gh:
        cd = _GEOHASH_BASE32.index(c)
        for mask in (16, 8, 4, 2, 1):
            rng = lon_rng if even else lat_rng
            mid = (rng[0] + rng[1]) / 2.0
            if cd & mask:
                rng[0] = mid
            else:
                rng[1] = mid
            even = not even
    return [lon_rng[0], lat_rng[0], lon_rng[1], lat_rng[1]]


def geohash_convert(
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    geohash: Optional[str] = None,
    precision: int = 9,
) -> str:
    """Encode lat/lon to a Geohash (with cell bbox) or decode a Geohash to center + bbox."""
    if geohash:
        gh = geohash.strip().lower()
        if not gh or any(c not in _GEOHASH_BASE32 for c in gh):
            return json.dumps({"error": f"Invalid geohash '{geohash}'."})
        bbox = _geohash_decode_bbox(gh)
        mode = "decode"
    elif lat is not None and lon is not None:
        if not is_valid_lat_lon(float(lat), float(lon)):
            return json.dumps({"error": "lat/lon out of WGS84 bounds."})
        precision = max(1, min(12, int(precision)))
        gh = _geohash_encode(float(lat), float(lon), precision)
        bbox = _geohash_decode_bbox(gh)
        mode = "encode"
    else:
        return json.dumps({"error": "Provide either (lat, lon) to encode or geohash to decode."})

    min_lon, min_lat, max_lon, max_lat = bbox
    c_lat = (min_lat + max_lat) / 2.0
    width_m = (max_lon - min_lon) * 111320.0 * math.cos(math.radians(c_lat))
    height_m = (max_lat - min_lat) * 110574.0
    return json.dumps(
        {
            "operation": "geohash_convert",
            "mode": mode,
            "geohash": gh,
            "precision": len(gh),
            "center": {"latitude": round(c_lat, 8), "longitude": round((min_lon + max_lon) / 2.0, 8)},
            "cell_bbox": [round(v, 8) for v in bbox],
            "approx_cell_size_m": {"width": round(width_m, 2), "height": round(height_m, 2)},
        },
        indent=2,
    )
