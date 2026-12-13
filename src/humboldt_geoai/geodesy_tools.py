"""OpenArcGIS Geodesy, Projections & Geometric Measurements Toolbox.

Recreates ArcGIS projection and measurement capabilities on open standards (PyProj, Shapely):
- reproject_geometry: Transform coordinates across any EPSG code (e.g., EPSG:4326 -> EPSG:3857, UTM, State Plane).
- detect_optimal_utm: Automatically determine the optimal WGS84 UTM zone EPSG code for any lat/lon.
- calculate_geodesic_geometry: Ellipsoidal WGS84 polygon surface area (including interior holes) and line lengths.
- calculate_azimuth_bearing: Geodesic forward and reverse azimuths between coordinate pairs.
- calculate_geodesic_destination: Forward geodesic problem (origin + bearing + distance -> destination + arc).
- slippy_tile_convert: Convert lat/lon, Web Mercator Slippy XYZ tiles, Bing Quadkeys, and tile bboxes.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple, Union

from pyproj import Geod, Transformer
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box, mapping, shape
from shapely.ops import orient, transform

from humboldt_geoai.validation import detect_utm_epsg, is_valid_lat_lon, load_geojson_input


def detect_optimal_utm(lat: float, lon: float) -> str:
    """ArcGIS Equivalent: Project / Coordinate System Detection.

    Calculates the optimal UTM Zone EPSG code for minimum metric distortion at a given coordinate.
    Returns JSON metadata including EPSG code, zone number, hemisphere, and central meridian.
    """
    try:
        epsg = detect_utm_epsg(lat, lon)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    zone = epsg - (32600 if lat >= 0 else 32700)
    hemisphere = "North" if lat >= 0 else "South"
    central_meridian = (zone - 1) * 6 - 180 + 3
    polar_note = None
    if lat > 84.0 or lat < -80.0:
        polar_note = (
            "Latitude lies outside standard UTM coverage (80S to 84N); "
            "Universal Polar Stereographic (EPSG:32661/32761) is recommended for polar mapping."
        )

    payload: Dict[str, Any] = {
        "epsg": f"EPSG:{epsg}",
        "epsg_code": epsg,
        "utm_zone": f"{zone}{'N' if lat >= 0 else 'S'}",
        "zone_number": zone,
        "hemisphere": hemisphere,
        "central_meridian_degrees": central_meridian,
        "input_coordinates": {"latitude": lat, "longitude": lon},
    }
    if polar_note:
        payload["polar_warning"] = polar_note
    return json.dumps(payload, indent=2)


def reproject_geometry(
    geojson_data: Union[str, Dict[str, Any]],
    src_epsg: str = "EPSG:4326",
    dst_epsg: str = "EPSG:3857",
) -> str:
    """ArcGIS Equivalent: Data Management Tools -> Projections and Transformations -> Project.

    Transforms vector coordinates across any coordinate reference systems supported by PROJ/EPSG.
    """
    try:
        obj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    try:
        transformer = Transformer.from_crs(src_epsg, dst_epsg, always_xy=True)
    except Exception as exc:
        return json.dumps({"error": f"Invalid CRS specification ({src_epsg} -> {dst_epsg}): {exc}"})

    def _transform_feat(feat: Dict[str, Any]) -> Dict[str, Any]:
        geom = feat.get("geometry")
        if not geom:
            return feat
        s_geom = shape(geom)
        reprojected = transform(transformer.transform, s_geom)
        feat_copy = dict(feat)
        feat_copy["geometry"] = mapping(reprojected)
        return feat_copy

    gtype = obj.get("type")
    if gtype == "FeatureCollection":
        new_features = [_transform_feat(f) for f in obj.get("features", [])]
        out_obj: Dict[str, Any] = {
            "type": "FeatureCollection",
            "crs": {"type": "name", "properties": {"name": dst_epsg}},
            "features": new_features,
            "properties": {
                "operation": "reproject",
                "src_crs": src_epsg,
                "dst_crs": dst_epsg,
                "feature_count": len(new_features),
            },
        }
    elif gtype == "Feature":
        out_obj = _transform_feat(obj)
        out_obj["properties"] = dict(out_obj.get("properties") or {})
        out_obj["properties"]["src_crs"] = src_epsg
        out_obj["properties"]["dst_crs"] = dst_epsg
    else:
        s_geom = shape(obj)
        reprojected = transform(transformer.transform, s_geom)
        out_obj = dict(mapping(reprojected))

    return json.dumps(out_obj, indent=2)


def calculate_geodesic_geometry(geojson_data: Union[str, Dict[str, Any]]) -> str:
    """ArcGIS Equivalent: Data Management Tools -> Fields -> Calculate Geometry Attributes.

    Computes accurate ellipsoidal polygon area (m², hectares, km², acres), properly
    subtracting interior holes, and geodesic line lengths on the WGS84 ellipsoid.
    """
    try:
        obj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    geod = Geod(ellps="WGS84")
    measurements = []

    gtype_root = obj.get("type")
    features = []
    if gtype_root == "FeatureCollection":
        features = obj.get("features", [])
    elif gtype_root == "Feature":
        features = [obj]
    elif "coordinates" in obj or gtype_root == "GeometryCollection":
        features = [{"type": "Feature", "geometry": obj, "properties": {}}]

    for idx, feat in enumerate(features):
        geom = feat.get("geometry") if isinstance(feat, dict) else None
        if not geom:
            continue
        g_type = geom.get("type")
        props = dict(feat.get("properties") or {})
        item: Dict[str, Any] = {"index": idx, "type": g_type, "properties": props}

        s_geom = shape(geom)

        if g_type in ("Polygon", "MultiPolygon"):
            if isinstance(s_geom, Polygon):
                oriented = orient(s_geom, sign=1.0)
            elif isinstance(s_geom, MultiPolygon):
                oriented = MultiPolygon([orient(p, sign=1.0) for p in s_geom.geoms])
            else:
                oriented = s_geom
            area_m2, perimeter_m = geod.geometry_area_perimeter(oriented)
            area_m2 = abs(area_m2)
            perimeter_m = abs(perimeter_m)
            item["area_sq_meters"] = round(area_m2, 2)
            item["area_hectares"] = round(area_m2 / 10_000.0, 4)
            item["area_sq_km"] = round(area_m2 / 1_000_000.0, 6)
            item["area_acres"] = round(area_m2 * 0.000247105381, 4)
            item["perimeter_meters"] = round(perimeter_m, 2)
            item["perimeter_km"] = round(perimeter_m / 1000.0, 4)
        elif g_type in ("LineString", "MultiLineString"):
            total_length_m = abs(geod.geometry_length(s_geom))
            item["length_meters"] = round(total_length_m, 2)
            item["length_km"] = round(total_length_m / 1000.0, 4)
            item["length_miles"] = round(total_length_m * 0.000621371192, 4)
        elif g_type == "Point":
            item["coordinates"] = geom.get("coordinates")

        measurements.append(item)

    return json.dumps(
        {
            "operation": "calculate_geodesic_geometry",
            "ellipsoid": "WGS84",
            "feature_count": len(measurements),
            "results": measurements,
        },
        indent=2,
    )


def calculate_azimuth_bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> str:
    """ArcGIS Equivalent: Directional bearing / Geodesic line measurement.

    Calculates initial forward azimuth, reverse azimuth, and geodesic distance on WGS84.
    """
    if not (is_valid_lat_lon(lat1, lon1) and is_valid_lat_lon(lat2, lon2)):
        return json.dumps(
            {"error": "Coordinates out of WGS84 bounds (-90<=lat<=90, -180<=lon<=180)."}
        )

    geod = Geod(ellps="WGS84")
    fwd_az, back_az, distance_m = geod.inv(lon1, lat1, lon2, lat2)
    bearing = (fwd_az + 360.0) % 360.0

    return json.dumps(
        {
            "from_point": {"latitude": lat1, "longitude": lon1},
            "to_point": {"latitude": lat2, "longitude": lon2},
            "forward_azimuth_degrees": round(fwd_az, 3),
            "compass_bearing_degrees": round(bearing, 3),
            "reverse_azimuth_degrees": round(back_az, 3),
            "distance_meters": round(distance_m, 2),
            "distance_km": round(distance_m / 1000.0, 3),
            "distance_statute_miles": round(distance_m * 0.000621371192, 3),
            "distance_nautical_miles": round(distance_m * 0.000539956803, 3),
        },
        indent=2,
    )


def calculate_geodesic_destination(
    lat: float,
    lon: float,
    azimuth_deg: float,
    distance_meters: float,
    num_arc_points: int = 24,
) -> str:
    """ArcGIS Equivalent: COGO / Bearing Distance To Line (Direct Geodesic Problem).

    Given an origin (lat, lon), initial forward azimuth, and distance in meters on WGS84,
    computes the destination coordinate, reverse azimuth, and great-ellipse arc LineString.
    """
    if not is_valid_lat_lon(lat, lon):
        return json.dumps(
            {"error": "Origin coordinates out of WGS84 bounds (-90<=lat<=90, -180<=lon<=180)."}
        )
    if not (math.isfinite(azimuth_deg) and math.isfinite(distance_meters)) or distance_meters < 0:
        return json.dumps({"error": "azimuth_deg must be finite and distance_meters must be >= 0."})

    n_arc = max(0, min(200, int(num_arc_points)))
    geod = Geod(ellps="WGS84")
    dest_lon, dest_lat, back_az = geod.fwd(lon, lat, azimuth_deg, distance_meters)
    dest_lon = ((dest_lon + 180.0) % 360.0) - 180.0
    fwd_norm = azimuth_deg % 360.0
    back_norm = (back_az + 360.0) % 360.0

    origin_out = {"latitude": round(lat, 8), "longitude": round(lon, 8)}
    dest_out = {"latitude": round(dest_lat, 8), "longitude": round(dest_lon, 8)}

    features: List[Dict[str, Any]] = [
        {
            "type": "Feature",
            "geometry": mapping(Point(lon, lat)),
            "properties": {"feature_type": "Origin", **origin_out},
        },
        {
            "type": "Feature",
            "geometry": mapping(Point(dest_lon, dest_lat)),
            "properties": {
                "feature_type": "Destination",
                **dest_out,
                "back_azimuth_deg": round(back_norm, 3),
            },
        },
    ]

    if n_arc > 0 and distance_meters > 0:
        mid_pts = geod.npts(lon, lat, dest_lon, dest_lat, n_arc)
        arc_coords = [(lon, lat)] + list(mid_pts) + [(dest_lon, dest_lat)]
        features.append(
            {
                "type": "Feature",
                "geometry": mapping(LineString(arc_coords)),
                "properties": {
                    "feature_type": "Geodesic Arc",
                    "forward_azimuth_deg": round(fwd_norm, 3),
                    "distance_meters": round(distance_meters, 2),
                    "distance_km": round(distance_meters / 1000.0, 4),
                },
            }
        )

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "operation": "calculate_geodesic_destination",
                "ellipsoid": "WGS84",
                "origin": origin_out,
                "destination": dest_out,
                "forward_azimuth_deg": round(fwd_norm, 3),
                "back_azimuth_deg": round(back_norm, 3),
                "distance_meters": round(distance_meters, 2),
                "distance_km": round(distance_meters / 1000.0, 4),
            },
        },
        indent=2,
    )


_MAX_MERCATOR_LAT = 85.05112878
MAX_TILES_PER_BBOX = 1000


def _lat_lon_to_tile(lat: float, lon: float, z: int) -> Tuple[int, int]:
    lat_c = max(-_MAX_MERCATOR_LAT, min(_MAX_MERCATOR_LAT, lat))
    n = 1 << z
    tx = int(math.floor((lon + 180.0) / 360.0 * n))
    tx = max(0, min(n - 1, tx))
    lat_rad = math.radians(lat_c)
    ty = int(math.floor((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n))
    ty = max(0, min(n - 1, ty))
    return tx, ty


def _tile_to_bbox(x: int, y: int, z: int) -> List[float]:
    n = 1 << z
    min_lon = x / n * 360.0 - 180.0
    max_lon = (x + 1) / n * 360.0 - 180.0
    max_lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n))))
    min_lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + 1) / n))))
    return [min_lon, min_lat, max_lon, max_lat]


def _tile_to_quadkey(x: int, y: int, z: int) -> str:
    if z == 0:
        return ""
    digits = []
    for i in range(z, 0, -1):
        digit = 0
        mask = 1 << (i - 1)
        if x & mask:
            digit += 1
        if y & mask:
            digit += 2
        digits.append(str(digit))
    return "".join(digits)


def _quadkey_to_tile(quadkey: str) -> Tuple[int, int, int]:
    z = len(quadkey)
    x = 0
    y = 0
    for idx, ch in enumerate(quadkey):
        mask = 1 << (z - 1 - idx)
        if ch in ("1", "3"):
            x |= mask
        if ch in ("2", "3"):
            y |= mask
    return x, y, z


def _tile_metadata(x: int, y: int, z: int) -> Dict[str, Any]:
    bbox_vals = _tile_to_bbox(x, y, z)
    c_lon = (bbox_vals[0] + bbox_vals[2]) / 2.0
    c_lat = (bbox_vals[1] + bbox_vals[3]) / 2.0
    mpp = 156543.03392 * math.cos(math.radians(c_lat)) / (1 << z)
    return {
        "z": z,
        "x": x,
        "y": y,
        "quadkey": _tile_to_quadkey(x, y, z),
        "bbox": [round(v, 7) for v in bbox_vals],
        "center": {"latitude": round(c_lat, 7), "longitude": round(c_lon, 7)},
        "meters_per_pixel": round(mpp, 3),
    }


def slippy_tile_convert(
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    zoom: int = 14,
    x: Optional[int] = None,
    y: Optional[int] = None,
    quadkey: Optional[str] = None,
    bbox: Optional[List[float]] = None,
) -> str:
    """Convert between WGS84 lat/lon, OSM Slippy XYZ tiles, Bing Quadkeys, and tile coverage grids."""
    z = int(zoom)
    if not (0 <= z <= 22):
        return json.dumps({"error": "zoom must be between 0 and 22."})

    if bbox is not None:
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return json.dumps({"error": "bbox must be [min_lon, min_lat, max_lon, max_lat]."})
        min_lon, min_lat, max_lon, max_lat = map(float, bbox)
        if not (is_valid_lat_lon(min_lat, min_lon) and is_valid_lat_lon(max_lat, max_lon)):
            return json.dumps({"error": "bbox coordinates out of WGS84 bounds."})
        if min_lon >= max_lon or min_lat >= max_lat:
            return json.dumps({"error": "bbox must satisfy min_lon < max_lon and min_lat < max_lat."})
        x_min, y_max = _lat_lon_to_tile(min_lat, min_lon, z)
        x_max, y_min = _lat_lon_to_tile(max_lat, max_lon, z)
        total = (x_max - x_min + 1) * (y_max - y_min + 1)
        if total > MAX_TILES_PER_BBOX:
            return json.dumps(
                {
                    "error": (
                        f"Requested bbox covers {total} tiles at zoom {z} (max {MAX_TILES_PER_BBOX}). "
                        "Lower zoom or narrow bbox."
                    )
                }
            )
        features = []
        for ty in range(y_min, y_max + 1):
            for tx in range(x_min, x_max + 1):
                meta = _tile_metadata(tx, ty, z)
                tb = _tile_to_bbox(tx, ty, z)
                features.append(
                    {
                        "type": "Feature",
                        "geometry": mapping(box(tb[0], tb[1], tb[2], tb[3])),
                        "properties": meta,
                    }
                )
        return json.dumps(
            {
                "type": "FeatureCollection",
                "features": features,
                "properties": {
                    "operation": "slippy_tile_convert",
                    "mode": "bbox_grid",
                    "zoom": z,
                    "x_range": [x_min, x_max],
                    "y_range": [y_min, y_max],
                    "tile_count": len(features),
                },
            },
            indent=2,
        )

    if quadkey is not None and str(quadkey).strip():
        qk = str(quadkey).strip()
        if not (1 <= len(qk) <= 22) or any(ch not in "0123" for ch in qk):
            return json.dumps({"error": f"Invalid quadkey '{quadkey}'. Must be 1-22 digits in 0..3."})
        tx, ty, tz = _quadkey_to_tile(qk)
        return json.dumps(
            {
                "operation": "slippy_tile_convert",
                "mode": "decode_quadkey",
                **_tile_metadata(tx, ty, tz),
            },
            indent=2,
        )

    if x is not None and y is not None:
        tx, ty = int(x), int(y)
        limit = 1 << z
        if not (0 <= tx < limit and 0 <= ty < limit):
            return json.dumps({"error": f"Tile x/y out of range [0, {limit - 1}] for zoom {z}."})
        return json.dumps(
            {
                "operation": "slippy_tile_convert",
                "mode": "decode_xyz",
                **_tile_metadata(tx, ty, z),
            },
            indent=2,
        )

    if lat is not None and lon is not None:
        if not is_valid_lat_lon(float(lat), float(lon)):
            return json.dumps({"error": "lat/lon coordinates out of WGS84 bounds."})
        tx, ty = _lat_lon_to_tile(float(lat), float(lon), z)
        return json.dumps(
            {
                "operation": "slippy_tile_convert",
                "mode": "encode_lat_lon",
                **_tile_metadata(tx, ty, z),
            },
            indent=2,
        )

    return json.dumps(
        {"error": "Provide (lat, lon), (x, y, zoom), quadkey, or bbox."}
    )
