"""OpenArcGIS Geodesy, Projections & Geometric Measurements Toolbox.

Recreates ArcGIS projection and measurement capabilities on open standards (PyProj, Shapely):
- reproject_geometry: Transform coordinates across any EPSG code (e.g., EPSG:4326 -> EPSG:3857, UTM, State Plane).
- detect_optimal_utm: Automatically determine the optimal WGS84 UTM zone EPSG code for any lat/lon.
- calculate_geodesic_geometry: Ellipsoidal WGS84 polygon surface area (including interior holes) and line lengths.
- calculate_azimuth_bearing: Geodesic forward and reverse azimuths between coordinate pairs.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Union

from pyproj import Geod, Transformer
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import orient, transform

from validation import detect_utm_epsg, is_valid_lat_lon, load_geojson_input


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
