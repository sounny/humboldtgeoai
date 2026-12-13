"""Planetary Geodesy & Grid Reference Toolbox.

- planetary_geodesy: geodesic distance, azimuth, destination, and polygon/line measurement on other worlds
  (Mercury, Venus, Moon, Mars, Galilean moons, Titan, Pluto, Charon) plus Earth, using IAU WGCCRE 2015 reference
  radii (Archinal et al. 2018): Mars as a biaxial ellipsoid, other bodies as mean-radius spheres.
- grid_reference_convert: MGRS, UTM, and Maidenhead grid locators (encode and decode) with the standard Norway and
  Svalbard UTM zone exceptions.

Pure geometry on caller-supplied coordinates. Nothing is fabricated.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from pyproj import Geod, Proj, Transformer
from shapely.geometry import shape

from humboldt_geoai.tool_common import (
    error_json as _err,
    features_of as _features_of,
    geodesic_polygon_area_m2,
    geometry_parts,
    round_or_none as _clean,
)
from humboldt_geoai.validation import is_valid_lat_lon, load_geojson_input

__all__ = ["planetary_geodesy", "grid_reference_convert", "register_tools"]

_EPS = 1e-12
_METERS_PER_KM = 1000.0
_MAX_PAIRS = 5000

# name -> (equatorial radius m, polar radius m, source note)
_BODIES: Dict[str, Tuple[float, float, str]] = {
    "mercury": (2439400.0, 2439400.0, "IAU WGCCRE 2015 mean radius sphere"),
    "venus": (6051800.0, 6051800.0, "IAU WGCCRE 2015 sphere"),
    "earth": (6378137.0, 6356752.314245, "WGS84 ellipsoid"),
    "moon": (1737400.0, 1737400.0, "IAU WGCCRE 2015 mean radius sphere"),
    "mars": (3396190.0, 3376200.0, "IAU WGCCRE 2015 biaxial ellipsoid (a=3396.19 km, c=3376.20 km)"),
    "io": (1821490.0, 1821490.0, "IAU WGCCRE 2015 mean radius sphere"),
    "europa": (1560800.0, 1560800.0, "IAU WGCCRE 2015 mean radius sphere"),
    "ganymede": (2631200.0, 2631200.0, "IAU WGCCRE 2015 mean radius sphere"),
    "callisto": (2410300.0, 2410300.0, "IAU WGCCRE 2015 mean radius sphere"),
    "titan": (2575150.0, 2575150.0, "IAU WGCCRE 2015 mean radius sphere"),
    "pluto": (1188300.0, 1188300.0, "IAU WGCCRE 2015 mean radius sphere"),
    "charon": (606000.0, 606000.0, "IAU WGCCRE 2015 mean radius sphere"),
}
_OPERATIONS = ("body_info", "distance", "destination", "area_length")


# ---------------------------------------------------------------------------
# planetary_geodesy
# ---------------------------------------------------------------------------


def _surface_area_m2(a: float, b: float) -> float:
    ecc2 = 1.0 - (b * b) / (a * a)
    if ecc2 < _EPS:
        return 4.0 * math.pi * a * a
    ecc = math.sqrt(ecc2)
    return 2.0 * math.pi * a * a * (1.0 + (1.0 - ecc2) / ecc * math.atanh(ecc))


def _body_info(body: str, geod: Geod, a: float, b: float, note: str) -> Dict[str, Any]:
    meridian = 4.0 * geod.inv(0.0, 0.0, 0.0, 90.0)[2]
    return {
        "body": body,
        "reference": note,
        "equatorial_radius_km": _clean(a / _METERS_PER_KM, 4),
        "polar_radius_km": _clean(b / _METERS_PER_KM, 4),
        "mean_radius_km": _clean((2.0 * a + b) / 3.0 / _METERS_PER_KM, 4),
        "flattening": _clean((a - b) / a, 8),
        "equatorial_circumference_km": _clean(2.0 * math.pi * a / _METERS_PER_KM, 3),
        "meridional_circumference_km": _clean(meridian / _METERS_PER_KM, 3),
        "surface_area_km2": _clean(_surface_area_m2(a, b) / _METERS_PER_KM**2, 1),
        "volume_km3": _clean(4.0 / 3.0 * math.pi * a * a * b / _METERS_PER_KM**3, 1),
    }


def _parse_pairs(coordinates: Any, width: int) -> List[List[float]]:
    rows: List[Any]
    if isinstance(coordinates, str):
        rows = [re.split(r"[,\s]+", line.strip()) for line in re.split(r"[;\n]", coordinates) if line.strip()]
    else:
        rows = list(coordinates or [])
        if rows and not isinstance(rows[0], (list, tuple)):
            rows = [rows]
    parsed = []
    for row in rows:
        if len(row) != width:
            raise ValueError(f"Each coordinate row needs {width} numbers; got {list(row)}.")
        parsed.append([float(v) for v in row])
    if not parsed:
        raise ValueError("coordinates are required for this operation.")
    if len(parsed) > _MAX_PAIRS:
        raise ValueError(f"At most {_MAX_PAIRS} coordinate rows are supported.")
    return parsed


def _check_latlon(lat: float, lon: float) -> None:
    if not is_valid_lat_lon(lat, lon):
        raise ValueError(f"Coordinate ({lat}, {lon}) is out of range (-90<=lat<=90, -180<=lon<=180).")


def _distance_rows(geod: Geod, coordinates: Any) -> List[Dict[str, Any]]:
    rows = []
    for lat1, lon1, lat2, lon2 in _parse_pairs(coordinates, 4):
        _check_latlon(lat1, lon1)
        _check_latlon(lat2, lon2)
        fwd, back, dist = geod.inv(lon1, lat1, lon2, lat2)
        rows.append(
            {
                "from": [lat1, lon1],
                "to": [lat2, lon2],
                "distance_km": _clean(dist / _METERS_PER_KM, 6),
                "forward_azimuth_deg": _clean(fwd % 360.0, 4),
                "back_azimuth_deg": _clean(back % 360.0, 4),
            }
        )
    return rows


def _destination(
    geod: Geod, coordinates: Any, azimuth_deg: Optional[float], distance_km: Optional[float]
) -> Dict[str, Any]:
    if azimuth_deg is None or distance_km is None:
        raise ValueError("destination requires azimuth_deg and distance_km.")
    ((lat, lon),) = _parse_pairs(coordinates, 2)
    _check_latlon(lat, lon)
    lon2, lat2, back = geod.fwd(lon, lat, float(azimuth_deg), float(distance_km) * _METERS_PER_KM)
    return {
        "origin": [lat, lon],
        "azimuth_deg": float(azimuth_deg) % 360.0,
        "distance_km": float(distance_km),
        "destination": [_clean(lat2, 7), _clean(((lon2 + 180.0) % 360.0) - 180.0, 7)],
        "back_azimuth_deg": _clean(back % 360.0, 4),
    }


def _measure_features(geod: Geod, geojson_data: Any) -> Dict[str, Any]:
    out_features = []
    for feat in _features_of(load_geojson_input(geojson_data)):
        geom = shape(feat["geometry"]) if feat.get("geometry") else None
        if geom is None or geom.is_empty:
            continue
        props = dict(feat.get("properties") or {})
        if geom.geom_type in ("Polygon", "MultiPolygon"):
            props["area_km2"] = _clean(geodesic_polygon_area_m2(geod, geom) / _METERS_PER_KM**2, 6)
            props["perimeter_km"] = _clean(
                sum(geod.geometry_length(p.boundary) for p in geometry_parts(geom)) / _METERS_PER_KM, 6
            )
        elif geom.geom_type in ("LineString", "MultiLineString"):
            props["length_km"] = _clean(geod.geometry_length(geom) / _METERS_PER_KM, 6)
        out_features.append({"type": "Feature", "geometry": feat["geometry"], "properties": props})
    if not out_features:
        raise ValueError("No valid geometries found to measure.")
    return {"type": "FeatureCollection", "features": out_features}


def planetary_geodesy(
    body: str,
    operation: str = "distance",
    coordinates: Any = None,
    geojson_data: Union[str, Dict[str, Any], None] = None,
    azimuth_deg: Optional[float] = None,
    distance_km: Optional[float] = None,
) -> str:
    """Geodesy on Earth and other solar-system bodies using IAU WGCCRE 2015 reference radii.

    operation: 'body_info' (radii, flattening, circumference, area, volume), 'distance' (rows of
    [lat1, lon1, lat2, lon2]; geodesic distance and azimuths), 'destination' (origin [lat, lon] + azimuth_deg +
    distance_km), or 'area_length' (geodesic area/perimeter/length of GeoJSON on the body). Latitudes are geodetic
    (equal to planetocentric on spheres); longitudes are east-positive. Mars uses a biaxial ellipsoid; other bodies
    use mean-radius spheres, so results are reference-surface values, not topography-corrected.
    """
    name = (body or "").strip().lower()
    kind = (operation or "distance").strip().lower()
    if name not in _BODIES:
        return _err(f"Unknown body '{body}'. Supported: {sorted(_BODIES)}.")
    if kind not in _OPERATIONS:
        return _err(f"operation must be one of {list(_OPERATIONS)}.")
    a, b, note = _BODIES[name]
    geod = Geod(a=a, b=b)
    try:
        if kind == "body_info":
            return json.dumps({"operation": "planetary_geodesy", **_body_info(name, geod, a, b, note)}, indent=2)
        if kind == "distance":
            result: Dict[str, Any] = {"results": _distance_rows(geod, coordinates)}
        elif kind == "destination":
            result = _destination(geod, coordinates, azimuth_deg, distance_km)
        else:
            fc = _measure_features(geod, geojson_data)
            fc["properties"] = {"operation": "planetary_geodesy", "body": name, "reference": note, "measure": kind}
            return json.dumps(fc, indent=2)
    except (ValueError, TypeError) as exc:
        return _err(str(exc))
    return json.dumps({"operation": "planetary_geodesy", "body": name, "reference": note, **result}, indent=2)


# ---------------------------------------------------------------------------
# grid_reference_convert
# ---------------------------------------------------------------------------

_BAND_LETTERS = "CDEFGHJKLMNPQRSTUVWX"
_COLUMN_SETS = ("ABCDEFGH", "JKLMNPQR", "STUVWXYZ")
_ROW_LETTERS = "ABCDEFGHJKLMNPQRSTUV"
_BAND_HEIGHT_DEG = 8.0
_MIN_MGRS_LAT = -80.0
_MAX_MGRS_LAT = 84.0
_ROW_CYCLE_M = 2_000_000.0
_SQUARE_M = 100_000.0
_MAX_MGRS_DIGITS = 5
_ZONE_WIDTH_DEG = 6.0
_MAIDENHEAD_MAX_CHARS = 10
_MAX_UTM_ZONE = 60
_NORWAY_LAT_MIN = 56.0
_NORWAY_LAT_MAX = 64.0
_NORWAY_LON_MIN = 3.0
_NORWAY_LON_MAX = 12.0
_SVALBARD_LAT_MIN = 72.0
_MGRS_PATTERN = re.compile(r"^(\d{1,2})([C-HJ-NP-X])([A-HJ-NP-Z])([A-HJ-NP-V])(\d*)$")
_UTM_PATTERN = re.compile(r"^(\d{1,2})\s*([NS])\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)$", re.IGNORECASE)


def _utm_zone(lat: float, lon: float) -> int:
    zone = min(int((lon + 180.0) // _ZONE_WIDTH_DEG) + 1, _MAX_UTM_ZONE)
    if _NORWAY_LAT_MIN <= lat < _NORWAY_LAT_MAX and _NORWAY_LON_MIN <= lon < _NORWAY_LON_MAX:
        return 32
    if lat >= _SVALBARD_LAT_MIN and lon >= 0.0:
        for upper, replacement in ((9.0, 31), (21.0, 33), (33.0, 35), (42.0, 37)):
            if lon < upper:
                return replacement
    return zone


def _utm_epsg(zone: int, north: bool) -> int:
    return (32600 if north else 32700) + zone


def _utm_from_latlon(lat: float, lon: float) -> Tuple[int, bool, float, float]:
    zone = _utm_zone(lat, lon)
    north = lat >= 0
    fwd = Transformer.from_crs("EPSG:4326", f"EPSG:{_utm_epsg(zone, north)}", always_xy=True)
    easting, northing = fwd.transform(lon, lat)
    return zone, north, float(easting), float(northing)


def _latlon_from_utm(zone: int, north: bool, easting: float, northing: float) -> Tuple[float, float]:
    inv = Transformer.from_crs(f"EPSG:{_utm_epsg(zone, north)}", "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(easting, northing)
    return float(lat), float(lon)


def _lat_band(lat: float) -> str:
    return _BAND_LETTERS[min(int((lat - _MIN_MGRS_LAT) // _BAND_HEIGHT_DEG), len(_BAND_LETTERS) - 1)]


def _mgrs_encode(lat: float, lon: float, digits: int) -> Dict[str, Any]:
    if not _MIN_MGRS_LAT <= lat <= _MAX_MGRS_LAT:
        raise ValueError("MGRS is defined for latitudes -80 to 84 (use UPS for polar regions).")
    zone, north, easting, northing = _utm_from_latlon(lat, lon)
    col_letters = _COLUMN_SETS[(zone - 1) % 3]
    col = col_letters[int(easting // _SQUARE_M) - 1]
    row_offset = 5 if zone % 2 == 0 else 0
    row = _ROW_LETTERS[(int(northing // _SQUARE_M) + row_offset) % len(_ROW_LETTERS)]
    e_in = int(easting % _SQUARE_M)
    n_in = int(northing % _SQUARE_M)
    step = 10 ** (_MAX_MGRS_DIGITS - digits)
    e_txt = str(e_in // step).zfill(digits) if digits else ""
    n_txt = str(n_in // step).zfill(digits) if digits else ""
    band = _lat_band(lat)
    return {
        "mgrs": f"{zone:02d}{band}{col}{row}{e_txt}{n_txt}",
        "mgrs_spaced": f"{zone:02d}{band} {col}{row} {e_txt} {n_txt}".strip(),
        "grid_zone_designator": f"{zone:02d}{band}",
        "hundred_km_square": f"{col}{row}",
        "precision_digits": digits,
        "cell_size_m": float(step),
        "utm": {"zone": zone, "hemisphere": "N" if north else "S", "easting": round(easting, 3),
                "northing": round(northing, 3)},
    }


def _band_min_northing(band: str, zone: int) -> float:
    south_lat = _MIN_MGRS_LAT + _BAND_HEIGHT_DEG * _BAND_LETTERS.index(band)
    north = band >= "N"
    center = (zone - 1) * _ZONE_WIDTH_DEG - 180.0 + _ZONE_WIDTH_DEG / 2.0
    fwd = Transformer.from_crs("EPSG:4326", f"EPSG:{_utm_epsg(zone, north)}", always_xy=True)
    return min(fwd.transform(center + dx, south_lat)[1] for dx in (-_ZONE_WIDTH_DEG / 2.0, 0.0, _ZONE_WIDTH_DEG / 2.0))


def _mgrs_decode(code: str) -> Dict[str, Any]:
    match = _MGRS_PATTERN.match(re.sub(r"\s+", "", code or "").upper())
    if not match:
        raise ValueError("Invalid MGRS reference (expected e.g. '31UDQ4825111932').")
    zone = int(match.group(1))
    band, col, row, digits_txt = match.group(2), match.group(3), match.group(4), match.group(5)
    if not 1 <= zone <= _MAX_UTM_ZONE:
        raise ValueError("MGRS zone must be 1-60.")
    if len(digits_txt) % 2 or len(digits_txt) > 2 * _MAX_MGRS_DIGITS:
        raise ValueError("MGRS numeric part must have an even number of digits (0-10).")
    col_letters = _COLUMN_SETS[(zone - 1) % 3]
    if col not in col_letters:
        raise ValueError(f"Column letter '{col}' is not valid for zone {zone} (expected one of {col_letters}).")
    digits = len(digits_txt) // 2
    step = 10 ** (_MAX_MGRS_DIGITS - digits)
    easting = (col_letters.index(col) + 1) * _SQUARE_M + (int(digits_txt[:digits]) * step if digits else 0)
    row_offset = 5 if zone % 2 == 0 else 0
    base = ((_ROW_LETTERS.index(row) - row_offset) % len(_ROW_LETTERS)) * _SQUARE_M
    northing = base + (int(digits_txt[digits:]) * step if digits else 0)
    min_north = _band_min_northing(band, zone)
    while northing < min_north - 1.0:
        northing += _ROW_CYCLE_M
    north = band >= "N"
    lat, lon = _latlon_from_utm(zone, north, easting, northing)
    c_lat, c_lon = _latlon_from_utm(zone, north, easting + step / 2.0, northing + step / 2.0)
    return {
        "mgrs": f"{zone:02d}{band}{col}{row}{digits_txt}",
        "south_west_corner": {"latitude": _clean(lat, 8), "longitude": _clean(lon, 8)},
        "cell_center": {"latitude": _clean(c_lat, 8), "longitude": _clean(c_lon, 8)},
        "cell_size_m": float(step),
        "utm": {"zone": zone, "hemisphere": "N" if north else "S", "easting": easting, "northing": northing},
    }


def _utm_encode(lat: float, lon: float) -> Dict[str, Any]:
    zone, north, easting, northing = _utm_from_latlon(lat, lon)
    factors = Proj(f"EPSG:{_utm_epsg(zone, north)}").get_factors(lon, lat)
    return {
        "utm": f"{zone}{'N' if north else 'S'} {easting:.2f} {northing:.2f}",
        "zone": zone,
        "hemisphere": "N" if north else "S",
        "easting_m": _clean(easting, 3),
        "northing_m": _clean(northing, 3),
        "point_scale_factor": _clean(factors.meridional_scale, 8),
        "grid_convergence_deg": _clean(factors.meridian_convergence, 6),
    }


def _utm_decode(code: str) -> Dict[str, Any]:
    match = _UTM_PATTERN.match((code or "").strip())
    if not match:
        raise ValueError("Invalid UTM reference (expected e.g. '31N 448251 5411932').")
    zone, north = int(match.group(1)), match.group(2).upper() == "N"
    if not 1 <= zone <= _MAX_UTM_ZONE:
        raise ValueError("UTM zone must be 1-60.")
    lat, lon = _latlon_from_utm(zone, north, float(match.group(3)), float(match.group(4)))
    return {"zone": zone, "hemisphere": "N" if north else "S", "latitude": _clean(lat, 8), "longitude": _clean(lon, 8)}


_MH_DIVISIONS = (18.0, 10.0, 24.0, 10.0, 24.0)
_MH_BASES = ("A", "0", "a", "0", "a")
_MH_LEVELS = len(_MH_DIVISIONS)


def _maidenhead_sizes() -> List[Tuple[float, float]]:
    """Cell (width_deg, height_deg) for each locator level: field 20x10, then subdivided by 10, 24, 10, 24."""
    sizes = [(20.0, 10.0)]
    for division in _MH_DIVISIONS[1:]:
        sizes.append((sizes[-1][0] / division, sizes[-1][1] / division))
    return sizes


def _maidenhead_encode(lat: float, lon: float, chars: int) -> Dict[str, Any]:
    if chars < 2 or chars > _MAIDENHEAD_MAX_CHARS or chars % 2:
        raise ValueError("Maidenhead precision must be an even number of characters from 2 to 10.")
    x = min(lon + 180.0, 360.0 - 1e-9)
    y = min(lat + 90.0, 180.0 - 1e-9)
    out = []
    for level, (width, height) in enumerate(_maidenhead_sizes()[: chars // 2]):
        ix, iy = int(x // width), int(y // height)
        out.append(chr(ord(_MH_BASES[level]) + ix) + chr(ord(_MH_BASES[level]) + iy))
        x, y = x - ix * width, y - iy * height
    return {"locator": "".join(out), "precision_chars": chars}


_MAIDENHEAD_PATTERN = re.compile(r"^[A-Ra-r]{2}(\d\d([A-Xa-x]{2}(\d\d([A-Xa-x]{2})?)?)?)?$")


def _maidenhead_decode(code: str) -> Dict[str, Any]:
    text = (code or "").strip()
    if not _MAIDENHEAD_PATTERN.match(text):
        raise ValueError("Invalid Maidenhead locator (expected 2, 4, 6, 8, or 10 characters, e.g. 'JN38vn').")
    lon, lat = -180.0, -90.0
    sizes = _maidenhead_sizes()
    canonical = []
    for level in range(len(text) // 2):
        width, height = sizes[level]
        pair = text[2 * level : 2 * level + 2]
        pair = pair.upper() if level == 0 else pair.lower()
        lon += (ord(pair[0]) - ord(_MH_BASES[level])) * width
        lat += (ord(pair[1]) - ord(_MH_BASES[level])) * height
        canonical.append(pair)
    width, height = sizes[len(text) // 2 - 1]
    return {
        "locator": "".join(canonical),
        "south_west_corner": {"latitude": _clean(lat, 8), "longitude": _clean(lon, 8)},
        "cell_center": {"latitude": _clean(lat + height / 2.0, 8), "longitude": _clean(lon + width / 2.0, 8)},
        "cell_size_deg": {"longitude": width, "latitude": height},
    }


def _encode_dispatch(system: str, lat: float, lon: float, precision: int) -> Dict[str, Any]:
    if system == "mgrs":
        if precision < 0 or precision > _MAX_MGRS_DIGITS:
            raise ValueError("MGRS precision must be 0-5 digits per axis.")
        return _mgrs_encode(lat, lon, precision)
    if system == "utm":
        return _utm_encode(lat, lon)
    return _maidenhead_encode(lat, lon, precision)


def grid_reference_convert(
    system: str,
    operation: str = "encode",
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    code: Optional[str] = None,
    precision: Optional[int] = None,
) -> str:
    """Convert between WGS84 lat/lon and MGRS, UTM, or Maidenhead grid references.

    system 'mgrs': precision = digits per axis 0-5 (default 5 = 1 m); decode returns the cell corner/center.
    system 'utm': code format '31N 448251 5411932' (zone, hemisphere N/S, easting m, northing m); encode adds point
    scale factor and grid convergence. system 'maidenhead': precision = characters 2-10 (default 6); locators
    like 'JN38vn'. Applies the Norway (32V) and Svalbard (31X/33X/35X/37X) UTM zone exceptions.
    """
    kind = (system or "").strip().lower()
    op = (operation or "encode").strip().lower()
    if kind not in ("mgrs", "utm", "maidenhead"):
        return _err("system must be 'mgrs', 'utm', or 'maidenhead'.")
    if op not in ("encode", "decode"):
        return _err("operation must be 'encode' or 'decode'.")
    decoders: Dict[str, Callable[[str], Dict[str, Any]]] = {
        "mgrs": _mgrs_decode,
        "utm": _utm_decode,
        "maidenhead": _maidenhead_decode,
    }
    try:
        if op == "decode":
            if not code:
                raise ValueError("`code` is required for decode.")
            result = decoders[kind](code)
        else:
            if latitude is None or longitude is None:
                raise ValueError("latitude and longitude are required for encode.")
            _check_latlon(float(latitude), float(longitude))
            default = _MAX_MGRS_DIGITS if kind == "mgrs" else 6
            prec = default if precision is None else int(precision)
            result = _encode_dispatch(kind, float(latitude), float(longitude), prec)
    except (ValueError, TypeError) as exc:
        return _err(str(exc))
    return json.dumps({"operation": "grid_reference_convert", "system": kind, "mode": op, **result}, indent=2)


def register_tools(registry: Any) -> None:
    """Register this toolbox's tools on a ToolRegistry."""
    registry.register_tool(
        name="planetary_geodesy",
        description="Geodesic distance, azimuth, destination, and area/length on Earth, Moon, Mars, Mercury, Venus, "
        "Galilean moons, Titan, Pluto, or Charon using IAU 2015 reference radii",
        parameters={
            "type": "object",
            "properties": {
                "body": {"type": "string", "enum": sorted(_BODIES), "description": "Solar-system body"},
                "operation": {"type": "string", "enum": list(_OPERATIONS), "default": "distance"},
                "coordinates": {
                    "description": "distance: rows of [lat1, lon1, lat2, lon2]; destination: [lat, lon] (text or array)"
                },
                "geojson": {"description": "area_length: GeoJSON polygons/lines, path, or @layer handle"},
                "azimuth_deg": {"type": "number", "description": "destination: bearing clockwise from north"},
                "distance_km": {"type": "number", "description": "destination: distance along the surface"},
            },
            "required": ["body"],
        },
        handler=lambda args: planetary_geodesy(
            str(args.get("body", "")),
            str(args.get("operation", "distance")),
            args.get("coordinates"),
            args.get("geojson"),
            float(args["azimuth_deg"]) if args.get("azimuth_deg") is not None else None,
            float(args["distance_km"]) if args.get("distance_km") is not None else None,
        ),
    )
    registry.register_tool(
        name="grid_reference_convert",
        description="Encode/decode MGRS, UTM, and Maidenhead grid references with Norway/Svalbard zone exceptions",
        parameters={
            "type": "object",
            "properties": {
                "system": {"type": "string", "enum": ["mgrs", "utm", "maidenhead"]},
                "operation": {"type": "string", "enum": ["encode", "decode"], "default": "encode"},
                "latitude": {"type": "number"},
                "longitude": {"type": "number"},
                "code": {"type": "string", "description": "Reference to decode, e.g. '31UDQ4825111932'"},
                "precision": {
                    "type": "integer",
                    "description": "MGRS digits per axis (0-5) or Maidenhead chars (2-10)",
                },
            },
            "required": ["system"],
        },
        handler=lambda args: grid_reference_convert(
            str(args.get("system", "")),
            str(args.get("operation", "encode")),
            float(args["latitude"]) if args.get("latitude") is not None else None,
            float(args["longitude"]) if args.get("longitude") is not None else None,
            args.get("code"),
            int(args["precision"]) if args.get("precision") is not None else None,
        ),
    )
