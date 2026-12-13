"""Live Context & Open Data Toolbox.

Queries authoritative open services with zero API keys:
- query_gbif_occurrences: GBIF species occurrence records (biodiversity observations).
- query_wikipedia_nearby: Wikipedia GeoSearch articles around a point (optional intro extracts).
- query_live_aircraft: real-time ADS-B aircraft in a bbox (OpenSky anonymous, adsb.lol fallback).
- query_world_bank_indicator: World Bank indicator values by country and year.
- query_us_census_geography: US Census Geocoder state/county/tract/block geography for a coordinate.

Each tool splits into an HTTP layer (`_fetch_*`) and pure `_parse_*` / `_build_*` functions that are tested
on real captured payloads. Upstream failures return an explicit `{"error": ...}` payload; nothing is fabricated.
"""

from __future__ import annotations

import functools
import json
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests

from humboldt_geoai.validation import haversine_km, is_valid_lat_lon

__all__ = [
    "query_gbif_occurrences", "query_wikipedia_nearby", "query_live_aircraft",
    "query_world_bank_indicator", "query_us_census_geography", "register_tools",
]

USER_AGENT = "Humboldt-GeoAI/0.7 (https://github.com/sounny/humboldtgeoai)"
BBOX_LENGTH = 4
FETCH_ERRORS = (requests.RequestException, ValueError)

GBIF_OCCURRENCE_URL = "https://api.gbif.org/v1/occurrence/search"
GBIF_MATCH_URL = "https://api.gbif.org/v1/species/match"
GBIF_MAX_PAGE = 300
GBIF_DEFAULT_LIMIT = 100
GBIF_ACCEPTED_MATCH_TYPES = ("EXACT", "FUZZY")
GBIF_YEAR_PATTERN = re.compile(r"^\d{4}(,\d{4})?$")

WIKI_API_TEMPLATE = "https://{language}.wikipedia.org/w/api.php"
WIKI_PAGE_TEMPLATE = "https://{language}.wikipedia.org/?curid={pageid}"
WIKI_LANGUAGE_PATTERN = re.compile(r"^[a-z]{2,3}(-[a-z]+)?$")
WIKI_MIN_RADIUS_M = 10
WIKI_MAX_RADIUS_M = 10000
WIKI_DEFAULT_RADIUS_M = 1000
WIKI_MAX_LIMIT = 500
WIKI_DEFAULT_LIMIT = 50
WIKI_EXTRACT_BATCH = 20
WIKI_EXTRACT_MAX_CHARS = 600

OPENSKY_URL = "https://opensky-network.org/api/states/all"
ADSB_LOL_URL_TEMPLATE = "https://api.adsb.lol/v2/point/{lat:.5f}/{lon:.5f}/{radius_nm}"
AIRCRAFT_SOURCES = ("auto", "opensky", "adsb.lol")
AIRCRAFT_DEFAULT_LIMIT = 500
AIRCRAFT_MAX_LIMIT = 2000
ADSB_MAX_RADIUS_NM = 250
KM_PER_NAUTICAL_MILE = 1.852
FEET_TO_METERS = 0.3048
KNOTS_TO_MS = 0.514444
FPM_TO_MS = 0.00508
EPOCH_MS_THRESHOLD = 100_000_000_000
OPENSKY_MIN_FIELDS = 17
OPENSKY_LICENSE = "OpenSky Network anonymous access (rate limited, research and non-commercial use)"
ADSB_LOL_LICENSE = "adsb.lol open data (ODbL 1.0), attribution required"

WB_BASE_URL = "https://api.worldbank.org/v2"
WB_PAGE_SIZE = 1000
WB_MAX_PAGES = 20
WB_MAX_ROWS = 20000
WB_DEFAULT_LIMIT = 1000
WB_INDICATOR_PATTERN = re.compile(r"^[A-Za-z0-9._]+$")
WB_COUNTRY_PATTERN = re.compile(r"^[A-Za-z]{2,3}(;[A-Za-z]{2,3})*$")
WB_YEAR_PATTERN = re.compile(r"^\d{4}(:\d{4})?$")
WB_JOIN_HINT = (
    "Join rows to geoBoundaries ADM0 polygons with the attribute_join tool: use the row property 'iso3' as "
    "the table key and the geoBoundaries feature property 'shapeGroup' (ISO 3166-1 alpha-3) as the layer "
    "key. Rows with is_aggregate=true (regions, income groups, World) have no polygon and will not join; "
    "filter them out first."
)

CENSUS_URL = "https://geocoding.geo.census.gov/geocoder/geographies/coordinates"
CENSUS_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")
CENSUS_DEFAULT_BENCHMARK = "Public_AR_Current"
CENSUS_DEFAULT_VINTAGE = "Current_Current"
CENSUS_LAYER_PATTERNS = {
    "state": re.compile(r"^States$"), "county": re.compile(r"^Counties$"),
    "tract": re.compile(r"^Census Tracts$"), "block": re.compile(r"^(\d{4} )?Census Blocks$"),
}


class LiveContextError(Exception):
    """Raised when an upstream service answers with an unusable or error payload."""


def _error(message: str) -> str:
    return json.dumps({"error": message}, indent=2)


def _fetch_json(url: str, params: Optional[Dict[str, Any]], timeout: float) -> Any:
    """HTTP GET returning parsed JSON; raises requests.RequestException or ValueError."""
    resp = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _to_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _clamp_int(value: Any, low: int, high: int, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def _utc_iso(epoch_seconds: Any, age_seconds: Any = 0.0) -> Optional[str]:
    """Format epoch seconds (minus an optional age) as UTC ISO text; None when either is unusable."""
    number, age = _to_float(epoch_seconds), _to_float(age_seconds)
    if number is None or age is None:
        return None
    return datetime.fromtimestamp(number - age, tz=timezone.utc).isoformat(timespec="seconds")


def _coerce_lat_lon(lat: Any, lon: Any) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    lat_f, lon_f = _to_float(lat), _to_float(lon)
    if lat_f is None or lon_f is None or not is_valid_lat_lon(lat_f, lon_f):
        return None, None, "lat/lon must be finite numbers within WGS84 bounds."
    return lat_f, lon_f, None


def _validate_bbox(bbox: Any) -> Optional[str]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != BBOX_LENGTH:
        return "bbox must be [min_lon, min_lat, max_lon, max_lat]."
    values = [_to_float(v) for v in bbox]
    if any(v is None for v in values):
        return "bbox values must be finite numbers."
    min_lon, min_lat, max_lon, max_lat = values
    if not (is_valid_lat_lon(min_lat, min_lon) and is_valid_lat_lon(max_lat, max_lon)):
        return "bbox coordinates out of WGS84 bounds."
    if min_lon >= max_lon or min_lat >= max_lat:
        return "bbox must satisfy min_lon < max_lon and min_lat < max_lat."
    return None


def _feature_collection(features: List[Dict[str, Any]], properties: Dict[str, Any]) -> Dict[str, Any]:
    return {"type": "FeatureCollection", "features": features, "properties": properties}


def _point_feature(lon: float, lat: float, properties: Dict[str, Any]) -> Dict[str, Any]:
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]}, "properties": properties}


# --- 1. GBIF occurrences ---
def _gbif_polygon_wkt(bbox: List[float]) -> str:
    """Return a counter-clockwise WKT POLYGON ring (GBIF requires CCW exterior rings)."""
    x0, y0, x1, y1 = (float(v) for v in bbox)
    ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    return "POLYGON((" + ", ".join(f"{x:g} {y:g}" for x, y in ring) + "))"


def _parse_gbif_match(payload: Any) -> Dict[str, Any]:
    """Validate a GBIF /species/match payload and return the resolved taxon summary."""
    if not isinstance(payload, dict):
        raise LiveContextError("GBIF species match returned an unexpected payload.")
    match_type, key = payload.get("matchType"), payload.get("usageKey")
    if match_type not in GBIF_ACCEPTED_MATCH_TYPES or key is None:
        raise LiveContextError(
            f"GBIF could not match the scientific name (matchType={match_type}); check spelling or pass taxon_key."
        )
    return {
        "taxon_key": int(key), "scientific_name": payload.get("scientificName"),
        "canonical_name": payload.get("canonicalName"), "rank": payload.get("rank"),
        "status": payload.get("status"), "confidence": payload.get("confidence"), "match_type": match_type,
    }


def _build_gbif_params(taxon_key: Any, bbox: Any, year: Any, limit: int) -> Dict[str, Any]:
    params: Dict[str, Any] = {"hasCoordinate": "true", "hasGeospatialIssue": "false", "limit": limit}
    if taxon_key is not None:
        params["taxonKey"] = int(taxon_key)
    if bbox is not None:
        params["geometry"] = _gbif_polygon_wkt(bbox)
    if year:
        params["year"] = str(year)
    return params


def _gbif_feature(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    lon, lat = _to_float(record.get("decimalLongitude")), _to_float(record.get("decimalLatitude"))
    if lon is None or lat is None:
        return None
    gbif_id = record.get("gbifID") or (str(record["key"]) if record.get("key") is not None else None)
    props = {
        "gbif_id": gbif_id, "species": record.get("species"), "scientific_name": record.get("scientificName"),
        "taxon_key": record.get("taxonKey"), "basis_of_record": record.get("basisOfRecord"),
        "event_date": record.get("eventDate"), "year": record.get("year"), "country": record.get("country"),
        "dataset_name": record.get("datasetName"), "dataset_key": record.get("datasetKey"),
        "coordinate_uncertainty_m": record.get("coordinateUncertaintyInMeters"), "license": record.get("license"),
        "occurrence_url": f"https://www.gbif.org/occurrence/{gbif_id}" if gbif_id else None,
    }
    return _point_feature(lon, lat, props)


def _build_gbif_collection(payload: Any, match: Optional[Dict[str, Any]], params: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a GBIF occurrence-search payload to a FeatureCollection dict (pure)."""
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise LiveContextError("GBIF occurrence search returned an unexpected payload.")
    features = [f for f in (_gbif_feature(r) for r in payload["results"] if isinstance(r, dict)) if f]
    total = payload.get("count")
    return _feature_collection(features, {
        "operation": "query_gbif_occurrences",
        "data_source": "GBIF Occurrence API (https://api.gbif.org/v1/occurrence/search)",
        "total_matching_records": total, "returned_count": len(features), "page_limit": params.get("limit"),
        "end_of_records": payload.get("endOfRecords"),
        "truncated": bool(isinstance(total, int) and total > len(features)),
        "taxon_match": match, "query": {k: v for k, v in params.items() if k != "limit"},
    })


def _validate_gbif_inputs(name: Optional[str], taxon_key: Any, bbox: Any, year: Any) -> Optional[str]:
    if not (name or taxon_key is not None or bbox is not None):
        return "Provide at least one of scientific_name, taxon_key or bbox."
    if taxon_key is not None and _clamp_int(taxon_key, 0, 2**31, 0) < 1:
        return "taxon_key must be a positive integer."
    bbox_error = _validate_bbox(bbox) if bbox is not None else None
    if bbox_error:
        return bbox_error
    if year and not GBIF_YEAR_PATTERN.match(str(year)):
        return "year must be 'YYYY' or a range 'YYYY,YYYY'."
    return None


def query_gbif_occurrences(
    scientific_name: Optional[str] = None,
    taxon_key: Optional[int] = None,
    bbox: Optional[List[float]] = None,
    year: Optional[str] = None,
    limit: int = GBIF_DEFAULT_LIMIT,
    timeout_seconds: float = 25.0,
) -> str:
    """Search GBIF species occurrence records (georeferenced observations and specimens).

    Data source: GBIF Occurrence API https://api.gbif.org/v1/occurrence/search. A scientific_name is
    resolved to a taxon key with /species/match; bbox is [min_lon, min_lat, max_lon, max_lat]; year is
    'YYYY' or 'YYYY,YYYY'. Only records with coordinates and no geospatial issue flag are returned.
    The page is capped at 300 records; total_matching_records reports the full count.
    """
    err = _validate_gbif_inputs(scientific_name, taxon_key, bbox, year)
    if err:
        return _error(err)
    page = _clamp_int(limit, 1, GBIF_MAX_PAGE, GBIF_DEFAULT_LIMIT)
    try:
        match, key = None, taxon_key
        if scientific_name and key is None:
            match = _parse_gbif_match(_fetch_json(GBIF_MATCH_URL, {"name": scientific_name.strip()}, timeout_seconds))
            key = match["taxon_key"]
        params = _build_gbif_params(key, bbox, year, page)
        payload = _fetch_json(GBIF_OCCURRENCE_URL, params, timeout_seconds)
        return json.dumps(_build_gbif_collection(payload, match, params), indent=2)
    except (*FETCH_ERRORS, LiveContextError) as exc:
        return _error(f"GBIF request failed: {exc}")


# --- 2. Wikipedia GeoSearch ---
def _build_geosearch_params(lat: float, lon: float, radius_m: int, limit: int) -> Dict[str, Any]:
    return {
        "action": "query", "list": "geosearch", "gscoord": f"{lat}|{lon}", "gsradius": radius_m,
        "gslimit": limit, "format": "json", "formatversion": 2,
    }


def _raise_for_mediawiki_error(payload: Any) -> None:
    if not isinstance(payload, dict):
        raise LiveContextError("Wikipedia returned an unexpected payload.")
    api_error = payload.get("error")
    if api_error:
        info = api_error.get("info") if isinstance(api_error, dict) else api_error
        raise LiveContextError(f"Wikipedia API error: {info}")


def _parse_geosearch(payload: Any, language: str) -> List[Dict[str, Any]]:
    """Convert a MediaWiki list=geosearch payload to Point features (pure)."""
    _raise_for_mediawiki_error(payload)
    features = []
    for hit in (payload.get("query") or {}).get("geosearch") or []:
        lon, lat = _to_float(hit.get("lon")), _to_float(hit.get("lat"))
        if lon is None or lat is None:
            continue
        pageid = hit.get("pageid")
        features.append(_point_feature(lon, lat, {
            "title": hit.get("title"), "pageid": pageid, "distance_m": hit.get("dist"),
            "url": WIKI_PAGE_TEMPLATE.format(language=language, pageid=pageid), "language": language,
            "is_primary_coordinate": "primary" in hit,
        }))
    return features


def _build_extract_params(pageids: List[int]) -> Dict[str, Any]:
    return {
        "action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1, "exchars": WIKI_EXTRACT_MAX_CHARS,
        "exlimit": WIKI_EXTRACT_BATCH, "pageids": "|".join(str(p) for p in pageids), "format": "json",
        "formatversion": 2,
    }


def _parse_extracts(payload: Any) -> Dict[int, Optional[str]]:
    """Map pageid -> intro extract text from a prop=extracts payload (pure)."""
    _raise_for_mediawiki_error(payload)
    pages = (payload.get("query") or {}).get("pages") or []
    return {p["pageid"]: p.get("extract") for p in pages if isinstance(p, dict) and "pageid" in p}


def _fetch_wiki_extracts(pageids: List[int], language: str, timeout: float) -> Dict[int, Optional[str]]:
    url = WIKI_API_TEMPLATE.format(language=language)
    extracts: Dict[int, Optional[str]] = {}
    for start in range(0, len(pageids), WIKI_EXTRACT_BATCH):
        batch = pageids[start : start + WIKI_EXTRACT_BATCH]
        extracts.update(_parse_extracts(_fetch_json(url, _build_extract_params(batch), timeout)))
    return extracts


def query_wikipedia_nearby(
    lat: float,
    lon: float,
    radius_m: int = WIKI_DEFAULT_RADIUS_M,
    limit: int = WIKI_DEFAULT_LIMIT,
    language: str = "en",
    include_extracts: bool = False,
    timeout_seconds: float = 20.0,
) -> str:
    """Find Wikipedia articles geotagged near a point, sorted by distance.

    Data source: MediaWiki GeoSearch API (list=geosearch) on {language}.wikipedia.org. radius_m is
    clamped to 10-10000 m and limit to 1-500. include_extracts adds the first-paragraph text
    (prop=extracts, truncated by the API) using batched follow-up requests.
    """
    lat_f, lon_f, err = _coerce_lat_lon(lat, lon)
    if err:
        return _error(err)
    lang = str(language or "").strip().lower()
    if not WIKI_LANGUAGE_PATTERN.match(lang):
        return _error("language must be a Wikipedia language code such as 'en', 'fr' or 'zh-yue'.")
    radius = _clamp_int(radius_m, WIKI_MIN_RADIUS_M, WIKI_MAX_RADIUS_M, WIKI_DEFAULT_RADIUS_M)
    count = _clamp_int(limit, 1, WIKI_MAX_LIMIT, WIKI_DEFAULT_LIMIT)
    url = WIKI_API_TEMPLATE.format(language=lang)
    try:
        payload = _fetch_json(url, _build_geosearch_params(lat_f, lon_f, radius, count), timeout_seconds)
        features = _parse_geosearch(payload, lang)
        if include_extracts and features:
            extracts = _fetch_wiki_extracts([f["properties"]["pageid"] for f in features], lang, timeout_seconds)
            for feature in features:
                feature["properties"]["extract"] = extracts.get(feature["properties"]["pageid"])
    except (*FETCH_ERRORS, LiveContextError) as exc:
        return _error(f"Wikipedia GeoSearch request failed: {exc}")
    return json.dumps(_feature_collection(features, {
        "operation": "query_wikipedia_nearby", "data_source": f"Wikipedia GeoSearch ({url})", "language": lang,
        "center": {"lat": lat_f, "lon": lon_f}, "radius_m": radius, "feature_count": len(features),
        "includes_extracts": bool(include_extracts),
    }), indent=2)


# --- 3. Live aircraft (ADS-B) ---
def _scaled(value: Any, factor: float) -> Optional[float]:
    number = _to_float(value)
    return None if number is None else round(number * factor, 1)


def _parse_opensky_state(state: List[Any]) -> Optional[Dict[str, Any]]:
    """Convert one OpenSky state vector into a Point feature (pure)."""
    if not isinstance(state, list) or len(state) < OPENSKY_MIN_FIELDS:
        return None
    lon, lat, speed_ms = _to_float(state[5]), _to_float(state[6]), _to_float(state[9])
    if lon is None or lat is None:
        return None
    return _point_feature(lon, lat, {
        "icao24": state[0], "callsign": (state[1] or "").strip() or None, "origin_country": state[2],
        "registration": None, "aircraft_type": None, "altitude_baro_m": state[7], "altitude_geo_m": state[13],
        "ground_speed_ms": speed_ms, "ground_speed_knots": _scaled(speed_ms, 1 / KNOTS_TO_MS),
        "heading_deg": state[10], "vertical_rate_ms": state[11], "squawk": state[14], "on_ground": bool(state[8]),
        "time_position_utc": _utc_iso(state[3]), "last_contact_utc": _utc_iso(state[4]),
    })


def _parse_opensky(payload: Any) -> Tuple[Optional[float], List[Dict[str, Any]]]:
    if not isinstance(payload, dict) or "states" not in payload:
        raise LiveContextError("OpenSky returned an unexpected payload.")
    features = [f for f in (_parse_opensky_state(s) for s in payload.get("states") or []) if f]
    return _to_float(payload.get("time")), features


def _parse_adsb_aircraft(record: Dict[str, Any], now_s: Optional[float]) -> Optional[Dict[str, Any]]:
    """Convert one readsb/adsb.lol aircraft record into a Point feature (pure)."""
    lon, lat = _to_float(record.get("lon")), _to_float(record.get("lat"))
    if lon is None or lat is None:
        return None
    alt_baro, speed_kt = record.get("alt_baro"), _to_float(record.get("gs"))
    return _point_feature(lon, lat, {
        "icao24": record.get("hex"), "callsign": (record.get("flight") or "").strip() or None,
        "origin_country": None, "registration": record.get("r"), "aircraft_type": record.get("t"),
        "altitude_baro_m": _scaled(alt_baro, FEET_TO_METERS),
        "altitude_geo_m": _scaled(record.get("alt_geom"), FEET_TO_METERS),
        "ground_speed_ms": _scaled(speed_kt, KNOTS_TO_MS), "ground_speed_knots": speed_kt,
        "heading_deg": record.get("track"), "vertical_rate_ms": _scaled(record.get("baro_rate"), FPM_TO_MS),
        "squawk": record.get("squawk"), "on_ground": alt_baro == "ground",
        "time_position_utc": _utc_iso(now_s, record.get("seen_pos")),
        "last_contact_utc": _utc_iso(now_s, record.get("seen")),
    })


def _parse_adsb(payload: Any) -> Tuple[Optional[float], List[Dict[str, Any]]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("ac"), list):
        raise LiveContextError("adsb.lol returned an unexpected payload.")
    now = _to_float(payload.get("now"))
    now_s = None if now is None else (now / 1000.0 if now > EPOCH_MS_THRESHOLD else now)
    features = [f for f in (_parse_adsb_aircraft(r, now_s) for r in payload["ac"] if isinstance(r, dict)) if f]
    return now_s, features


def _bbox_to_circle(bbox: List[float]) -> Tuple[float, float, int]:
    """Return (center_lat, center_lon, radius_nm) of a circle covering the bbox corners (pure)."""
    x0, y0, x1, y1 = (float(v) for v in bbox)
    c_lat, c_lon = (y0 + y1) / 2.0, (x0 + x1) / 2.0
    radius_km = max(haversine_km(c_lat, c_lon, y, x) for y, x in [(y0, x0), (y0, x1), (y1, x0), (y1, x1)])
    return c_lat, c_lon, max(1, math.ceil(radius_km / KM_PER_NAUTICAL_MILE))


def _fetch_opensky(bbox: List[float], timeout: float) -> Dict[str, Any]:
    x0, y0, x1, y1 = (float(v) for v in bbox)
    params = {"lamin": y0, "lomin": x0, "lamax": y1, "lomax": x1}
    response_time, features = _parse_opensky(_fetch_json(OPENSKY_URL, params, timeout))
    return {
        "name": f"OpenSky Network ({OPENSKY_URL})", "license": OPENSKY_LICENSE, "time": response_time,
        "features": features, "coverage_complete": True,
    }


def _fetch_adsb_lol(bbox: List[float], timeout: float) -> Dict[str, Any]:
    c_lat, c_lon, radius_nm = _bbox_to_circle(bbox)
    clamped = min(radius_nm, ADSB_MAX_RADIUS_NM)
    url = ADSB_LOL_URL_TEMPLATE.format(lat=c_lat, lon=c_lon, radius_nm=clamped)
    response_time, features = _parse_adsb(_fetch_json(url, None, timeout))
    return {
        "name": "adsb.lol (https://api.adsb.lol/v2/point)", "license": ADSB_LOL_LICENSE, "time": response_time,
        "features": features, "coverage_complete": radius_nm <= ADSB_MAX_RADIUS_NM,
        "circle": {"lat": round(c_lat, 5), "lon": round(c_lon, 5), "radius_nm": clamped},
    }


def _collect_aircraft(bbox: List[float], source: str, timeout: float) -> Dict[str, Any]:
    """Fetch live aircraft from the requested source; 'auto' falls back from OpenSky to adsb.lol."""
    if source == "adsb.lol":
        return _fetch_adsb_lol(bbox, timeout)
    if source == "opensky":
        return _fetch_opensky(bbox, timeout)
    try:
        return _fetch_opensky(bbox, timeout)
    except (*FETCH_ERRORS, LiveContextError) as first_exc:
        try:
            result = _fetch_adsb_lol(bbox, timeout)
        except (*FETCH_ERRORS, LiveContextError) as second_exc:
            raise LiveContextError(f"OpenSky failed ({first_exc}); adsb.lol failed ({second_exc})") from second_exc
        result["fallback_reason"] = f"OpenSky anonymous request failed: {first_exc}"
        return result


def _build_aircraft_collection(result: Dict[str, Any], bbox: List[float], limit: int) -> Dict[str, Any]:
    """Post-filter aircraft to the bbox and assemble the FeatureCollection dict (pure)."""
    x0, y0, x1, y1 = (float(v) for v in bbox)
    inside = [f for f in result["features"] if x0 <= f["geometry"]["coordinates"][0] <= x1
              and y0 <= f["geometry"]["coordinates"][1] <= y1]
    kept = inside[:limit]
    properties: Dict[str, Any] = {
        "operation": "query_live_aircraft", "data_source": result["name"], "license": result["license"],
        "response_time_utc": _utc_iso(result["time"]), "bbox": [float(v) for v in bbox],
        "aircraft_in_bbox": len(inside), "returned_count": len(kept), "truncated": len(inside) > len(kept),
        "coverage_complete": result["coverage_complete"],
        "units": "altitude m, speeds m/s (and knots), heading degrees true track, vertical rate m/s",
    }
    properties.update({k: result[k] for k in ("circle", "fallback_reason") if k in result})
    return _feature_collection(kept, properties)


def query_live_aircraft(
    bbox: List[float],
    source: str = "auto",
    limit: int = AIRCRAFT_DEFAULT_LIMIT,
    timeout_seconds: float = 20.0,
) -> str:
    """Get real-time ADS-B aircraft positions inside a bbox [min_lon, min_lat, max_lon, max_lat].

    Data source: OpenSky Network anonymous states API; in 'auto' mode, falls back to the keyless
    adsb.lol point API (bbox converted to a circle, capped at 250 nm, then filtered to the bbox) when
    OpenSky is rate limited or unreachable. The source actually used is reported in data_source.
    """
    err = _validate_bbox(bbox)
    if err:
        return _error(err)
    mode = str(source or "auto").strip().lower()
    if mode not in AIRCRAFT_SOURCES:
        return _error(f"source must be one of: {', '.join(AIRCRAFT_SOURCES)}.")
    cap = _clamp_int(limit, 1, AIRCRAFT_MAX_LIMIT, AIRCRAFT_DEFAULT_LIMIT)
    try:
        result = _collect_aircraft(list(bbox), mode, timeout_seconds)
        return json.dumps(_build_aircraft_collection(result, list(bbox), cap), indent=2)
    except (*FETCH_ERRORS, LiveContextError) as exc:
        return _error(f"Live aircraft request failed: {exc}")


# --- 4. World Bank indicators ---
def _wb_unwrap(payload: Any) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Return (paging meta, records) from a World Bank v2 JSON list, raising on API error payloads."""
    if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
        raise LiveContextError("World Bank API returned an unexpected payload.")
    if "message" in payload[0]:
        details = "; ".join(str(m.get("value")) for m in payload[0]["message"] if isinstance(m, dict))
        raise LiveContextError(f"World Bank API error: {details}")
    return payload[0], next((p for p in payload[1:2] if isinstance(p, list)), [])


def _parse_wb_countries(payload: Any) -> Dict[str, Dict[str, Any]]:
    """Map ISO3/WB code -> region, income level and aggregate flag from /v2/country (pure)."""
    table = {}
    for rec in _wb_unwrap(payload)[1]:
        region = ((rec.get("region") or {}).get("value") or "").strip()
        table[rec.get("id")] = {
            "region": region or None, "income_level": (rec.get("incomeLevel") or {}).get("value"),
            "is_aggregate": region.lower() == "aggregates",
        }
    return table


def _build_wb_row(raw: Dict[str, Any], countries: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    iso3 = raw.get("countryiso3code") or ""
    country = raw.get("country") or {}
    meta = countries.get(iso3) or countries.get(country.get("id")) or {}
    return {
        "iso3": iso3, "country_id": country.get("id"), "country": country.get("value"), "date": raw.get("date"),
        "value": raw.get("value"), "is_aggregate": (not iso3) or bool(meta.get("is_aggregate")),
        "region": meta.get("region"), "income_level": meta.get("income_level"),
    }


def _parse_wb_indicator_meta(payload: Any) -> Dict[str, Any]:
    records = _wb_unwrap(payload)[1]
    rec = records[0] if records else {}
    return {
        "id": rec.get("id"), "name": rec.get("name"), "source": (rec.get("source") or {}).get("value"),
        "source_note": rec.get("sourceNote"), "source_organization": rec.get("sourceOrganization"),
    }


def _build_wb_table(
    indicator: str, meta: Dict[str, Any], rows: List[Dict[str, Any]], paging: Dict[str, Any], query: Dict[str, Any]
) -> Dict[str, Any]:
    """Assemble the World Bank result object (pure)."""
    total = paging.get("total")
    return {
        "operation": "query_world_bank_indicator",
        "data_source": f"World Bank Indicators API v2 ({WB_BASE_URL}/country/.../indicator/{indicator})",
        "indicator": meta, "query": query, "last_updated": paging.get("lastupdated"),
        "total_rows_available": total, "row_count": len(rows),
        "null_value_count": sum(1 for r in rows if r["value"] is None),
        "aggregate_row_count": sum(1 for r in rows if r["is_aggregate"]),
        "truncated": bool(isinstance(total, int) and total > len(rows)),
        "join_hint": WB_JOIN_HINT, "rows": rows,
    }


def _fetch_wb_rows(url: str, params: Dict[str, Any], limit: int, timeout: float) -> Tuple[Dict[str, Any], list]:
    """Follow World Bank pagination up to WB_MAX_PAGES pages or `limit` records."""
    records: List[Dict[str, Any]] = []
    first_meta: Dict[str, Any] = {}
    for page in range(1, WB_MAX_PAGES + 1):
        page_meta, page_records = _wb_unwrap(_fetch_json(url, dict(params, page=page), timeout))
        first_meta = first_meta or page_meta
        records.extend(page_records)
        if page >= int(page_meta.get("pages") or 0) or len(records) >= limit:
            break
    return first_meta, records[:limit]


def _validate_wb_inputs(indicator: Any, countries: Any, year: Any, mrv: Any) -> Optional[str]:
    if not isinstance(indicator, str) or not WB_INDICATOR_PATTERN.match(indicator):
        return "indicator must match [A-Za-z0-9._]+ (for example 'SP.POP.TOTL')."
    is_all = str(countries).lower() == "all"
    if not is_all and not WB_COUNTRY_PATTERN.match(str(countries)):
        return "countries must be 'all' or ISO codes separated by semicolons (for example 'USA;CAN')."
    if year is not None and not WB_YEAR_PATTERN.match(str(year)):
        return "year must be 'YYYY' or a range 'YYYY:YYYY'."
    if mrv is not None and _clamp_int(mrv, 0, WB_MAX_ROWS, 0) < 1:
        return "mrv must be a positive integer."
    return "Provide either year or mrv, not both." if year is not None and mrv is not None else None


def query_world_bank_indicator(
    indicator: str,
    countries: str = "all",
    year: Optional[str] = None,
    mrv: Optional[int] = None,
    limit: int = WB_DEFAULT_LIMIT,
    timeout_seconds: float = 30.0,
) -> str:
    """Fetch World Bank development indicator values (population, GDP, CO2, ...) as a table.

    Data source: World Bank Indicators API v2 https://api.worldbank.org/v2. countries is 'all' or ISO codes
    joined by ';'; year is 'YYYY' or 'YYYY:YYYY'; mrv gives the latest N values per country. Rows carry iso3
    and is_aggregate (regions, income groups); join_hint explains the attribute_join to ADM0 boundaries.
    """
    err = _validate_wb_inputs(indicator, countries, year, mrv)
    if err:
        return _error(err)
    cap = _clamp_int(limit, 1, WB_MAX_ROWS, WB_DEFAULT_LIMIT)
    code_path = "all" if str(countries).lower() == "all" else str(countries).upper()
    params: Dict[str, Any] = {"format": "json", "per_page": min(cap, WB_PAGE_SIZE)}
    params.update({k: v for k, v in (("date", year), ("mrv", mrv)) if v is not None})
    try:
        paging, records = _fetch_wb_rows(
            f"{WB_BASE_URL}/country/{code_path}/indicator/{indicator}", params, cap, timeout_seconds
        )
        lookup = {"format": "json", "per_page": 400}
        countries_table = _parse_wb_countries(_fetch_json(f"{WB_BASE_URL}/country", lookup, timeout_seconds))
        meta = _parse_wb_indicator_meta(_fetch_json(f"{WB_BASE_URL}/indicator/{indicator}", lookup, timeout_seconds))
    except (*FETCH_ERRORS, LiveContextError) as exc:
        return _error(f"World Bank request failed: {exc}")
    rows = [_build_wb_row(r, countries_table) for r in records]
    query = {"indicator": indicator, "countries": code_path, "year": year, "mrv": mrv, "limit": cap}
    return json.dumps(_build_wb_table(indicator, meta, rows, paging, query), indent=2)


# --- 5. US Census geography ---
def _census_layer(geographies: Dict[str, Any], kind: str) -> Optional[Dict[str, Any]]:
    pattern = CENSUS_LAYER_PATTERNS[kind]
    for name, items in geographies.items():
        if pattern.search(name) and isinstance(items, list) and items:
            return items[0]
    return None


def _census_level(item: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not item:
        return None
    return {
        "geoid": item.get("GEOID"), "name": item.get("NAME"),
        "area_land_sqm": item.get("AREALAND"), "area_water_sqm": item.get("AREAWATER"),
    }


def _parse_census_geographies(payload: Any, lat: float, lon: float) -> Dict[str, Any]:
    """Convert a Census geographies-by-coordinates payload into a one-feature collection dict (pure)."""
    result = payload.get("result") if isinstance(payload, dict) else None
    if not isinstance(result, dict):
        raise LiveContextError("US Census Geocoder returned an unexpected payload.")
    geographies = result.get("geographies") or {}
    state = _census_layer(geographies, "state")
    if not state:
        raise LiveContextError(
            f"No US Census geography at lat={lat}, lon={lon}: the point is outside US coverage "
            "(states, DC and territories)."
        )
    levels = {kind: _census_level(_census_layer(geographies, kind)) for kind in CENSUS_LAYER_PATTERNS}
    block = _census_layer(geographies, "block") or {}
    county, tract = levels["county"] or {}, levels["tract"] or {}
    group = block.get("BLKGRP")
    props = {
        "state_fips": state.get("STATE"), "state_name": state.get("NAME"), "state_abbreviation": state.get("STUSAB"),
        "county_geoid": county.get("geoid"), "county_name": county.get("name"),
        "tract_geoid": tract.get("geoid"), "tract_name": tract.get("name"),
        "block_group_geoid": f"{tract['geoid']}{group}" if tract.get("geoid") and group else None,
        "block_geoid": block.get("GEOID"), "block_name": block.get("NAME"),
        "levels": levels, "layers_returned": sorted(geographies.keys()), "query_lat": lat, "query_lon": lon,
    }
    request = result.get("input") or {}
    return _feature_collection([_point_feature(lon, lat, props)], {
        "operation": "query_us_census_geography", "data_source": f"US Census Bureau Geocoder ({CENSUS_URL})",
        "benchmark": (request.get("benchmark") or {}).get("benchmarkName"),
        "vintage": (request.get("vintage") or {}).get("vintageName"), "feature_count": 1,
    })


def query_us_census_geography(
    lat: float,
    lon: float,
    benchmark: str = CENSUS_DEFAULT_BENCHMARK,
    vintage: str = CENSUS_DEFAULT_VINTAGE,
    timeout_seconds: float = 30.0,
) -> str:
    """Look up the US Census state, county, tract, block group and block containing a coordinate.

    Data source: US Census Bureau Geocoder (geographies/coordinates). Returns FIPS/GEOID codes, names and
    land/water area (square meters, as published) per level. Points outside the US return an error.
    """
    lat_f, lon_f, err = _coerce_lat_lon(lat, lon)
    if err:
        return _error(err)
    if not (CENSUS_TOKEN_PATTERN.match(str(benchmark)) and CENSUS_TOKEN_PATTERN.match(str(vintage))):
        return _error("benchmark and vintage may only contain letters, digits and underscores.")
    params = {"x": lon_f, "y": lat_f, "benchmark": benchmark, "vintage": vintage, "format": "json"}
    try:
        payload = _fetch_json(CENSUS_URL, params, timeout_seconds)
        return json.dumps(_parse_census_geographies(payload, lat_f, lon_f), indent=2)
    except (*FETCH_ERRORS, LiveContextError) as exc:
        return _error(f"US Census Geocoder request failed: {exc}")


def _prop(kind: str, description: str) -> Dict[str, Any]:
    return {"type": kind, "description": description}


_BBOX = {"type": "array", "items": {"type": "number"}, "description": "[min_lon, min_lat, max_lon, max_lat] WGS84."}
_LAT, _LON = _prop("number", "Latitude in decimal degrees."), _prop("number", "Longitude in decimal degrees.")
_CASTS = {"integer": int, "number": float, "boolean": bool, "string": str, "array": list}


def _dispatch(func: Any, properties: Dict[str, Any], required: List[str], args: Dict[str, Any]) -> str:
    """Cast tool-call arguments by their JSON-schema type and call the tool function."""
    missing = [name for name in required if args.get(name) is None]
    if missing:
        return _error(f"Missing required argument(s): {', '.join(missing)}.")
    try:
        kwargs = {k: _CASTS[properties[k]["type"]](v) for k, v in args.items() if k in properties and v is not None}
    except (TypeError, ValueError) as exc:
        return _error(f"Invalid argument value: {exc}")
    return func(**kwargs)


def _tool_specs() -> List[Tuple[str, Any, str, Dict[str, Any], List[str]]]:
    """Return (name, function, description, properties, required) for every tool."""
    return [
        (
            "query_gbif_occurrences", query_gbif_occurrences,
            "Search GBIF species occurrence records by scientific name, taxon key, bbox or year (Point layer).",
            {
                "scientific_name": _prop("string", "Species or taxon name, e.g. 'Puma concolor'."),
                "taxon_key": _prop("integer", "GBIF taxon key (takes precedence over scientific_name)."),
                "bbox": _BBOX, "year": _prop("string", "'YYYY' or range 'YYYY,YYYY'."),
                "limit": _prop("integer", "Records to return (1-300, default 100)."),
            },
            [],
        ),
        (
            "query_wikipedia_nearby", query_wikipedia_nearby,
            "Find Wikipedia articles geotagged near a lat/lon (GeoSearch) with optional extracts (Point layer).",
            {
                "lat": _LAT, "lon": _LON, "radius_m": _prop("integer", "Search radius in meters (10-10000)."),
                "limit": _prop("integer", "Maximum articles (1-500)."),
                "language": _prop("string", "Wikipedia language code, default 'en'."),
                "include_extracts": _prop("boolean", "Add the intro paragraph text per article."),
            },
            ["lat", "lon"],
        ),
        (
            "query_live_aircraft", query_live_aircraft,
            "Get real-time ADS-B aircraft positions inside a bbox (OpenSky, adsb.lol fallback) as a Point layer.",
            {
                "bbox": _BBOX, "source": dict(_prop("string", "Default 'auto'."), enum=list(AIRCRAFT_SOURCES)),
                "limit": _prop("integer", "Maximum aircraft returned (1-2000)."),
            },
            ["bbox"],
        ),
        (
            "query_world_bank_indicator", query_world_bank_indicator,
            "Fetch World Bank indicator values (e.g. SP.POP.TOTL) by country and year as an iso3-keyed table.",
            {
                "indicator": _prop("string", "World Bank indicator id, e.g. 'SP.POP.TOTL'."),
                "countries": _prop("string", "'all' or ISO codes joined by ';', e.g. 'USA;CAN'."),
                "year": _prop("string", "'YYYY' or range 'YYYY:YYYY'."),
                "mrv": _prop("integer", "Most recent N values per country (instead of year)."),
                "limit": _prop("integer", "Maximum rows (1-20000)."),
            },
            ["indicator"],
        ),
        (
            "query_us_census_geography", query_us_census_geography,
            "Look up US Census state, county, tract, block group and block GEOIDs and areas for a US coordinate.",
            {
                "lat": _LAT, "lon": _LON, "benchmark": _prop("string", "Default 'Public_AR_Current'."),
                "vintage": _prop("string", "Default 'Current_Current'."),
            },
            ["lat", "lon"],
        ),
    ]


def register_tools(registry: Any) -> None:
    """Register the Live Context & Open Data tools on a ToolRegistry."""
    for name, func, description, properties, required in _tool_specs():
        schema = {"type": "object", "properties": properties, "required": required}
        handler = functools.partial(_dispatch, func, properties, required)
        registry.register_tool(name=name, description=description, parameters=schema, handler=handler)
