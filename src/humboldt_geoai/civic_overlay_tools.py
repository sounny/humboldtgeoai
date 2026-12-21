"""General-purpose civic open data and equal-area per-capita overlay tools.

Tools (all zero API key):
- query_arcgis_featureserver: paginated HTTPS ArcGIS MapServer/FeatureServer GeoJSON
  query with automatic `?f=pjson` coded-value domain inspection and decoding.
- query_census_tiger_boundaries: US Census Bureau TIGERweb boundary fetcher for
  CBSA, County, ZCTA5 (with POP100/HU100/AREALAND), Place, and CDP layers.
- compute_per_capita_overlay: equal-area projection, optional domain filtering,
  unclipped dissolve (unary_union) before clipping, per-1,000 and m2/capita metrics,
  low-population exclusion, and quantile choropleth breaks.
"""

from __future__ import annotations

import functools
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

__all__ = [
    "query_arcgis_featureserver",
    "query_census_tiger_boundaries",
    "compute_per_capita_overlay",
    "register_tools",
]

USER_AGENT = "Humboldt-GeoAI/1.0 (https://github.com/sounny/humboldtgeoai)"
FETCH_ERRORS = (requests.RequestException, ValueError, KeyError, TypeError)
SQM_PER_ACRE = 4046.8564224
BBOX_LEN = 4

TIGERWEB_LAYERS: Dict[str, Tuple[str, str]] = {
    "cbsa": (
        "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/CBSA/MapServer/3",
        "CBSA,NAME,BASENAME,AREALAND,AREAWATER,CENTLAT,CENTLON",
    ),
    "county": (
        "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/State_County/MapServer/1",
        "GEOID,STATE,COUNTY,NAME,BASENAME,AREALAND,AREAWATER,CENTLAT,CENTLON",
    ),
    "zcta5": (
        "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/PUMA_TAD_TAZ_UGA_ZCTA/MapServer/1",
        "ZCTA5,GEOID,POP100,HU100,AREALAND,AREAWATER,CENTLAT,CENTLON",
    ),
    "place": (
        "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Places_CouSub_ConCity_SubMCD/MapServer/4",
        "GEOID,STATE,PLACE,NAME,BASENAME,LSADC,AREALAND",
    ),
    "cdp": (
        "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Places_CouSub_ConCity_SubMCD/MapServer/5",
        "GEOID,STATE,PLACE,NAME,BASENAME,LSADC,AREALAND",
    ),
}


def _parse_bbox(bbox: Optional[Sequence[float]]) -> Optional[Tuple[float, float, float, float]]:
    if bbox is None:
        return None
    if not isinstance(bbox, (list, tuple)) or len(bbox) != BBOX_LEN:
        raise ValueError("bbox must be a 4-item list [minx, miny, maxx, maxy] in WGS84.")
    minx, miny, maxx, maxy = (float(v) for v in bbox)
    if minx >= maxx or miny >= maxy:
        raise ValueError("bbox must satisfy minx < maxx and miny < maxy.")
    return (minx, miny, maxx, maxy)


def _fetch_arcgis_domains(layer_url: str, timeout: int = 20) -> Dict[str, Dict[str, str]]:
    resp = requests.get(
        layer_url,
        params={"f": "pjson"},
        headers={"User-Agent": USER_AGENT},
        timeout=timeout,
    )
    resp.raise_for_status()
    meta = resp.json()
    if not isinstance(meta, dict) or meta.get("error"):
        return {}
    domains: Dict[str, Dict[str, str]] = {}
    for field in meta.get("fields") or []:
        domain = field.get("domain") if isinstance(field, dict) else None
        if not isinstance(domain, dict) or domain.get("type") != "codedValue":
            continue
        fname = str(field.get("name") or "")
        mapping = {
            str(cv.get("code")): str(cv.get("name"))
            for cv in (domain.get("codedValues") or [])
            if isinstance(cv, dict) and cv.get("code") is not None
        }
        if fname and mapping:
            domains[fname] = mapping
    return domains


def _apply_coded_domains(
    features: List[Dict[str, Any]], domains: Dict[str, Dict[str, str]]
) -> List[Dict[str, Any]]:
    if not domains:
        return features
    for feat in features:
        props = feat.get("properties")
        if not isinstance(props, dict):
            continue
        for field_name, code_map in domains.items():
            if field_name not in props:
                continue
            raw_val = props.get(field_name)
            if raw_val is None:
                continue
            label = code_map.get(str(raw_val))
            if label is not None:
                props[f"{field_name}_label"] = label
    return features


def _fetch_arcgis_pages(
    layer_url: str,
    *,
    where: str,
    bbox_tuple: Optional[Tuple[float, float, float, float]],
    out_fields: str,
    max_records: int,
    page_size: int = 250,
    timeout: int = 45,
) -> Tuple[List[Dict[str, Any]], bool]:
    features: List[Dict[str, Any]] = []
    offset = 0
    truncated = False
    query_url = f"{layer_url.rstrip('/')}/query"
    while len(features) < max_records:
        batch_limit = min(page_size, max_records - len(features))
        params: Dict[str, Any] = {
            "where": where,
            "outFields": out_fields,
            "returnGeometry": "true",
            "outSR": "4326",
            "f": "geojson",
            "resultOffset": offset,
            "resultRecordCount": batch_limit,
        }
        if bbox_tuple is not None:
            minx, miny, maxx, maxy = bbox_tuple
            params["geometry"] = f"{minx},{miny},{maxx},{maxy}"
            params["geometryType"] = "esriGeometryEnvelope"
            params["inSR"] = "4326"
            params["spatialRel"] = "esriSpatialRelIntersects"

        resp = requests.get(query_url, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and data.get("error"):
            raise ValueError(f"ArcGIS error: {data['error']}")
        batch = data.get("features") if isinstance(data, dict) else []
        if not batch:
            break
        features.extend(batch)
        exceeded = bool(data.get("exceededTransferLimit")) or bool(
            (data.get("properties") or {}).get("exceededTransferLimit")
        )
        if not exceeded and len(batch) < batch_limit:
            break
        offset += len(batch)
        if len(features) >= max_records and exceeded:
            truncated = True
    return features[:max_records], truncated


def query_arcgis_featureserver(
    layer_url: str,
    where: str = "1=1",
    bbox: Optional[Sequence[float]] = None,
    out_fields: str = "*",
    max_records: int = 1000,
    inspect_domains: bool = True,
    decode_domains: bool = True,
) -> Dict[str, Any]:
    """Query a public HTTPS ArcGIS FeatureServer or MapServer layer as RFC 7946 GeoJSON."""
    clean_url = str(layer_url or "").strip().rstrip("/")
    if not clean_url.startswith("https://"):
        return {"error": "layer_url must start with https://"}
    capped = max(1, min(int(max_records or 1000), 5000))
    try:
        bbox_tuple = _parse_bbox(bbox)
        domains = _fetch_arcgis_domains(clean_url) if inspect_domains else {}
        features, truncated = _fetch_arcgis_pages(
            clean_url,
            where=where or "1=1",
            bbox_tuple=bbox_tuple,
            out_fields=out_fields or "*",
            max_records=capped,
        )
        if decode_domains and domains:
            features = _apply_coded_domains(features, domains)
    except FETCH_ERRORS as exc:
        return {"error": f"ArcGIS query failed for {clean_url}: {exc}"}

    return {
        "type": "FeatureCollection",
        "properties": {
            "source_url": clean_url,
            "where": where or "1=1",
            "feature_count": len(features),
            "truncated": truncated,
            "coded_domains": domains,
        },
        "features": features,
    }


def _compute_geojson_bbox(features: Sequence[Dict[str, Any]]) -> Optional[Tuple[float, float, float, float]]:
    xs: List[float] = []
    ys: List[float] = []

    def _walk(node: Any) -> None:
        if not isinstance(node, list):
            return
        if len(node) >= 2 and isinstance(node[0], (int, float)) and isinstance(node[1], (int, float)):
            xs.append(float(node[0]))
            ys.append(float(node[1]))
            return
        for item in node:
            _walk(item)

    for feat in features:
        geom = feat.get("geometry")
        if isinstance(geom, dict):
            _walk(geom.get("coordinates"))
    if not xs or not ys:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def query_census_tiger_boundaries(
    layer: str = "zcta5",
    where: Optional[str] = None,
    bbox: Optional[Sequence[float]] = None,
    cbsa_code: Optional[str] = None,
    max_records: int = 500,
) -> Dict[str, Any]:
    """Fetch US Census Bureau TIGERweb boundaries (CBSA, county, zcta5, place, cdp)."""
    layer_key = str(layer or "").strip().lower()
    if layer_key not in TIGERWEB_LAYERS:
        return {
            "error": f"Unsupported layer '{layer}'. Choose one of: {', '.join(sorted(TIGERWEB_LAYERS))}."
        }
    url, default_fields = TIGERWEB_LAYERS[layer_key]
    capped = max(1, min(int(max_records or 500), 2000))
    where_clause = (where or "").strip() or "1=1"
    try:
        bbox_tuple = _parse_bbox(bbox)
        if cbsa_code and not where:
            code = str(cbsa_code).strip()
            if not code.isdigit():
                return {"error": f"cbsa_code must be numeric, got '{cbsa_code}'."}
            if layer_key == "cbsa":
                where_clause = f"CBSA='{code}'"
            elif bbox_tuple is None:
                cbsa_url, cbsa_fields = TIGERWEB_LAYERS["cbsa"]
                cbsa_feats, _ = _fetch_arcgis_pages(
                    cbsa_url,
                    where=f"CBSA='{code}'",
                    bbox_tuple=None,
                    out_fields=cbsa_fields,
                    max_records=1,
                )
                if not cbsa_feats:
                    return {"error": f"No TIGERweb CBSA boundary found for code '{code}'."}
                bbox_tuple = _compute_geojson_bbox(cbsa_feats)

        features, truncated = _fetch_arcgis_pages(
            url,
            where=where_clause,
            bbox_tuple=bbox_tuple,
            out_fields=default_fields,
            max_records=capped,
        )
    except FETCH_ERRORS as exc:
        return {"error": f"Census TIGERweb query failed for {layer_key}: {exc}"}

    return {
        "type": "FeatureCollection",
        "properties": {
            "source": f"US Census Bureau TIGERweb ({layer_key})",
            "source_url": url,
            "where": where_clause,
            "cbsa_code": cbsa_code or "",
            "feature_count": len(features),
            "truncated": truncated,
        },
        "features": features,
    }


def _polygonal_only(geom: Any) -> Any:
    from shapely.ops import unary_union

    if geom is None or geom.is_empty:
        return None
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    if geom.geom_type == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty]
        return unary_union(polys) if polys else None
    return None


def _compute_quantile_breaks(values: Sequence[float], classes: int = 6) -> List[float]:
    cleaned = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not cleaned:
        return []
    breaks = [round(cleaned[0], 2)]
    for i in range(1, classes + 1):
        pos = min(len(cleaned) - 1, int(math.floor((i / classes) * (len(cleaned) - 1))))
        breaks.append(round(cleaned[pos], 2))
    return breaks


def _load_geojson_arg(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError("GeoJSON input string is empty.")
        if stripped.startswith("{") or stripped.startswith("["):
            loaded = json.loads(stripped)
            if isinstance(loaded, dict):
                return loaded
            raise ValueError("GeoJSON JSON must be an object.")
        p = Path(stripped)
        if p.is_file():
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return loaded
        raise ValueError(f"Unrecognized GeoJSON string or missing file: {stripped[:80]}")
    raise TypeError(f"Expected GeoJSON dict, JSON string, or file path, got {type(value).__name__}")


def _load_overlay_geoms(
    overlay_features: Sequence[Dict[str, Any]],
    to_ea: Any,
    *,
    name_field: Optional[str],
    filter_field: Optional[str],
    allowed_set: Optional[set[str]],
) -> List[Tuple[Any, str]]:
    from shapely import make_valid
    from shapely.geometry import shape
    from shapely.ops import transform

    items: List[Tuple[Any, str]] = []
    for feat in overlay_features:
        fprops = feat.get("properties") or {}
        if filter_field and allowed_set is not None:
            raw = str(fprops.get(filter_field, "")).strip().lower()
            lbl = str(fprops.get(f"{filter_field}_label", "")).strip().lower()
            if raw not in allowed_set and lbl not in allowed_set:
                continue
        geom_raw = feat.get("geometry")
        if not isinstance(geom_raw, dict):
            continue
        geom_ea = _polygonal_only(make_valid(transform(to_ea, shape(geom_raw))))
        if geom_ea is None or geom_ea.area <= 0:
            continue
        name = str(fprops.get(name_field) or "").strip() if name_field else ""
        items.append((geom_ea, name))
    return items


def compute_per_capita_overlay(
    zones_geojson: Any,
    overlay_geojson: Any,
    id_field: str = "ZCTA5",
    pop_field: str = "POP100",
    land_area_field: str = "AREALAND",
    **options: Any,
) -> Dict[str, Any]:
    """Compute equal-area dissolved overlay area per capita across polygon zones.

    Optional keyword arguments: ``name_field``, ``filter_field``, ``filter_values``,
    ``equal_area_epsg`` (default 5070), ``min_pop`` (default 500), and
    ``dissolve_overlay`` (default True).
    """
    name_field = options.pop("name_field", None)
    filter_field = options.pop("filter_field", None)
    filter_values = options.pop("filter_values", None)
    equal_area_epsg = options.pop("equal_area_epsg", 5070)
    min_pop = options.pop("min_pop", 500)
    dissolve_overlay = options.pop("dissolve_overlay", True)
    if options:
        unknown = ", ".join(sorted(options))
        raise TypeError(f"compute_per_capita_overlay() got unexpected keyword argument(s): {unknown}")
    try:
        from pyproj import Transformer
        from shapely import make_valid
        from shapely.geometry import mapping, shape
        from shapely.ops import transform, unary_union
        from shapely.strtree import STRtree
    except ImportError as exc:
        return {"error": f"Required GIS dependency missing (shapely/pyproj): {exc}"}

    try:
        zones_fc = _load_geojson_arg(zones_geojson)
        overlay_fc = _load_geojson_arg(overlay_geojson)
    except (ValueError, TypeError, OSError, json.JSONDecodeError) as exc:
        return {"error": f"Invalid GeoJSON input: {exc}"}

    zone_features = zones_fc.get("features") or []
    overlay_features = overlay_fc.get("features") or []
    if not zone_features:
        return {"error": "zones_geojson contains 0 features."}

    to_ea = Transformer.from_crs("EPSG:4326", f"EPSG:{int(equal_area_epsg)}", always_xy=True).transform
    allowed_set = (
        {str(v).strip().lower() for v in filter_values} if filter_values is not None else None
    )

    overlay_items = _load_overlay_geoms(
        overlay_features,
        to_ea,
        name_field=name_field,
        filter_field=filter_field,
        allowed_set=allowed_set,
    )
    overlay_geoms = [item[0] for item in overlay_items]
    tree = STRtree(overlay_geoms) if overlay_geoms else None

    zone_geoms_ea: List[Any] = []
    out_features: List[Dict[str, Any]] = []
    total_pop = 0
    for feat in zone_features:
        geom_raw = feat.get("geometry")
        if not isinstance(geom_raw, dict):
            continue
        zgeom = _polygonal_only(make_valid(transform(to_ea, shape(geom_raw))))
        if zgeom is None or zgeom.area <= 0:
            continue
        zone_geoms_ea.append(zgeom)
        props = feat.get("properties") or {}
        zid = str(props.get(id_field) or "")
        raw_pop = props.get(pop_field)
        pop = int(round(float(raw_pop))) if raw_pop not in (None, "") else 0
        total_pop += pop
        raw_land = props.get(land_area_field)
        land_m2 = float(raw_land) if raw_land not in (None, "", 0) else float(zgeom.area)

        hits: List[Any] = []
        hit_areas: Dict[str, float] = {}
        if tree is not None:
            for cand_idx in tree.query(zgeom):
                kgeom, kname = overlay_items[int(cand_idx)]
                if not kgeom.intersects(zgeom):
                    continue
                inter = _polygonal_only(make_valid(kgeom.intersection(zgeom)))
                if inter is None or inter.area < 1.0:
                    continue
                hits.append(inter)
                if kname:
                    hit_areas[kname] = hit_areas.get(kname, 0.0) + inter.area

        if hits and dissolve_overlay:
            merged = _polygonal_only(make_valid(unary_union(hits)))
            area_m2 = float(merged.area) if merged else 0.0
        else:
            area_m2 = sum(float(h.area) for h in hits)

        acres = round(area_m2 / SQM_PER_ACRE, 2)
        sq_km = round(area_m2 / 1_000_000.0, 4)
        share_pct = round(min(100.0, (area_m2 / max(land_m2, 1.0)) * 100.0), 2)
        top_names = "; ".join(
            name for name, _ in sorted(hit_areas.items(), key=lambda kv: kv[1], reverse=True)[:3]
        )
        if pop >= int(min_pop):
            ac_per_1k: Optional[float] = round(acres / (pop / 1000.0), 2)
            sqm_per_cap: Optional[float] = round(area_m2 / pop, 1)
            pop_note = ""
        else:
            ac_per_1k = None
            sqm_per_cap = None
            pop_note = f"Excluded from per-capita ranking (pop < {int(min_pop)})"

        out_props = dict(props)
        out_props.update(
            {
                "zone_id": zid,
                "pop_value": pop,
                "overlay_count": len(hits),
                "overlay_acres": acres,
                "overlay_sq_km": sq_km,
                "acres_per_1000": ac_per_1k,
                "sqm_per_capita": sqm_per_cap,
                "share_pct": share_pct,
                "top_overlays": top_names or "None",
                "pop_note": pop_note,
            }
        )
        out_features.append({"type": "Feature", "properties": out_props, "geometry": mapping(shape(geom_raw))})

    ranked = sorted(
        [f for f in out_features if f["properties"]["acres_per_1000"] is not None],
        key=lambda f: (f["properties"]["acres_per_1000"], f["properties"]["overlay_acres"]),
        reverse=True,
    )
    rank_map = {f["properties"]["zone_id"]: i for i, f in enumerate(ranked, start=1)}
    for f in out_features:
        f["properties"]["rank_per_capita"] = rank_map.get(f["properties"]["zone_id"])

    if zone_geoms_ea and overlay_geoms and dissolve_overlay:
        total_inter = _polygonal_only(make_valid(unary_union(overlay_geoms).intersection(unary_union(zone_geoms_ea))))
        total_area_m2 = float(total_inter.area) if total_inter else 0.0
    else:
        total_area_m2 = sum(float(f["properties"]["overlay_acres"]) * SQM_PER_ACRE for f in out_features)

    total_acres = round(total_area_m2 / SQM_PER_ACRE, 2)
    rates = [float(f["properties"]["acres_per_1000"]) for f in ranked]
    return {
        "type": "FeatureCollection",
        "properties": {
            "dissolved": bool(dissolve_overlay),
            "equal_area_epsg": int(equal_area_epsg),
            "min_pop": int(min_pop),
            "filter_field": filter_field or "",
            "filter_values": list(filter_values) if filter_values is not None else [],
            "total_zones": len(out_features),
            "ranked_zones": len(ranked),
            "excluded_low_pop_zones": len(out_features) - len(ranked),
            "overlay_features_retained": len(overlay_geoms),
            "total_pop": total_pop,
            "total_overlay_acres": total_acres,
            "overall_acres_per_1000": round(total_acres / (total_pop / 1000.0), 2) if total_pop > 0 else None,
            "median_acres_per_1000": round(statistics.median(rates), 2) if rates else None,
            "quantile_breaks_acres_per_1000": _compute_quantile_breaks(rates, 6),
        },
        "features": out_features,
    }


def _dispatch(fn: Any, allowed_keys: Sequence[str], required_keys: Sequence[str], args: Dict[str, Any]) -> str:
    payload = args or {}
    missing = [k for k in required_keys if payload.get(k) is None or payload.get(k) == ""]
    if missing:
        return json.dumps({"error": f"Missing required parameter(s): {', '.join(missing)}"})
    filtered = {k: payload[k] for k in allowed_keys if k in payload and payload[k] is not None}
    return json.dumps(fn(**filtered), ensure_ascii=False)


def register_tools(registry: Any) -> None:
    """Register the 3 civic open data and equal-area overlay tools."""
    arcgis_props: Dict[str, Any] = {
        "layer_url": {
            "type": "string",
            "description": "HTTPS ArcGIS layer URL (ending in layer index, e.g. .../MapServer/2).",
        },
        "where": {"type": "string", "description": "ArcGIS SQL WHERE filter clause (default '1=1')."},
        "bbox": {
            "type": "array",
            "items": {"type": "number"},
            "description": "Optional WGS84 envelope [minx, miny, maxx, maxy].",
        },
        "out_fields": {"type": "string", "description": "Comma-separated attribute fields or '*'."},
        "max_records": {"type": "integer", "description": "Maximum features to fetch (1 to 5000, default 1000)."},
        "inspect_domains": {
            "type": "boolean",
            "description": "Fetch ?f=pjson metadata to extract codedValue domains (default true).",
        },
        "decode_domains": {
            "type": "boolean",
            "description": "Append <field>_label properties from codedValue domains (default true).",
        },
    }
    tiger_props: Dict[str, Any] = {
        "layer": {
            "type": "string",
            "enum": ["cbsa", "county", "zcta5", "place", "cdp"],
            "description": "TIGERweb boundary layer to query.",
        },
        "where": {
            "type": "string",
            "description": "Optional SQL WHERE clause (e.g. CBSA='12420' or ZCTA5 IN ('78701','78704')).",
        },
        "bbox": {
            "type": "array",
            "items": {"type": "number"},
            "description": "Optional WGS84 bbox [minx, miny, maxx, maxy].",
        },
        "cbsa_code": {
            "type": "string",
            "description": "Optional 5-digit CBSA code (e.g. '12420' for Austin MSA) for intersecting bounds.",
        },
        "max_records": {"type": "integer", "description": "Maximum features to return (1 to 2000, default 500)."},
    }
    overlay_props: Dict[str, Any] = {
        "zones_geojson": {"type": "string", "description": "Zone polygons GeoJSON, file path, or @layer handle."},
        "overlay_geojson": {"type": "string", "description": "Overlay polygons GeoJSON, file path, or @layer handle."},
        "id_field": {"type": "string", "description": "Zone identifier property name (default 'ZCTA5')."},
        "pop_field": {"type": "string", "description": "Population count property name (default 'POP100')."},
        "land_area_field": {
            "type": "string",
            "description": "Land area in sq meters property name (default 'AREALAND').",
        },
        "name_field": {"type": "string", "description": "Optional overlay name property (e.g. 'park_name')."},
        "filter_field": {"type": "string", "description": "Optional overlay field used to filter retained features."},
        "filter_values": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Allowed raw or decoded label values for filter_field.",
        },
        "equal_area_epsg": {"type": "integer", "description": "Equal-area EPSG CRS for area math (default 5070)."},
        "min_pop": {
            "type": "integer",
            "description": "Exclude zones below this population from per-capita rankings (default 500).",
        },
        "dissolve_overlay": {
            "type": "boolean",
            "description": "Dissolve overlapping overlay polygons before clipping (default true).",
        },
    }

    specs = [
        (
            "query_arcgis_featureserver",
            query_arcgis_featureserver,
            (
                "Query any public HTTPS ArcGIS MapServer or FeatureServer layer as paginated RFC 7946 "
                "GeoJSON, automatically inspecting ?f=pjson coded-value domains and adding <field>_label columns."
            ),
            arcgis_props,
            ["layer_url"],
        ),
        (
            "query_census_tiger_boundaries",
            query_census_tiger_boundaries,
            (
                "Fetch zero-API-key US Census Bureau TIGERweb boundary polygons for CBSA metro areas, "
                "counties, 2020 ZCTA5 ZIP codes (including POP100, HU100, AREALAND), incorporated places, or CDPs."
            ),
            tiger_props,
            ["layer"],
        ),
        (
            "compute_per_capita_overlay",
            compute_per_capita_overlay,
            (
                "Compute equal-area dissolved polygon overlay area per capita across zones (e.g., open-access "
                "park acres per 1,000 residents by ZCTA5), excluding low-population denominators."
            ),
            overlay_props,
            ["zones_geojson", "overlay_geojson"],
        ),
    ]
    for name, fn, description, props, required in specs:
        schema = {"type": "object", "properties": props, "required": required}
        handler = functools.partial(_dispatch, fn, list(props.keys()), required)
        registry.register_tool(name=name, description=description, parameters=schema, handler=handler)
