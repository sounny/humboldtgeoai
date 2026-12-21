#!/usr/bin/env python3
"""Build verified Austin-Round Rock-San Marcos MSA (CBSA 12420) Parks per Capita by ZCTA5.

Sources (100% live public government & authoritative open datasets):
- US Census Bureau TIGERweb CBSA 12420 boundary (MapServer/3)
- US Census Bureau TIGERweb 2020 Census ZCTA5 polygons & POP100/HU100/AREALAND (MapServer/1)
- US Census Bureau TIGERweb Incorporated Places & CDPs (Places_CouSub_ConCity_SubMCD MapServer/4,5)
- Trust for Public Land ParkServe public parks polygons (ParkServe_ProdNew MapServer/2)

Methodology:
- All area calculations use NAD83 / Conus Albers Equal Area (EPSG:5070).
- Retain ZCTAs whose centroid lies inside CBSA 12420 OR >= 25% of area lies inside CBSA 12420.
- Query parks over the UNCLIPPED bounding box of retained ZCTAs before clipping.
- Dissolve (unary_union) all retained public-access park polygons BEFORE intersecting with ZCTAs
  so overlapping city, county, state, and federal park boundaries are NEVER double-counted.
- ZCTAs with POP100 < 500 are flagged and excluded from per-capita rankings and choropleth extremes
  so airport/industrial/university-only ZCTAs never distort per-capita metrics.
"""

from __future__ import annotations

import json
import math
import statistics
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
from shapely import make_valid
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "cases"

CBSA_URL = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/CBSA/MapServer/3/query"
ZCTA_URL = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/PUMA_TAD_TAZ_UGA_ZCTA/MapServer/1/query"
PLACES_INC_URL = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Places_CouSub_ConCity_SubMCD/MapServer/4/query"
PLACES_CDP_URL = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Places_CouSub_ConCity_SubMCD/MapServer/5/query"
PARKS_URL = "https://server7.tplgis.org/arcgis7/rest/services/ParkServe/ParkServe_ProdNew/MapServer/2/query"

EQUAL_AREA_CRS = "EPSG:5070"
SQM_PER_ACRE = 4046.8564224
MIN_RESIDENTIAL_POP = 500
NRPA_MEDIAN_ACRES_PER_1000 = 10.8
WHO_SQM_PER_CAPITA = 9.0
HEADERS = {"User-Agent": "HumboldtGeoAI/1.0 (https://humboldt.sounny.com)"}


def fetch_json(url: str, params: dict[str, Any], timeout: int = 60) -> dict[str, Any]:
    qs = urllib.parse.urlencode(params)
    full_url = f"{url}?{qs}"
    req = urllib.request.Request(full_url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if isinstance(data, dict) and "error" in data:
        raise RuntimeError(f"ArcGIS error from {url}: {data['error']}")
    return data


def fetch_paginated_geojson(
    url: str,
    base_params: dict[str, Any],
    page_size: int = 400,
    label: str = "layer",
) -> list[dict[str, Any]]:
    features: list[dict[str, Any]] = []
    offset = 0
    while True:
        params = dict(base_params)
        params.update(
            {
                "resultOffset": offset,
                "resultRecordCount": page_size,
                "f": "geojson",
                "outSR": "4326",
            }
        )
        batch = fetch_json(url, params, timeout=90)
        feats = batch.get("features") or []
        features.extend(feats)
        print(f"  [{label}] offset={offset} got={len(feats)} total={len(features)}")
        exceeded = bool(batch.get("exceededTransferLimit")) or (
            batch.get("properties", {}).get("exceededTransferLimit")
        )
        if not feats or (not exceeded and len(feats) < page_size):
            break
        offset += len(feats)
    return features


def clean_gdf(features: list[dict[str, Any]]) -> gpd.GeoDataFrame:
    rows = []
    for f in features:
        geom = f.get("geometry")
        if not geom:
            continue
        shp = shape(geom)
        if shp.is_empty:
            continue
        shp = make_valid(shp)
        row = dict(f.get("properties") or {})
        row["geometry"] = shp
        rows.append(row)
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def round_coords(obj: Any, precision: int = 5) -> Any:
    if isinstance(obj, float):
        return round(obj, precision)
    if isinstance(obj, (list, tuple)):
        return [round_coords(x, precision) for x in obj]
    return obj


def polygonal_only(geom):
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    if geom.geom_type == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty]
        if not polys:
            return None
        return unary_union(polys)
    return None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    print("1) Fetching Austin-Round Rock-San Marcos MSA (CBSA 12420)...")
    cbsa_data = fetch_json(
        CBSA_URL,
        {
            "where": "CBSA='12420'",
            "outFields": "CBSA,NAME,BASENAME,AREALAND",
            "outSR": "4326",
            "f": "geojson",
        },
    )
    cbsa_gdf = clean_gdf(cbsa_data.get("features") or [])
    if len(cbsa_gdf) != 1:
        raise RuntimeError(f"Expected 1 CBSA 12420 polygon, got {len(cbsa_gdf)}")
    cbsa_name = str(cbsa_gdf.iloc[0]["NAME"])
    minx, miny, maxx, maxy = cbsa_gdf.total_bounds
    bbox_str = f"{minx:.5f},{miny:.5f},{maxx:.5f},{maxy:.5f}"
    print(f"   CBSA: {cbsa_name}, bbox={bbox_str}")

    cbsa_ea = cbsa_gdf.to_crs(EQUAL_AREA_CRS)
    cbsa_poly_ea = unary_union(cbsa_ea.geometry)

    print("2) Fetching 2020 Census ZCTA5 polygons intersecting CBSA 12420 bbox...")
    zcta_feats = fetch_paginated_geojson(
        ZCTA_URL,
        {
            "geometry": bbox_str,
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "ZCTA5,POP100,HU100,AREALAND,AREAWATER,CENTLAT,CENTLON",
            "returnGeometry": "true",
        },
        page_size=200,
        label="ZCTA",
    )
    zcta_raw = clean_gdf(zcta_feats)
    zcta_raw["ZCTA5"] = zcta_raw["ZCTA5"].astype(str).str.zfill(5)
    zcta_raw = zcta_raw.drop_duplicates(subset=["ZCTA5"]).reset_index(drop=True)
    zcta_ea = zcta_raw.to_crs(EQUAL_AREA_CRS)
    zcta_ea["geometry"] = zcta_ea.geometry.apply(make_valid)

    keep_indices = []
    for idx, row in zcta_ea.iterrows():
        geom = row.geometry
        if geom.is_empty or geom.area <= 0:
            continue
        inter_area = geom.intersection(cbsa_poly_ea).area
        frac = inter_area / geom.area
        if cbsa_poly_ea.contains(geom.representative_point()) or frac >= 0.25:
            keep_indices.append(idx)

    zcta_raw = zcta_raw.loc[keep_indices].copy().reset_index(drop=True)
    zcta_ea = zcta_ea.loc[keep_indices].copy().reset_index(drop=True)
    print(f"   Retained {len(zcta_raw)} Austin MSA ZCTAs (from {len(zcta_feats)} bbox matches)")

    # Unclipped bbox covering all retained ZCTAs (+ small margin)
    zminx, zminy, zmaxx, zmaxy = zcta_raw.total_bounds
    park_bbox = f"{zminx - 0.02:.5f},{zminy - 0.02:.5f},{zmaxx + 0.02:.5f},{zmaxy + 0.02:.5f}"

    print("3) Fetching US Census Places (Incorporated + CDPs) for municipality labels...")
    inc_feats = fetch_paginated_geojson(
        PLACES_INC_URL,
        {
            "geometry": park_bbox,
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "NAME,BASENAME,LSADC",
            "returnGeometry": "true",
        },
        page_size=200,
        label="Places-Inc",
    )
    cdp_feats = fetch_paginated_geojson(
        PLACES_CDP_URL,
        {
            "geometry": park_bbox,
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "NAME,BASENAME,LSADC",
            "returnGeometry": "true",
        },
        page_size=200,
        label="Places-CDP",
    )
    places_gdf = clean_gdf(inc_feats + cdp_feats)
    places_ea = places_gdf.to_crs(EQUAL_AREA_CRS)
    places_ea["geometry"] = places_ea.geometry.apply(make_valid)
    print(f"   Loaded {len(places_ea)} Census Places/CDPs")

    print("4) Fetching UNCLIPPED Trust for Public Land ParkServe parks...")
    park_feats = fetch_paginated_geojson(
        PARKS_URL,
        {
            "geometry": park_bbox,
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": (
                "park_name,park_designation,park_local_owner,park_access,"
                "park_size_acres,park_place,park_county"
            ),
            "returnGeometry": "true",
        },
        page_size=250,
        label="ParkServe",
    )
    parks_raw = clean_gdf(park_feats)
    park_access_domain = {
        "1": "Closed",
        "2": "No Access",
        "3": "Open Access",
        "4": "Restricted Access",
        "5": "Unknown Access",
        "6": "Undeveloped/Open Space",
    }
    raw_codes = parks_raw["park_access"].fillna("null").astype(str).value_counts().to_dict()
    access_counts = {f"{k} ({park_access_domain.get(k, 'Other')})": v for k, v in raw_codes.items()}
    print(f"   Unique park_access coded values: {access_counts}")

    # Retain ONLY verified public Open Access parks (coded value 3 in Dom_Park_Access_1).
    # Excludes Closed (1), No Access (2), Restricted Access (4), Unknown Access (5), and Undeveloped/Open Space (6).
    parks_pub = parks_raw[parks_raw["park_access"].astype(str) == "3"].copy().reset_index(drop=True)
    desig_counts = parks_pub["park_designation"].fillna("(null)").astype(str).value_counts().head(12).to_dict()
    print(f"   Top Open Access designations: {desig_counts}")
    parks_ea = parks_pub.to_crs(EQUAL_AREA_CRS)
    parks_ea["geometry"] = parks_ea.geometry.apply(lambda g: polygonal_only(make_valid(g)))
    parks_ea = parks_ea[parks_ea.geometry.notna() & (~parks_ea.geometry.is_empty)].copy().reset_index(drop=True)
    parks_sindex = parks_ea.sindex
    places_sindex = places_ea.sindex
    print(f"   Retained {len(parks_ea)} valid Open Access (code=3) park polygons (from {len(parks_raw)} fetched)")

    print("5) Computing dissolved equal-area park coverage per ZCTA (EPSG:5070)...")
    # Union all retained ZCTAs for accurate metro-wide unique dissolved park area
    metro_union_ea = make_valid(unary_union(zcta_ea.geometry))
    metro_park_union_ea = make_valid(unary_union(parks_ea.geometry))
    metro_park_in_zctas_ea = polygonal_only(make_valid(metro_park_union_ea.intersection(metro_union_ea)))
    metro_total_park_area_m2 = metro_park_in_zctas_ea.area if metro_park_in_zctas_ea else 0.0
    metro_total_park_acres = metro_total_park_area_m2 / SQM_PER_ACRE

    records = []
    for idx, zrow in zcta_ea.iterrows():
        zgeom = zrow.geometry
        zcta_code = str(zrow["ZCTA5"])
        pop = int(zrow["POP100"] or 0)
        hu = int(zrow["HU100"] or 0)
        arealand_m2 = float(zrow["AREALAND"] or 0.0)
        land_area_m2 = arealand_m2 if arealand_m2 > 0 else float(zgeom.area)
        land_sq_km = round(land_area_m2 / 1_000_000.0, 2)

        # Assign primary real Census Place by largest overlap
        place_name = "Unincorporated Metro"
        best_place_area = 0.0
        for p_idx in list(places_sindex.intersection(zgeom.bounds)):
            pgeom = places_ea.geometry.iloc[p_idx]
            if not pgeom.intersects(zgeom):
                continue
            ov = pgeom.intersection(zgeom).area
            if ov > best_place_area:
                best_place_area = ov
                bn = str(places_ea.iloc[p_idx].get("BASENAME") or places_ea.iloc[p_idx].get("NAME") or "").strip()
                if bn:
                    place_name = bn
        if best_place_area / max(zgeom.area, 1.0) < 0.05:
            place_name = "Unincorporated Metro"

        # Find all intersecting public-access parks
        cand_indices = list(parks_sindex.intersection(zgeom.bounds))
        hit_geoms = []
        hit_names_areas: dict[str, float] = {}
        for k_idx in cand_indices:
            kgeom = parks_ea.geometry.iloc[k_idx]
            if not kgeom.intersects(zgeom):
                continue
            inter = polygonal_only(make_valid(kgeom.intersection(zgeom)))
            if inter is None or inter.area < 1.0:
                continue
            hit_geoms.append(inter)
            pname = str(parks_ea.iloc[k_idx].get("park_name") or "").strip()
            if pname and pname.lower() != "unknown":
                hit_names_areas[pname] = hit_names_areas.get(pname, 0.0) + inter.area

        if hit_geoms:
            # Dissolve overlaps inside this ZCTA so shared boundaries are NEVER double-counted
            dissolved = polygonal_only(make_valid(unary_union(hit_geoms)))
            park_area_m2 = dissolved.area if dissolved else 0.0
        else:
            park_area_m2 = 0.0

        park_acres = round(park_area_m2 / SQM_PER_ACRE, 2)
        park_share_pct = round(min(100.0, (park_area_m2 / max(land_area_m2, 1.0)) * 100.0), 2)
        park_count = len(hit_geoms)
        top_parks_list = [
            name for name, _ in sorted(hit_names_areas.items(), key=lambda kv: kv[1], reverse=True)[:3]
        ]
        top_parks = "; ".join(top_parks_list) if top_parks_list else "None mapped"

        if pop >= MIN_RESIDENTIAL_POP:
            acres_per_1k: float | None = round(park_acres / (pop / 1000.0), 2)
            sqm_per_cap: float | None = round(park_area_m2 / pop, 1)
            pop_note = ""
        else:
            acres_per_1k = None
            sqm_per_cap = None
            pop_note = f"Excluded from per-capita ranking (POP100 < {MIN_RESIDENTIAL_POP})"

        records.append(
            {
                "idx": idx,
                "zcta": zcta_code,
                "place_name": place_name,
                "pop_2020": pop,
                "housing_units": hu,
                "land_sq_km": land_sq_km,
                "park_count": park_count,
                "park_acres": park_acres,
                "park_acres_per_1000": acres_per_1k,
                "park_sqm_per_capita": sqm_per_cap,
                "park_share_pct": park_share_pct,
                "top_parks": top_parks,
                "pop_note": pop_note,
            }
        )

    # Rank residential ZCTAs by park_acres_per_1000 descending
    ranked = sorted(
        [r for r in records if r["park_acres_per_1000"] is not None],
        key=lambda r: (r["park_acres_per_1000"], r["park_acres"]),
        reverse=True,
    )
    rank_map = {r["zcta"]: rank for rank, r in enumerate(ranked, start=1)}
    for r in records:
        r["rank_per_capita"] = rank_map.get(r["zcta"])

    total_pop = sum(r["pop_2020"] for r in records)
    residential_count = len(ranked)
    excluded_count = len(records) - residential_count
    metro_acres_per_1k = round(metro_total_park_acres / (total_pop / 1000.0), 2)
    metro_sqm_per_cap = round(metro_total_park_area_m2 / total_pop, 1)
    median_acres_per_1k = round(statistics.median(r["park_acres_per_1000"] for r in ranked), 2)
    median_sqm_per_cap = round(statistics.median(r["park_sqm_per_capita"] for r in ranked), 1)

    beat_nrpa = sum(1 for r in ranked if r["park_acres_per_1000"] >= NRPA_MEDIAN_ACRES_PER_1000)
    below_nrpa = residential_count - beat_nrpa
    below_who_9 = sum(1 for r in ranked if r["park_sqm_per_capita"] < WHO_SQM_PER_CAPITA)
    zero_park_res = sum(1 for r in ranked if r["park_acres"] == 0)

    # Also compute City of Austin ZCTAs subset (place_name == 'Austin')
    austin_city_ranked = [r for r in ranked if r["place_name"] == "Austin"]
    austin_city_pop = sum(r["pop_2020"] for r in austin_city_ranked)
    austin_city_acres = round(sum(r["park_acres"] for r in austin_city_ranked), 1)
    austin_city_median = (
        round(statistics.median(r["park_acres_per_1000"] for r in austin_city_ranked), 2)
        if austin_city_ranked
        else None
    )

    top5 = [
        {
            "zcta": r["zcta"],
            "place_name": r["place_name"],
            "pop_2020": r["pop_2020"],
            "park_acres": r["park_acres"],
            "park_acres_per_1000": r["park_acres_per_1000"],
            "park_sqm_per_capita": r["park_sqm_per_capita"],
            "top_parks": r["top_parks"],
        }
        for r in ranked[:5]
    ]
    bottom5_nonzero = [
        {
            "zcta": r["zcta"],
            "place_name": r["place_name"],
            "pop_2020": r["pop_2020"],
            "park_acres": r["park_acres"],
            "park_acres_per_1000": r["park_acres_per_1000"],
            "park_sqm_per_capita": r["park_sqm_per_capita"],
            "top_parks": r["top_parks"],
        }
        for r in ranked[-5:]
    ]

    p90_idx = max(0, int(math.floor(0.10 * len(ranked))))
    p10_idx = min(len(ranked) - 1, int(math.floor(0.90 * len(ranked))))
    p90_val = ranked[p90_idx]["park_acres_per_1000"]
    p10_val = ranked[p10_idx]["park_acres_per_1000"]
    p90_p10_ratio = round(p90_val / p10_val, 1) if p10_val and p10_val > 0 else None

    summary = {
        "case_id": "austin-parks-zcta",
        "title": "Austin Metroplex Parks per Capita by ZCTA",
        "cbsa": "12420",
        "cbsa_name": cbsa_name,
        "generated_at_utc": generated_at,
        "equal_area_crs": EQUAL_AREA_CRS,
        "min_residential_pop": MIN_RESIDENTIAL_POP,
        "sources": {
            "boundaries": "US Census Bureau TIGERweb 2020 ZCTA5 (PUMA_TAD_TAZ_UGA_ZCTA MapServer/1)",
            "population": "US Census Bureau 2020 Decennial Census POP100 (ZCTA5)",
            "places": "US Census Bureau TIGERweb Places & CDPs (MapServer/4,5)",
            "parks": "Trust for Public Land ParkServe Production (ParkServe_ProdNew MapServer/2)",
        },
        "park_access_counts_raw": access_counts,
        "parks_fetched_unclipped": len(parks_raw),
        "parks_public_retained": len(parks_ea),
        "park_access_filter": "park_access = 3 (Open Access only per Dom_Park_Access_1)",
        "total_zctas": len(records),
        "residential_zctas": residential_count,
        "excluded_low_pop_zctas": excluded_count,
        "total_pop_2020": total_pop,
        "metro_dissolved_park_acres": round(metro_total_park_acres, 1),
        "metro_acres_per_1000": metro_acres_per_1k,
        "metro_sqm_per_capita": metro_sqm_per_cap,
        "median_zcta_acres_per_1000": median_acres_per_1k,
        "median_zcta_sqm_per_capita": median_sqm_per_cap,
        "nrpa_benchmark_acres_per_1000": NRPA_MEDIAN_ACRES_PER_1000,
        "zctas_meeting_nrpa": beat_nrpa,
        "zctas_below_nrpa": below_nrpa,
        "who_min_sqm_per_capita": WHO_SQM_PER_CAPITA,
        "zctas_below_who_9sqm": below_who_9,
        "residential_zctas_zero_park": zero_park_res,
        "p90_acres_per_1000": p90_val,
        "p10_acres_per_1000": p10_val,
        "p90_to_p10_ratio": p90_p10_ratio,
        "austin_primary_zctas": len(austin_city_ranked),
        "austin_primary_pop_2020": austin_city_pop,
        "austin_primary_park_acres_sum": austin_city_acres,
        "austin_primary_median_acres_per_1000": austin_city_median,
        "top_5_residential": top5,
        "bottom_5_residential": bottom5_nonzero,
    }

    print("6) Exporting simplified RFC 7946 GeoJSON assets...")
    # Simplify ZCTA geometries gently in WGS84 while preserving topology
    zcta_simp = zcta_raw.geometry.simplify(0.00045, preserve_topology=True)
    zcta_features_out = []
    for r in records:
        shp = polygonal_only(make_valid(zcta_simp.iloc[r["idx"]]))
        if shp is None:
            shp = polygonal_only(make_valid(zcta_raw.geometry.iloc[r["idx"]]))
        geom_dict = mapping(shp)
        geom_dict["coordinates"] = round_coords(geom_dict["coordinates"], 5)
        props = {k: v for k, v in r.items() if k != "idx"}
        zcta_features_out.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": geom_dict,
            }
        )

    zcta_fc = {
        "type": "FeatureCollection",
        "properties": summary,
        "features": zcta_features_out,
    }
    zcta_out = OUT_DIR / "austin-parks-zcta.geojson"
    zcta_out.write_text(json.dumps(zcta_fc, separators=(",", ":")), encoding="utf-8")

    # Export top 150 largest public-access parks intersecting retained ZCTAs for overlay
    parks_ea["area_m2"] = parks_ea.geometry.area
    parks_in_zcta_idx = []
    for p_idx, prow in parks_ea.iterrows():
        if prow.geometry.intersects(metro_union_ea):
            parks_in_zcta_idx.append((p_idx, prow["area_m2"]))
    parks_in_zcta_idx.sort(key=lambda kv: kv[1], reverse=True)
    top_park_indices = [idx for idx, _ in parks_in_zcta_idx[:150]]

    # Transform back to WGS84 for simplified overlay
    park_feats_out = []
    for p_idx in top_park_indices:
        shp = parks_ea.geometry.iloc[p_idx]
        # Clip cleanly to metro union so edge regional parks stay tidy
        clipped = polygonal_only(make_valid(shp.intersection(metro_union_ea)))
        if clipped is None or clipped.area < 1000:
            continue
        wgs = gpd.GeoSeries([clipped], crs=EQUAL_AREA_CRS).to_crs("EPSG:4326").iloc[0]
        wgs_simp = polygonal_only(make_valid(wgs.simplify(0.00025, preserve_topology=True)))
        if wgs_simp is None:
            continue
        geom_dict = mapping(wgs_simp)
        geom_dict["coordinates"] = round_coords(geom_dict["coordinates"], 5)
        prow = parks_ea.iloc[p_idx]
        park_feats_out.append(
            {
                "type": "Feature",
                "properties": {
                    "park_name": str(prow.get("park_name") or "Unnamed Public Park").strip(),
                    "designation": str(prow.get("park_designation") or "").strip(),
                    "owner": str(prow.get("park_local_owner") or "").strip(),
                    "park_access": "Open Access",
                    "acres": round(clipped.area / SQM_PER_ACRE, 1),
                },
                "geometry": geom_dict,
            }
        )

    parks_fc = {
        "type": "FeatureCollection",
        "properties": {
            "source": "Trust for Public Land ParkServe Production (MapServer/2)",
            "note": "Top 150 largest public-access parks clipped to Austin MSA ZCTAs for overlay display",
            "generated_at_utc": generated_at,
        },
        "features": park_feats_out,
    }
    parks_out = OUT_DIR / "austin-parks-footprint.geojson"
    parks_out.write_text(json.dumps(parks_fc, separators=(",", ":")), encoding="utf-8")

    summary_out = OUT_DIR / "austin-parks-zcta-summary.json"
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== DONE ===")
    print(f"ZCTA GeoJSON:  {zcta_out} ({zcta_out.stat().st_size / 1024:.1f} KB, {len(zcta_features_out)} features)")
    print(f"Parks GeoJSON: {parks_out} ({parks_out.stat().st_size / 1024:.1f} KB, {len(park_feats_out)} features)")
    print(f"Summary JSON:  {summary_out}")
    print(
        f"Summary: {residential_count} residential ZCTAs (pop {total_pop:,}), "
        f"{metro_total_park_acres:,.1f} dissolved park acres, "
        f"metro={metro_acres_per_1k} ac/1k ({metro_sqm_per_cap} m2/cap), "
        f"median={median_acres_per_1k} ac/1k, "
        f"meet NRPA 10.8={beat_nrpa}/{residential_count}, below WHO 9m2={below_who_9}/{residential_count}"
    )
    print("Top 5 residential:")
    for r in top5:
        print(" ", r)
    print("Bottom 5 residential:")
    for r in bottom5_nonzero:
        print(" ", r)


if __name__ == "__main__":
    main()
