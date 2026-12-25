#!/usr/bin/env python3
"""Build verified Houston / Harris County (FIPS 48201) FEMA Flood Risk vs. Population Density by ZCTA5.

Sources (100% live public federal datasets):
- US Census Bureau TIGERweb State_County boundary (MapServer/1, STATE='48' AND COUNTY='201')
- US Census Bureau TIGERweb 2020 Census ZCTA5 polygons & POP100/HU100/AREALAND (MapServer/1)
- US Census Bureau TIGERweb Incorporated Places & CDPs (Places_CouSub_ConCity_SubMCD MapServer/4,5)
- FEMA National Flood Hazard Layer Reduced Set (USA_Flood_Hazard_Reduced_Set_gdb FeatureServer/0, SFHA_TF='T')
- FEMA National Risk Index Census Tracts (National_Risk_Index_Census_Tracts FeatureServer/0)
- OpenFEMA Disaster Declarations Summaries v2 (fipsStateCode='48' and fipsCountyCode='201')

Methodology:
- All area calculations and spatial overlays use NAD83 / Conus Albers Equal Area (EPSG:5070).
- Retain ZCTAs whose centroid lies inside Harris County OR >= 25% of area lies inside Harris County.
- Query FEMA NFHL 100-yr Special Flood Hazard Area (SFHA_TF='T') over the UNCLIPPED bbox of retained ZCTAs.
- Dissolve (unary_union) SFHA and Floodway polygons BEFORE intersecting with ZCTAs so overlapping
  flood zone panels are never double-counted.
- Allocate FEMA NRI tract-level Riverine (RFLD_EALT) and Coastal (CFLD_EALT) Expected Annual Loss USD
  into ZCTAs via exact EPSG:5070 area-weighting (intersection_area / tract_area).
- ZCTAs with POP100 < 500 are flagged and excluded from rankings and choropleth extremes.
- Area-proportional est_pop_in_sfha assumes uniform density within each ZCTA (flagged in metadata/caveat).
"""

from __future__ import annotations

import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import requests
from shapely import make_valid
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "cases"

COUNTY_URL = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/State_County/MapServer/1/query"
ZCTA_URL = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/PUMA_TAD_TAZ_UGA_ZCTA/MapServer/1/query"
PLACES_INC_URL = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Places_CouSub_ConCity_SubMCD/MapServer/4/query"
PLACES_CDP_URL = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Places_CouSub_ConCity_SubMCD/MapServer/5/query"
NFHL_URL = "https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/USA_Flood_Hazard_Reduced_Set_gdb/FeatureServer/0/query"
NRI_URL = "https://services.arcgis.com/XG15cJAlne2vxtgt/arcgis/rest/services/National_Risk_Index_Census_Tracts/FeatureServer/0/query"
OPENFEMA_URL = "https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries"

EQUAL_AREA_CRS = "EPSG:5070"
SQM_PER_ACRE = 4046.8564224
SQM_PER_SQMI = 2_589_988.110336
MIN_RESIDENTIAL_POP = 500
HEADERS = {"User-Agent": "HumboldtGeoAI/1.0 (https://humboldt.sounny.com)"}
STORM_FLOOD_TYPES = {
    "Flood",
    "Hurricane",
    "Severe Storm",
    "Severe Storm(s)",
    "Coastal Storm",
    "Tropical Storm",
}

SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def fetch_json(url: str, params: dict[str, Any], timeout: int = 90, retries: int = 4) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = SESSION.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and "error" in data:
                raise RuntimeError(f"ArcGIS error from {url}: {data['error']}")
            return data
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                wait = 2.0 * (attempt + 1)
                print(f"  retry {attempt + 1}/{retries - 1} for {url} after: {exc} (sleep {wait}s)")
                time.sleep(wait)
    raise RuntimeError(f"Failed after {retries} attempts on {url}: {last_err}")


def fetch_paginated_geojson(
    url: str,
    base_params: dict[str, Any],
    page_size: int = 500,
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
        batch = fetch_json(url, params, timeout=120)
        feats = batch.get("features") or []
        features.extend(feats)
        print(f"  [{label}] offset={offset} got={len(feats)} total={len(features)}", flush=True)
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

    print("1) Fetching Harris County (FIPS 48201) boundary...", flush=True)
    county_data = fetch_json(
        COUNTY_URL,
        {
            "where": "STATE='48' AND COUNTY='201'",
            "outFields": "STATE,COUNTY,GEOID,NAME,BASENAME,AREALAND,AREAWATER",
            "outSR": "4326",
            "f": "geojson",
        },
    )
    county_gdf = clean_gdf(county_data.get("features") or [])
    if len(county_gdf) != 1:
        raise RuntimeError(f"Expected 1 Harris County polygon, got {len(county_gdf)}")
    county_name = str(county_gdf.iloc[0]["NAME"])
    minx, miny, maxx, maxy = county_gdf.total_bounds
    c_bbox = f"{minx:.5f},{miny:.5f},{maxx:.5f},{maxy:.5f}"
    print(f"   County: {county_name}, bbox={c_bbox}", flush=True)

    county_ea = county_gdf.to_crs(EQUAL_AREA_CRS)
    county_poly_ea = unary_union(county_ea.geometry)

    print("2) Fetching 2020 Census ZCTA5 polygons intersecting Harris County...", flush=True)
    zcta_feats = fetch_paginated_geojson(
        ZCTA_URL,
        {
            "where": "1=1",
            "geometry": c_bbox,
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "ZCTA5,BASENAME,POP100,HU100,AREALAND,AREAWATER",
        },
        page_size=250,
        label="zcta5",
    )
    zcta_raw = clean_gdf(zcta_feats)
    zcta_raw["ZCTA5"] = zcta_raw["ZCTA5"].astype(str).str.zfill(5)
    zcta_raw = zcta_raw.drop_duplicates(subset=["ZCTA5"]).reset_index(drop=True)
    zcta_ea_all = zcta_raw.to_crs(EQUAL_AREA_CRS)

    keep_indices: list[int] = []
    for idx, row in zcta_ea_all.iterrows():
        geom = row.geometry
        if geom.is_empty or geom.area <= 0:
            continue
        if county_poly_ea.contains(geom.centroid):
            keep_indices.append(idx)
            continue
        inter = geom.intersection(county_poly_ea)
        if not inter.is_empty and (inter.area / geom.area) >= 0.25:
            keep_indices.append(idx)

    zcta_ea = zcta_ea_all.loc[keep_indices].copy().reset_index(drop=True)
    zcta_wgs = zcta_ea.to_crs("EPSG:4326")
    zminx, zminy, zmaxx, zmaxy = zcta_wgs.total_bounds
    z_bbox = f"{zminx:.5f},{zminy:.5f},{zmaxx:.5f},{zmaxy:.5f}"
    print(f"   Retained {len(zcta_ea)} Harris County ZCTAs, unclipped bbox={z_bbox}", flush=True)

    print("3) Fetching Census Places & CDPs for neighborhood labels...", flush=True)
    place_feats = fetch_paginated_geojson(
        PLACES_INC_URL,
        {
            "where": "1=1",
            "geometry": z_bbox,
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "NAME,BASENAME",
        },
        page_size=250,
        label="places_inc",
    )
    cdp_feats = fetch_paginated_geojson(
        PLACES_CDP_URL,
        {
            "where": "1=1",
            "geometry": z_bbox,
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "NAME,BASENAME",
        },
        page_size=250,
        label="places_cdp",
    )
    places_gdf = clean_gdf(place_feats + cdp_feats).to_crs(EQUAL_AREA_CRS)
    places_sindex = places_gdf.sindex

    print("4) Fetching FEMA NFHL Special Flood Hazard Area (SFHA_TF='T') over UNCLIPPED ZCTA bbox...", flush=True)
    sfha_feats = fetch_paginated_geojson(
        NFHL_URL,
        {
            "where": "SFHA_TF='T'",
            "geometry": z_bbox,
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "FLD_ZONE,ZONE_SUBTY,SFHA_TF,esri_symbology",
            "maxAllowableOffset": "0.00015",
        },
        page_size=600,
        label="nfhl_sfha",
    )
    sfha_ea = clean_gdf(sfha_feats).to_crs(EQUAL_AREA_CRS)
    sfha_ea["geometry"] = sfha_ea.geometry.apply(polygonal_only)
    sfha_ea = sfha_ea[sfha_ea.geometry.notnull()].reset_index(drop=True)
    sfha_ea["FLD_ZONE"] = sfha_ea["FLD_ZONE"].fillna("Unknown").astype(str)
    sfha_ea["ZONE_SUBTY"] = sfha_ea["ZONE_SUBTY"].fillna("").astype(str)

    print(f"   Dissolving {len(sfha_ea)} SFHA polygons in {EQUAL_AREA_CRS} BEFORE clipping...", flush=True)
    sfha_union = make_valid(unary_union(list(sfha_ea.geometry)))
    sfha_union = polygonal_only(sfha_union)

    fw_mask = sfha_ea["ZONE_SUBTY"].str.contains("floodway", case=False, na=False)
    fw_geoms = list(sfha_ea.loc[fw_mask, "geometry"])
    floodway_union = polygonal_only(make_valid(unary_union(fw_geoms))) if fw_geoms else None
    print(f"   Dissolved SFHA={sfha_union.area / SQM_PER_ACRE:,.1f} ac; Floodway polys={len(fw_geoms)}", flush=True)

    # Pre-group flood zones by FLD_ZONE for fast dominant zone lookup
    zone_unions: dict[str, Any] = {}
    for zcode, grp in sfha_ea.groupby("FLD_ZONE"):
        u = polygonal_only(make_valid(unary_union(list(grp.geometry))))
        if u is not None and not u.is_empty:
            zone_unions[zcode] = u
    print(f"   Flood zones dissolved: {sorted(zone_unions.keys())}", flush=True)

    print("5) Fetching FEMA National Risk Index Census Tracts over ZCTA bbox...", flush=True)
    nri_feats = fetch_paginated_geojson(
        NRI_URL,
        {
            "where": "1=1",
            "geometry": z_bbox,
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "TRACTFIPS,POPULATION,IFLD_EALT,CFLD_EALT,IFLD_RISKS,RISK_SCORE,RISK_RATNG",
            "maxAllowableOffset": "0.0002",
        },
        page_size=1000,
        label="fema_nri",
    )
    nri_ea = clean_gdf(nri_feats).to_crs(EQUAL_AREA_CRS)
    nri_ea["geometry"] = nri_ea.geometry.apply(polygonal_only)
    nri_ea = nri_ea[nri_ea.geometry.notnull()].reset_index(drop=True)
    nri_ea["tract_area"] = nri_ea.geometry.area
    nri_ea["IFLD_EALT"] = nri_ea["IFLD_EALT"].fillna(0).astype(float).clip(lower=0)
    nri_ea["CFLD_EALT"] = nri_ea["CFLD_EALT"].fillna(0).astype(float).clip(lower=0)
    nri_ea["IFLD_RISKS"] = nri_ea["IFLD_RISKS"].fillna(0).astype(float).clip(lower=0)
    nri_ea["flood_eal_total"] = nri_ea["IFLD_EALT"] + nri_ea["CFLD_EALT"]
    nri_sindex = nri_ea.sindex

    print("6) Fetching OpenFEMA Disaster Declarations v2 for Harris County (48201)...", flush=True)
    of_data = fetch_json(
        OPENFEMA_URL,
        {
            "$filter": "fipsStateCode eq '48' and fipsCountyCode eq '201'",
            "$orderby": "declarationDate desc",
            "$top": 1000,
        },
        timeout=60,
    )
    of_rows = of_data.get("DisasterDeclarationsSummaries") or []
    # Deduplicate by disasterNumber so one event with multiple rows isn't double-counted
    seen_disasters: dict[str, dict[str, Any]] = {}
    for r in of_rows:
        dn = str(r.get("disasterNumber") or r.get("femaDeclarationString") or "")
        if dn and dn not in seen_disasters:
            seen_disasters[dn] = r
    unique_disasters = list(seen_disasters.values())
    flood_storm_disasters = [
        r for r in unique_disasters if str(r.get("incidentType") or "") in STORM_FLOOD_TYPES
    ]
    latest_decls = [
        {
            "id": r.get("femaDeclarationString"),
            "disaster_number": r.get("disasterNumber"),
            "date": str(r.get("declarationDate") or "")[:10],
            "type": r.get("incidentType"),
            "title": r.get("declarationTitle"),
        }
        for r in unique_disasters[:6]
    ]
    print(
        f"   OpenFEMA: {len(of_rows)} raw rows, {len(unique_disasters)} unique declarations, "
        f"{len(flood_storm_disasters)} flood/hurricane/storm",
        flush=True,
    )

    print("7) Computing per-ZCTA equal-area flood risk & density metrics...", flush=True)
    records: list[dict[str, Any]] = []
    county_sfha_union = sfha_union.intersection(county_poly_ea)
    county_sfha_acres = county_sfha_union.area / SQM_PER_ACRE
    county_area_acres = county_poly_ea.area / SQM_PER_ACRE
    county_sfha_pct = (county_sfha_union.area / county_poly_ea.area) * 100.0

    for _, row in zcta_ea.iterrows():
        zcta = str(row["ZCTA5"])
        geom = polygonal_only(make_valid(row.geometry))
        if geom is None or geom.area <= 0:
            continue

        pop = int(row["POP100"] or 0)
        hu = int(row["HU100"] or 0)
        area_land_sqm = float(row["AREALAND"] or 0)
        total_sqmi = geom.area / SQM_PER_SQMI
        land_sqmi = (area_land_sqm / SQM_PER_SQMI) if area_land_sqm > 0 else total_sqmi
        total_acres = geom.area / SQM_PER_ACRE

        # Largest overlapping place/CDP name
        place_name = "Unincorporated Harris"
        best_place_area = 0.0
        for p_idx in places_sindex.intersection(geom.bounds):
            p_row = places_gdf.iloc[p_idx]
            inter_p = geom.intersection(p_row.geometry)
            if not inter_p.is_empty and inter_p.area > best_place_area:
                best_place_area = inter_p.area
                place_name = str(p_row.get("BASENAME") or p_row.get("NAME") or "Unincorporated Harris")

        # Dissolved SFHA & Floodway overlap
        sfha_inter = geom.intersection(sfha_union)
        sfha_area_sqm = sfha_inter.area if not sfha_inter.is_empty else 0.0
        sfha_acres = sfha_area_sqm / SQM_PER_ACRE
        sfha_pct_raw = min(100.0, (sfha_area_sqm / geom.area) * 100.0)

        fw_area_sqm = 0.0
        if floodway_union is not None:
            fw_inter = geom.intersection(floodway_union)
            fw_area_sqm = fw_inter.area if not fw_inter.is_empty else 0.0
        fw_pct_raw = min(100.0, (fw_area_sqm / geom.area) * 100.0)

        # Dominant flood zone by area inside ZCTA
        dom_zone = "None"
        best_z_area = 0.0
        for zcode, z_u in zone_unions.items():
            if not geom.intersects(z_u):
                continue
            inter_z = geom.intersection(z_u)
            if not inter_z.is_empty and inter_z.area > best_z_area:
                best_z_area = inter_z.area
                dom_zone = zcode

        # Area-weighted FEMA NRI flood EAL & risk score
        nri_eal_sum = 0.0
        nri_rfld_eal = 0.0
        nri_cfld_eal = 0.0
        risk_wt_num = 0.0
        risk_wt_den = 0.0
        for t_idx in nri_sindex.intersection(geom.bounds):
            t_row = nri_ea.iloc[t_idx]
            t_area = float(t_row["tract_area"])
            if t_area <= 0:
                continue
            inter_t = geom.intersection(t_row.geometry)
            if inter_t.is_empty or inter_t.area <= 0:
                continue
            frac = min(1.0, inter_t.area / t_area)
            nri_rfld_eal += frac * float(t_row["IFLD_EALT"])
            nri_cfld_eal += frac * float(t_row["CFLD_EALT"])
            nri_eal_sum += frac * float(t_row["flood_eal_total"])
            if float(t_row["IFLD_RISKS"]) > 0:
                risk_wt_num += inter_t.area * float(t_row["IFLD_RISKS"])
                risk_wt_den += inter_t.area

        is_res = pop >= MIN_RESIDENTIAL_POP
        density = round(pop / land_sqmi, 1) if (is_res and land_sqmi > 0) else None
        sfha_share_pct = round(sfha_pct_raw, 2) if is_res else None
        fw_share_pct = round(fw_pct_raw, 2) if is_res else None
        est_pop_sfha = int(round(pop * (sfha_pct_raw / 100.0))) if is_res else None
        nri_risk_score = round(risk_wt_num / risk_wt_den, 1) if (is_res and risk_wt_den > 0) else None

        records.append(
            {
                "zcta": zcta,
                "place_name": place_name,
                "pop_2020": pop,
                "housing_units": hu,
                "land_sq_mi": round(land_sqmi, 2),
                "total_acres": round(total_acres, 1),
                "is_residential": is_res,
                "pop_density_sqmi": density,
                "sfha_acres": round(sfha_acres, 1),
                "sfha_share_pct": sfha_share_pct,
                "floodway_share_pct": fw_share_pct,
                "est_pop_in_sfha": est_pop_sfha,
                "dominant_flood_zone": dom_zone,
                "nri_flood_eal_usd": int(round(nri_eal_sum)) if is_res else None,
                "nri_rfld_eal_usd": int(round(nri_rfld_eal)) if is_res else None,
                "nri_cfld_eal_usd": int(round(nri_cfld_eal)) if is_res else None,
                "nri_rfld_risk_score": nri_risk_score,
                "pop_note": None if is_res else f"Excluded from rankings (<{MIN_RESIDENTIAL_POP} residents)",
                "_geom_ea": geom,
            }
        )

    # Rank residential ZCTAs by sfha_share_pct descending (1 = highest floodplain share)
    res_records = [r for r in records if r["is_residential"]]
    res_sorted = sorted(res_records, key=lambda r: (r["sfha_share_pct"] or 0.0), reverse=True)
    rank_map = {r["zcta"]: i + 1 for i, r in enumerate(res_sorted)}
    for r in records:
        r["rank_sfha_share"] = rank_map.get(r["zcta"])

    total_pop = sum(r["pop_2020"] for r in records)
    total_est_pop_sfha = sum(r["est_pop_in_sfha"] or 0 for r in res_records)
    total_nri_eal_usd = sum(r["nri_flood_eal_usd"] or 0 for r in res_records)
    median_sfha_pct = statistics.median([r["sfha_share_pct"] or 0.0 for r in res_records])
    median_density = statistics.median([r["pop_density_sqmi"] or 0.0 for r in res_records])
    zctas_over_25_sfha = sum(1 for r in res_records if (r["sfha_share_pct"] or 0.0) >= 25.0)
    zctas_over_40_sfha = sum(1 for r in res_records if (r["sfha_share_pct"] or 0.0) >= 40.0)
    high_dens_high_flood = [
        r
        for r in res_records
        if (r["pop_density_sqmi"] or 0.0) >= 5000.0 and (r["sfha_share_pct"] or 0.0) >= 25.0
    ]
    high_dens_high_flood.sort(key=lambda r: (r["est_pop_in_sfha"] or 0), reverse=True)

    meta_props = {
        "case_id": "houston-flood-zcta",
        "county_name": county_name,
        "county_fips": "48201",
        "generated_at": generated_at,
        "equal_area_crs": EQUAL_AREA_CRS,
        "total_zctas": len(records),
        "residential_zctas": len(res_records),
        "excluded_low_pop_zctas": len(records) - len(res_records),
        "total_pop_2020": int(total_pop),
        "county_area_acres": round(county_area_acres, 1),
        "county_sfha_acres": round(county_sfha_acres, 1),
        "county_sfha_share_pct": round(county_sfha_pct, 2),
        "median_zcta_sfha_share_pct": round(median_sfha_pct, 2),
        "median_zcta_pop_density_sqmi": round(median_density, 1),
        "est_total_pop_in_sfha": int(total_est_pop_sfha),
        "est_pop_share_in_sfha_pct": round((total_est_pop_sfha / total_pop) * 100.0, 2) if total_pop > 0 else 0.0,
        "total_nri_flood_eal_usd": int(total_nri_eal_usd),
        "zctas_ge_25pct_sfha": zctas_over_25_sfha,
        "zctas_ge_40pct_sfha": zctas_over_40_sfha,
        "high_density_high_flood_count": len(high_dens_high_flood),
        "openfema_total_declarations": len(unique_disasters),
        "openfema_flood_storm_declarations": len(flood_storm_disasters),
        "openfema_latest_declarations": latest_decls,
        "methodology_note": (
            "FEMA NFHL SFHA (SFHA_TF='T') dissolved in EPSG:5070 before clipping to 2020 Census ZCTA5. "
            "FEMA NRI tract flood Expected Annual Loss (inland IFLD + coastal CFLD) area-weighted to ZCTAs. "
            "Est. residents in SFHA is area-proportional within each ZCTA."
        ),
    }

    print("8) Writing simplified display GeoJSONs & summary JSON...", flush=True)
    # ZCTA GeoJSON (simplify at 65m in EPSG:5070, reproject to 4326, round 5 decimals)
    z_features: list[dict[str, Any]] = []
    gdf_out = gpd.GeoDataFrame(
        [{k: v for k, v in r.items() if k != "_geom_ea"} for r in records],
        geometry=[r["_geom_ea"].simplify(65.0, preserve_topology=True) for r in records],
        crs=EQUAL_AREA_CRS,
    ).to_crs("EPSG:4326")
    gdf_out = gdf_out.sort_values(by=["is_residential", "sfha_share_pct"], ascending=[False, False], na_position="last")
    for _, row in gdf_out.iterrows():
        props = {k: (None if (v != v) else v) for k, v in row.items() if k != "geometry"}
        geom_json = mapping(row.geometry)
        geom_json["coordinates"] = round_coords(geom_json["coordinates"], 5)
        z_features.append({"type": "Feature", "geometry": geom_json, "properties": props})

    zcta_fc = {"type": "FeatureCollection", "properties": meta_props, "features": z_features}
    zcta_out_path = OUT_DIR / "houston-flood-zcta.geojson"
    zcta_out_path.write_text(json.dumps(zcta_fc, separators=(",", ":")), encoding="utf-8")

    # Flood overlay GeoJSON: county-clipped dissolved SFHA polygons >= 15 acres, simplified at 110m
    print("   Building dissolved SFHA overlay GeoJSON...", flush=True)
    overlay_geoms = []
    raw_parts = list(county_sfha_union.geoms) if hasattr(county_sfha_union, "geoms") else [county_sfha_union]
    min_overlay_sqm = 25.0 * SQM_PER_ACRE
    for part in raw_parts:
        if part.geom_type in ("Polygon", "MultiPolygon") and part.area >= min_overlay_sqm:
            simp = part.simplify(110.0, preserve_topology=True)
            if not simp.is_empty:
                overlay_geoms.append((part.area / SQM_PER_ACRE, simp))
    overlay_geoms.sort(key=lambda t: t[0], reverse=True)
    overlay_geoms = overlay_geoms[:140]
    ov_gdf = gpd.GeoDataFrame(
        [{"sfha_acres": round(a, 1)} for a, _ in overlay_geoms],
        geometry=[g for _, g in overlay_geoms],
        crs=EQUAL_AREA_CRS,
    ).to_crs("EPSG:4326")
    ov_features = []
    for _, row in ov_gdf.iterrows():
        gj = mapping(row.geometry)
        gj["coordinates"] = round_coords(gj["coordinates"], 4)
        ov_features.append({"type": "Feature", "geometry": gj, "properties": {"sfha_acres": row["sfha_acres"]}})

    ov_out_path = OUT_DIR / "houston-flood-sfha-overlay.geojson"
    ov_out_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "properties": {"source": "FEMA NFHL Reduced Set (SFHA_TF='T', dissolved EPSG:5070, >=25 ac polygons)"},
                "features": ov_features,
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )

    def slim(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        keys = (
            "zcta",
            "place_name",
            "pop_2020",
            "pop_density_sqmi",
            "sfha_acres",
            "sfha_share_pct",
            "floodway_share_pct",
            "est_pop_in_sfha",
            "dominant_flood_zone",
            "nri_flood_eal_usd",
            "nri_rfld_risk_score",
            "rank_sfha_share",
        )
        return [{k: r[k] for k in keys} for r in items]

    summary = {
        "meta": meta_props,
        "top_10_by_sfha_share": slim(
            sorted(res_records, key=lambda r: r["sfha_share_pct"] or 0, reverse=True)[:10]
        ),
        "top_10_by_est_pop_in_sfha": slim(
            sorted(res_records, key=lambda r: r["est_pop_in_sfha"] or 0, reverse=True)[:10]
        ),
        "top_10_by_nri_flood_eal": slim(
            sorted(res_records, key=lambda r: r["nri_flood_eal_usd"] or 0, reverse=True)[:10]
        ),
        "high_density_high_flood_zctas": slim(high_dens_high_flood[:12]),
        "bottom_5_low_sfha": slim(sorted(res_records, key=lambda r: r["sfha_share_pct"] or 0)[:5]),
        "outputs": {
            "zcta_geojson_bytes": zcta_out_path.stat().st_size,
            "overlay_geojson_bytes": ov_out_path.stat().st_size,
            "overlay_polygon_count": len(ov_features),
        },
    }
    summary_path = OUT_DIR / "houston-flood-zcta-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nDONE!", flush=True)
    print(f"  {zcta_out_path.name}: {zcta_out_path.stat().st_size / 1024:.1f} KB ({len(z_features)} ZCTAs)")
    print(
        f"  {ov_out_path.name}: {ov_out_path.stat().st_size / 1024:.1f} KB "
        f"({len(ov_features)} dissolved SFHA polygons)"
    )
    print(f"  {summary_path.name}: {summary_path.stat().st_size / 1024:.1f} KB")
    print(
        f"  County SFHA: {meta_props['county_sfha_share_pct']}% | "
        f"Est pop in SFHA: {meta_props['est_total_pop_in_sfha']:,} "
        f"({meta_props['est_pop_share_in_sfha_pct']}%) | "
        f"NRI EAL: ${meta_props['total_nri_flood_eal_usd']:,} | "
        f"OpenFEMA: {meta_props['openfema_total_declarations']} decls "
        f"({meta_props['openfema_flood_storm_declarations']} flood/storm)"
    )


if __name__ == "__main__":
    main()
