"""OpenArcGIS Conversion & Cartographic Publishing Toolbox.

Recreates ArcGIS Conversion and Web Map Publishing tools on open standards:
- convert_spatial_format: Converts GeoJSON to CSV (with WKT/LatLon), KML, and WKT.
- generate_leaflet_html: Produces a standalone, XSS-safe interactive HTML Leaflet map.
"""

from __future__ import annotations

import csv
import html
import io
import json
from typing import Any, Dict, List, Union
from xml.sax.saxutils import escape as xml_escape

from shapely.geometry import shape

from humboldt_geoai.validation import load_geojson_input


def _kml_geometry(geom: Dict[str, Any]) -> List[str]:
    """Serialize a GeoJSON geometry dict into KML XML fragments."""
    g_type = geom.get("type")
    coords = geom.get("coordinates")
    lines: List[str] = []

    if g_type == "Point" and coords:
        lines.append(f"    <Point><coordinates>{coords[0]},{coords[1]},0</coordinates></Point>")
    elif g_type == "LineString" and coords:
        coord_str = " ".join(f"{pt[0]},{pt[1]},0" for pt in coords)
        lines.append(f"    <LineString><coordinates>{coord_str}</coordinates></LineString>")
    elif g_type == "Polygon" and coords:
        lines.append("    <Polygon>")
        outer = " ".join(f"{pt[0]},{pt[1]},0" for pt in coords[0])
        lines.append(f"      <outerBoundaryIs><LinearRing><coordinates>{outer}</coordinates></LinearRing></outerBoundaryIs>")
        for hole in coords[1:]:
            inner = " ".join(f"{pt[0]},{pt[1]},0" for pt in hole)
            lines.append(f"      <innerBoundaryIs><LinearRing><coordinates>{inner}</coordinates></LinearRing></innerBoundaryIs>")
        lines.append("    </Polygon>")
    elif g_type == "MultiPoint" and coords:
        lines.append("    <MultiGeometry>")
        for pt in coords:
            lines.append(f"      <Point><coordinates>{pt[0]},{pt[1]},0</coordinates></Point>")
        lines.append("    </MultiGeometry>")
    elif g_type == "MultiLineString" and coords:
        lines.append("    <MultiGeometry>")
        for line in coords:
            coord_str = " ".join(f"{pt[0]},{pt[1]},0" for pt in line)
            lines.append(f"      <LineString><coordinates>{coord_str}</coordinates></LineString>")
        lines.append("    </MultiGeometry>")
    elif g_type == "MultiPolygon" and coords:
        lines.append("    <MultiGeometry>")
        for poly in coords:
            lines.extend(_kml_geometry({"type": "Polygon", "coordinates": poly}))
        lines.append("    </MultiGeometry>")
    return lines


def convert_spatial_format(
    geojson_data: Union[str, Dict[str, Any]],
    target_format: str = "csv",
) -> str:
    """ArcGIS Equivalent: Conversion Tools -> To CSV / To KML / To WKT.

    Converts GeoJSON features into CSV (with WKT & Lat/Lon), KML, or WKT formats.
    """
    try:
        obj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    features = []
    if obj.get("type") == "FeatureCollection":
        features = obj.get("features", [])
    elif obj.get("type") == "Feature":
        features = [obj]
    elif "coordinates" in obj:
        features = [{"type": "Feature", "geometry": obj, "properties": {}}]

    t_format = target_format.lower()

    if t_format == "csv":
        output = io.StringIO()
        writer = csv.writer(output)

        prop_keys: List[str] = []
        for f in features:
            for k in (f.get("properties") or {}).keys():
                if k not in prop_keys:
                    prop_keys.append(k)

        headers = ["wkt", "geometry_type", "centroid_lat", "centroid_lon"] + prop_keys
        writer.writerow(headers)

        for f in features:
            geom = f.get("geometry")
            if not geom:
                continue
            s_geom = shape(geom)
            wkt_str = s_geom.wkt
            c = s_geom.centroid
            p = f.get("properties") or {}
            row = [wkt_str, geom.get("type"), round(c.y, 6), round(c.x, 6)]
            for k in prop_keys:
                row.append(p.get(k, ""))
            writer.writerow(row)

        return output.getvalue()

    if t_format == "kml":
        kml_lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<kml xmlns="http://www.opengis.net/kml/2.2">',
            "<Document>",
            "  <name>OpenArcGIS Export</name>",
        ]

        for idx, f in enumerate(features):
            geom = f.get("geometry")
            if not geom:
                continue
            p = f.get("properties") or {}
            name = xml_escape(str(p.get("name") or f"Feature_{idx + 1}"))
            desc = "<br/>".join(
                f"{html.escape(str(k))}: {html.escape(str(v))}" for k, v in p.items()
            ).replace("]]>", "]]]]><![CDATA[>")

            kml_lines.append("  <Placemark>")
            kml_lines.append(f"    <name>{name}</name>")
            kml_lines.append(f"    <description><![CDATA[{desc}]]></description>")
            kml_lines.extend(_kml_geometry(geom))
            kml_lines.append("  </Placemark>")

        kml_lines.append("</Document>")
        kml_lines.append("</kml>")
        return "\n".join(kml_lines)

    if t_format == "wkt":
        lines = []
        for f in features:
            g = f.get("geometry")
            if g:
                lines.append(shape(g).wkt)
        return "\n".join(lines)

    return json.dumps(
        {"error": f"Unsupported target format '{target_format}'. Use csv, kml, or wkt."}
    )


def generate_leaflet_html(
    geojson_data: Union[str, Dict[str, Any]],
    title: str = "OpenArcGIS Spatial Map",
    basemap: str = "positron",
) -> str:
    """ArcGIS Equivalent: Share as Web Map / Export Map.

    Generates a standalone, XSS-safe interactive HTML file visualizing GeoJSON features
    with Leaflet cartography, layer bounds fitting, and popup inspector.
    """
    try:
        obj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    safe_title = html.escape(title or "OpenArcGIS Spatial Map")
    # Prevent </script> breakout when embedding JSON inside <script>
    json_str = json.dumps(obj).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")

    basemap_tiles = {
        "positron": {
            "url": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            "ref_url": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
            "attribution": "&copy; Esri, OpenStreetMap contributors",
            "max_zoom": 16,
        },
        "dark": {
            "url": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            "ref_url": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
            "attribution": "&copy; Esri, OpenStreetMap contributors",
            "max_zoom": 16,
        },
        "osm": {
            "url": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
            "ref_url": "",
            "attribution": "&copy; OpenStreetMap contributors",
            "max_zoom": 19,
        },
    }

    tile = basemap_tiles.get(basemap.lower(), basemap_tiles["positron"])
    ref_layer_js = (
        f"L.tileLayer('{tile['ref_url']}', {{ maxZoom: {tile['max_zoom']} }}).addTo(map);"
        if tile["ref_url"]
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{safe_title}</title>
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <style>
        body {{ margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
        #header {{ background: #0f172a; color: white; padding: 12px 20px; font-weight: 600; display: flex; justify-content: space-between; align-items: center; }}
        #map {{ width: 100vw; height: calc(100vh - 48px); background: #f8fafc; }}
    </style>
</head>
<body>
    <div id="header">
        <div style="display:flex; align-items:center; gap:8px;">
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="22" height="22" aria-hidden="true">
                <rect x="2" y="2" width="60" height="60" rx="15" fill="#132347" stroke="#38BDF8" stroke-opacity="0.4" stroke-width="2"/>
                <circle cx="32" cy="32" r="20" fill="none" stroke="#94A3B8" stroke-opacity="0.35" stroke-width="2"/>
                <g transform="rotate(32 32 32)">
                    <polygon points="32,12 37.5,32 32,29.5" fill="#FB923C"/>
                    <polygon points="32,12 26.5,32 32,29.5" fill="#EA580C"/>
                    <polygon points="32,52 37.5,32 32,34.5" fill="#0284C7"/>
                    <polygon points="32,52 26.5,32 32,34.5" fill="#7DD3FC"/>
                </g>
                <circle cx="32" cy="32" r="4" fill="#F8FAFC"/>
            </svg>
            <span>{safe_title}</span>
        </div>
        <div style="font-size: 0.8rem; font-weight: normal; opacity: 0.8;">Humboldt GeoAI Standalone Map</div>
    </div>
    <div id="map"></div>
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <script>
        function escapeHtml(val) {{
            const div = document.createElement('div');
            div.textContent = val == null ? '' : String(val);
            return div.innerHTML;
        }}

        const map = L.map('map').setView([20, 0], 2);
        L.tileLayer('{tile["url"]}', {{
            attribution: '{tile["attribution"]}',
            maxZoom: {tile["max_zoom"]}
        }}).addTo(map);
        {ref_layer_js}

        const geojsonData = {json_str};

        const layer = L.geoJSON(geojsonData, {{
            style: function() {{
                return {{
                    color: '#0284c7',
                    weight: 2,
                    opacity: 0.8,
                    fillColor: '#38bdf8',
                    fillOpacity: 0.35
                }};
            }},
            pointToLayer: function(feature, latlng) {{
                return L.circleMarker(latlng, {{
                    radius: 7,
                    fillColor: '#fa4616',
                    color: '#ffffff',
                    weight: 1.5,
                    opacity: 1,
                    fillOpacity: 0.9
                }});
            }},
            onEachFeature: function(feature, layer) {{
                if (feature.properties && Object.keys(feature.properties).length > 0) {{
                    let popup = '<table style="font-size:12px; border-collapse:collapse;">';
                    for (const [key, value] of Object.entries(feature.properties)) {{
                        popup += '<tr><td style="font-weight:600; padding:2px 6px; border-bottom:1px solid #eee;">' + escapeHtml(key) + '</td>' +
                                 '<td style="padding:2px 6px; border-bottom:1px solid #eee;">' + escapeHtml(value) + '</td></tr>';
                    }}
                    popup += '</table>';
                    layer.bindPopup(popup);
                }}
            }}
        }}).addTo(map);

        try {{
            const bounds = layer.getBounds();
            if (bounds.isValid()) {{
                map.fitBounds(bounds, {{ padding: [30, 30] }});
            }}
        }} catch(e) {{}}
    </script>
</body>
</html>"""
