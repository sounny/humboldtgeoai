"""Tool profiles, toolsets and MCP annotations for the Humboldt MCP server.

The full registry is about 92 KB of JSON schema, which is too much to ship to a model on
every ``tools/list``. The server therefore lists a small ``core`` profile by default and keeps
every other tool reachable by name through ``tools/call``, ``search_tools`` and ``describe_tool``.
"""

from __future__ import annotations

import os
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

DEFAULT_PROFILE = "core"
PROFILES: Tuple[str, ...] = ("core", "full")
ENV_PROFILE = "GEOAI_MCP_PROFILE"
ENV_TOOLSETS = "GEOAI_MCP_TOOLSETS"

CORE_TOOLS: Tuple[str, ...] = (
    "geocode_locations",
    "reverse_geocode_coordinates",
    "calculate_distance",
    "load_geojson",
    "fetch_geo_boundaries",
    "buffer_geometry",
    "spatial_overlay",
    "spatial_join",
    "clip_features",
    "calculate_geodesic_geometry",
    "calculate_route",
    "query_osm_features",
    "list_layers",
    "inspect_layer",
    "export_layer",
)

# Registry category -> toolset name. Unlisted categories fall into "other".
CATEGORY_TOOLSETS: Dict[str, str] = {
    "Core GIS & Data I/O": "io",
    "Conversion & Publishing": "io",
    "Vector Geoprocessing": "vector",
    "Geodesy & Projections": "geodesy",
    "Spatial Statistics": "stats",
    "Surface & Terrain": "terrain",
    "Network Analysis": "network",
    "Raster & Earth Observation": "raster",
    "Open Data Harvesting": "live",
    "Live Natural Hazards": "live",
    "Live Environment & Climate": "live",
    "Live Context & Open Data": "live",
    "Offline Spatial Analysis": "offline",
    "Spatial Harness Layer Management": "layers",
}
OTHER_TOOLSET = "other"
TOOLSET_NAMES: Tuple[str, ...] = (
    "core",
    "io",
    "vector",
    "geodesy",
    "stats",
    "terrain",
    "network",
    "raster",
    "live",
    "offline",
    "layers",
    OTHER_TOOLSET,
)

# Tools that reach third-party services. Tools in a "live" toolset are always open-world too.
OPEN_WORLD_TOOLS: FrozenSet[str] = frozenset(
    {
        "geocode_locations",
        "reverse_geocode_coordinates",
        "fetch_geo_boundaries",
        "search_stac_imagery",
        "calculate_route",
        "calculate_route_matrix",
        "query_osm_features",
        "query_air_quality",
        "query_climate_weather_grid",
        "query_watershed_flood_discharge",
        "fetch_elevation_grid",
        "elevation_transect_profile",
        "calculate_line_of_sight",
        "run_spatial_pipeline",
    }
)

# Tools that write files or remove stored layers.
WRITER_TOOLS: FrozenSet[str] = frozenset({"export_layer", "clear_layers"})
DESTRUCTIVE_TOOLS: FrozenSet[str] = frozenset({"clear_layers"})

META_TOOLS: Tuple[str, ...] = ("search_tools", "describe_tool")


class ProfileError(ValueError):
    """Raised for an unknown profile or toolset name."""


def toolset_of_category(category: str) -> str:
    return CATEGORY_TOOLSETS.get(category, OTHER_TOOLSET)


def in_toolset(name: str, category: str, toolset: str) -> bool:
    """True when a tool belongs to ``toolset`` (``core`` is the flagship list, others follow categories)."""
    if toolset == "core":
        return name in CORE_TOOLS
    return toolset_of_category(category) == toolset


def parse_toolsets(value: Optional[str]) -> List[str]:
    """Split a comma separated toolset string into validated, de-duplicated names."""
    names: List[str] = []
    for raw in (value or "").replace(";", ",").split(","):
        name = raw.strip().lower()
        if not name:
            continue
        if name == "all":
            name = "full"
        if name != "full" and name not in TOOLSET_NAMES:
            valid = ", ".join(TOOLSET_NAMES + ("all",))
            raise ProfileError(f"Unknown toolset '{name}'. Valid toolsets: {valid}.")
        if name not in names:
            names.append(name)
    return names


def resolve_selection(
    profile: Optional[str] = None,
    toolsets: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Tuple[str, List[str]]:
    """Resolve CLI flags and environment into ``(profile, toolsets)``.

    Explicit ``toolsets`` select exactly those toolsets. Order of precedence: CLI toolsets, CLI
    profile, ``GEOAI_MCP_TOOLSETS``, ``GEOAI_MCP_PROFILE``, then the ``core`` default.
    """
    environ = os.environ if env is None else env
    if profile and toolsets:
        raise ProfileError("Use either --profile or --toolsets, not both.")
    if profile is not None and profile not in PROFILES:
        raise ProfileError(f"Unknown profile '{profile}'. Valid profiles: {', '.join(PROFILES)}.")

    chosen_toolsets = parse_toolsets(toolsets) if toolsets else []
    if not chosen_toolsets and not profile:
        chosen_toolsets = parse_toolsets(environ.get(ENV_TOOLSETS, ""))
    if chosen_toolsets:
        if "full" in chosen_toolsets:
            return "full", []
        return "custom", chosen_toolsets

    effective = profile or (environ.get(ENV_PROFILE, "") or "").strip().lower() or DEFAULT_PROFILE
    if effective not in PROFILES:
        raise ProfileError(f"Unknown profile '{effective}'. Valid profiles: {', '.join(PROFILES)}.")
    return effective, []


def select_listed_names(
    entries: Sequence[Dict[str, Any]],
    profile: str,
    toolsets: Sequence[str],
) -> List[str]:
    """Return the tool names to list for a profile or toolset selection, in registry order."""
    if profile == "full":
        return [e["name"] for e in entries]
    wanted = set(toolsets) if toolsets else {"core"}
    selected: List[str] = []
    for entry in entries:
        name = entry["name"]
        in_core = "core" in wanted and name in CORE_TOOLS
        in_set = toolset_of_category(entry["category"]) in wanted
        if in_core or in_set:
            selected.append(name)
    return selected


def annotations_for(name: str, category: str) -> Dict[str, Any]:
    """MCP tool annotations. ``@layer`` scratchpad writes are not counted as modifications."""
    open_world = name in OPEN_WORLD_TOOLS or toolset_of_category(category) == "live"
    if name in WRITER_TOOLS:
        return {
            "readOnlyHint": False,
            "destructiveHint": name in DESTRUCTIVE_TOOLS,
            "idempotentHint": True,
            "openWorldHint": False,
        }
    return {"readOnlyHint": True, "openWorldHint": open_world}


def short_description(text: str, limit: int = 160) -> str:
    """First sentence of a description, capped at ``limit`` characters."""
    flat = " ".join((text or "").split())
    end = flat.find(". ")
    first = flat if end < 0 else flat[: end + 1]
    if len(first) > limit:
        first = first[: limit - 3].rstrip() + "..."
    return first


def describe_selection(profile: str, toolsets: Iterable[str]) -> str:
    return profile if profile != "custom" else "toolsets=" + ",".join(toolsets)
