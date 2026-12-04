# Example Datasets

All files in this folder come from real, live geospatial data sources fetched via Humboldt GeoAI on **2026-12-03T23:01:35Z**.

| File | Source & Query | Features / Shape | License / Attribution |
|---|---|---|---|
| `strasbourg_tram_stops.geojson` | OpenStreetMap Overpass API (`railway=tram_stop`, 3,000 m around Strasbourg Cathedral `48.58189, 7.75105`) | 80 Point features | OpenStreetMap contributors, ODbL |
| `usgs_earthquakes_m45_30d.geojson` | USGS ComCat FDSN Event Service (`min_magnitude=4.5`, trailing 30 days, `limit=200`) | 200 Point features | USGS public domain |
| `strasbourg_station_to_cathedral_route.geojson` | OSRM Public Routing API (walking route from Gare de Strasbourg `48.58529, 7.73392` to Strasbourg Cathedral `48.58189, 7.75105`) | 1 LineString feature | OSRM / OpenStreetMap data (ODbL) |
| `strasbourg_cathedral_1km.geojson` | Projected 1,000 m UTM buffer (`EPSG:32632`) around geocoded Strasbourg Cathedral point | 1 Polygon feature | Derived from OpenStreetMap Nominatim point (ODbL) |
| `args/slope_vosges_grid.json` | Open-Meteo Elevation API (5×5 lattice at 300 m spacing centered on Mont Sainte-Odile `48.43746, 7.40449`) | 5×5 elevation grid (`cell_size_meters: 300`) | Open-Meteo Copernicus DEM, CC BY 4.0 |
| `args/los_vosges_transect.json` | Diagonal Copernicus DEM transect extracted from `args/slope_vosges_grid.json` across Mont Sainte-Odile (`48.44286, 7.39638` to `48.43206, 7.41260`) | 5 elevation samples (`elevations_m`) | Open-Meteo Copernicus DEM, CC BY 4.0 |
| `args/load_csv_strasbourg.json` | OpenStreetMap Nominatim geocoded landmarks (Strasbourg Cathedral, Gare de Strasbourg, Mont Sainte-Odile) | 3 CSV rows (`name,lat,lon`) | OpenStreetMap contributors, ODbL |
| `strasbourg_hex_grid_1km.geojson` | Projected 1 km hexagonal tessellation over Strasbourg `[7.71, 48.55, 7.79, 48.61]` joined with live `strasbourg_tram_stops.geojson` counts | 77 Polygon cells | Derived from OpenStreetMap data, ODbL |
| `args/mcda_usgs_hazard.json` | Weighted Multi-Criteria Decision Analysis parameters evaluated over live `usgs_earthquakes_m45_30d.geojson` | 200 USGS earthquake records | USGS public domain |
| `args/contours_vosges_grid.json` | Georeferenced 5×5 Mont Sainte-Odile Copernicus DEM matrix (`origin: 7.39638, 48.44286`, `25 m` contour interval) | 5×5 elevation grid | Open-Meteo Copernicus DEM, CC BY 4.0 |
| `args/zonal_vosges_stats.json` | Mont Sainte-Odile summit polygon overlay over `args/slope_vosges_grid.json` DEM grid | 1 summit zone Polygon + 5×5 grid | Open-Meteo Copernicus DEM, CC BY 4.0 |
| `args/viewshed_vosges_grid.json` | Summit observer `(row=2, col=2, h=15m)` visibility analysis across the Mont Sainte-Odile 5×5 DEM grid | 5×5 elevation grid | Open-Meteo Copernicus DEM, CC BY 4.0 |
