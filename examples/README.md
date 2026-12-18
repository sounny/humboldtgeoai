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
| `args/kilimanjaro_dem_32x32.json` | Open-Meteo Elevation API (32×32 Copernicus DEM GLO-90 lattice at 556.6 m spacing on Mount Kilimanjaro `origin: 37.28, -2.99`) | 32×32 elevation grid | Open-Meteo Copernicus DEM, CC BY 4.0 |
| `args/focal_vosges_grid.json` | 3×3 circular focal mean parameters over `args/slope_vosges_grid.json` | 5×5 elevation grid | Open-Meteo Copernicus DEM, CC BY 4.0 |
| `args/reclass_vosges_grid.json` | 4-class equal-interval reclassification parameters over `args/slope_vosges_grid.json` | 5×5 elevation grid | Open-Meteo Copernicus DEM, CC BY 4.0 |
| `args/lcp_vosges_tobler.json` | Tobler hiking-time least-cost path parameters (`[0, 4]` to `[2, 2]`) on `args/slope_vosges_grid.json` | 5×5 elevation grid | Open-Meteo Copernicus DEM, CC BY 4.0 |
| `args/algebra_vosges_grid.json` | High-elevation mask expression (`where(elev >= 700, 1, 0)`) over `args/slope_vosges_grid.json` | 5×5 elevation grid | Open-Meteo Copernicus DEM, CC BY 4.0 |
| `args/landscape_kilimanjaro_classes.json` | 4 elevation-zone classes reclassified from `args/kilimanjaro_dem_32x32.json` for FRAGSTATS metrics | 32×32 class grid | Open-Meteo Copernicus DEM, CC BY 4.0 |
| `args/kriging_kilimanjaro_samples.json` | 64 regularly sampled Copernicus DEM points from `args/kilimanjaro_dem_32x32.json` for ordinary kriging | 64 Point features | Open-Meteo Copernicus DEM, CC BY 4.0 |
| `args/gwr_japan_quakes.json` | Regional Japan-Korea earthquake subset (`120<=lon<=150`, `20<=lat<=50`) from `usgs_earthquakes_m45_30d.geojson` | 11 Point features | USGS public domain |
| `args/pipeline_strasbourg_stops.json` | Multi-step `@layer` workflow filtering and buffering Strasbourg CTS tram stops | 3-step pipeline + 279 stops | CTS Strasbourg / OSM |
| `args/urban_2sfca_strasbourg.json` | Two-Step Floating Catchment Area (2SFCA) transit accessibility from Strasbourg hex centroids to CTS stops | 77 demand hexes + 279 stops | OSM / CTS Strasbourg |
| `args/urban_huff_strasbourg.json` | Huff spatial interaction probability model from Strasbourg hex centroids to CTS transit hubs | 77 demand hexes + hub centers | OSM / CTS Strasbourg |
| `args/segregation_strasbourg_hex.json` | Segregation dissimilarity and location quotient sample across Strasbourg 1 km hex bins | 77 Polygon features | OSM / CTS Strasbourg |
| `args/pca_vosges_terrain.json` | Multi-band terrain matrix (elevation, slope, relief) from `args/slope_vosges_grid.json` for PCA dimensionality reduction | 3 x 5 x 5 bands | Open-Meteo Copernicus DEM 90m |
| `args/kmeans_vosges_terrain.json` | Multi-band Vosges terrain matrix for unsupervised spatial K-means landcover/terrain clustering | 3 x 5 x 5 bands | Open-Meteo Copernicus DEM 90m |
| `args/phenology_austin_solar.json` | Monthly 2024 NASA POWER solar/climate curve at Austin, TX for NDVI/phenology season metrics & Mann-Kendall trend | 12 monthly steps | NASA POWER Prediction Of Worldwide Energy Resources |
| `args/attribute_join_strasbourg.json` | Hub tier lookup table keyed on `stop_name` joined onto `strasbourg_tram_stops.geojson` | 3 table rows + 80 stops | OpenStreetMap contributors, ODbL |
