# OpenStreetMap for Life Gravity (10 Dec 2026)

Geofabrik GCC extracts (download.geofabrik.de/asia/gcc-states/): the latest one and every 1 January 2014-2026.
They are filtered to Dubai (lon 54.85-55.70, lat 24.70-25.45) on a machine that can reach Geofabrik:

    pip install osmium
    python3 osm_extract.py gcc-states-latest.osm.pbf dubai_latest --bounds    # places + named boundaries
    python3 osm_extract.py gcc-states-260101.osm.pbf dubai_2026               # one per 1 January
    python3 osm_buildings.py gcc-states-latest.osm.pbf dubai_latest_buildings.csv

Outputs go to data/osm/ (not in git; a copy is in Downloads/atlas-osm-dubai on Raed's iMac).
The Overpass API refuses this setup's shared address, so Geofabrik is the source.
Then: python3 -m atlas_engine life
